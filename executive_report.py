"""Relatório Executivo Visual (Descobertas Unificadas no Topo + Gráficos) em PDF.

Princípios do spreadsheet-intelligence2:
- Envia à IA APENAS o payload compacto de `report.to_report_dict()` (estatísticas limpas
  dos dados, sem ruído estrutural da planilha como nulos, conversões ou linhas duplicadas).
- Proíbe recomendações de limpeza/formatação de planilha e proíbe citar colunas vazias de
  contexto; exige nomear as categorias dominantes e seus pesos reais.
- Unifica síntese e inferências em um único bloco coeso no topo da Página 1 (antes dos
  gráficos), seguido pelos gráficos que endossam as descobertas.
- Auditoria numérica determinística: o código Python extrai todos os números escritos nas
  descobertas (suportando pt-BR e sufixos %, k, M, B) e verifica se existem nos indicadores
  calculados, bloqueando alucinações numéricas sem inventar unidades físicas/monetárias.
"""
from __future__ import annotations

import io
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from dotenv import load_dotenv
from fpdf import FPDF
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError
from pydantic import BaseModel, Field, ValidationError

from analyzer import AnalysisReport
from schema_inference import extract_response_usage

load_dotenv()


class ExecutiveReportError(Exception):
    """Erro ao gerar ou validar o relatório executivo."""


class ExecutiveFindingItem(BaseModel):
    titulo: str = Field(
        description="Rótulo executivo curto (2 a 5 palavras) da descoberta."
    )
    texto: str = Field(
        description=(
            "Frase objetiva (máximo 28 palavras) citando os números exatos do JSON "
            "(formatados no padrão pt-BR) e nomeando as categorias ou períodos relevantes."
        )
    )


class ExecutiveReportContent(BaseModel):
    titulo_relatorio: str = Field(description="Título executivo objetivo da análise.")
    descobertas: list[ExecutiveFindingItem] = Field(
        description=(
            "Lista única e coesa de 4 a 6 descobertas principais (síntese geral + concentração por categorias + "
            "variações/destaques), exibida no topo do relatório antes dos gráficos."
        )
    )


class AuditedExecutiveReport(BaseModel):
    conteudo: ExecutiveReportContent
    descobertas_renderizadas: list[dict[str, str]] = Field(default_factory=list)
    auditoria_aprovada: bool
    numeros_nao_encontrados: list[float] = Field(default_factory=list)
    problemas_auditoria: list[str] = Field(default_factory=list)


REPORT_SYSTEM_PROMPT = """Você é um analista sênior de Business Intelligence redigindo um relatório executivo conciso.
Receba o JSON de estatísticas limpas (`to_report_dict`) e produza uma lista única de 4 a 6 descobertas principais que serão exibidas no topo da Página 1 (antes dos gráficos).

Regras estritas:
1. Bloco único e coeso (4 a 6 descobertas): cubra desempenho geral da métrica principal, liderança/concentração nas dimensões categóricas e comportamento temporal ou destaque comparativo.
2. ZERO dicas estruturais de planilha: NUNCA comente sobre nulos, formatação de células, cabeçalhos, linhas duplicadas ou qualidade da extração. Fale exclusivamente sobre os dados de negócio.
3. Nomeie as categorias dominantes (`principais[i].categoria`) e seus pesos (`participacao_percentual`) ou valores (`valor`) reais, sem inventar unidades monetárias ou físicas ausentes no JSON.
4. Fidelidade numérica: cite APENAS valores que existam no JSON recebido (formatados no padrão pt-BR, como `1.234,56` ou `-2,9%`), sem fazer contas mentais extras.
5. Respeite o tipo de agregação: se `operacao` for 'media', refira-se sempre à média (nunca chame média de 'total').
6. Série temporal: "último período" é SEMPRE `ultimo_periodo_com_dado`, comparado a `periodo_anterior_com_dado`. Se `ordem_suspeita` for true ou `lacunas_internas` > 0, NÃO conclua nada sobre tendência, pico ou vale temporal.
7. Para relacionar valor e comparativo use somente `razoes_chave` / `razao_valor_comparativo`."""


# ---------------------------------------------------------------------------
# Auditoria Numérica Simples (sem placeholders ou checagem rígida de entidade)
# ---------------------------------------------------------------------------
_THOUSANDS_BR_RE = re.compile(r"[-+]?\d{1,3}(?:\.\d{3})+(?:,\d+)?(?:\s?(?:%|k|M|B)\b)?")
_SIMPLE_NUM_RE = re.compile(r"(?<![\w/.-])[-+]?\d+(?:[.,]\d+)?(?:\s?(?:%|k|M|B)\b)?(?![\w/.-])")
_DIGITS_IN_STR_RE = re.compile(r"\d+(?:[.,]\d+)?")


def _extract_numbers_from_text(text: str) -> list[float]:
    """Extrai números escritos no texto (suporta milhar/decimal pt-BR e sufixos %, k, M, B)."""
    out: list[float] = []

    def _clean_token(raw: str) -> float | None:
        cleaned = re.sub(r"(?:%|k|M|B)$", "", raw.strip()).strip()
        try:
            return float(cleaned)
        except ValueError:
            return None

    def _consume_br(m: re.Match[str]) -> str:
        val = _clean_token(m.group(0).replace(".", "").replace(",", "."))
        if val is not None:
            out.append(val)
        return " "

    cleaned_text = _THOUSANDS_BR_RE.sub(_consume_br, text)
    for tok in _SIMPLE_NUM_RE.findall(cleaned_text):
        val = _clean_token(tok.replace(",", "."))
        if val is not None:
            out.append(val)
    return out


def _collect_allowed_numbers(obj: Any, bucket: set[float]) -> None:
    """Coleta todos os números do JSON (incluindo escalas k/M/B e dígitos em rótulos)."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, str):
        for tok in _DIGITS_IN_STR_RE.findall(obj):
            try:
                bucket.add(abs(float(tok.replace(",", "."))))
            except ValueError:
                pass
        return
    if isinstance(obj, (int, float)):
        val = abs(float(obj))
        bucket.add(val)
        if val >= 1_000:
            bucket.add(val / 1_000)
        if val >= 1_000_000:
            bucket.add(val / 1_000_000)
        if val >= 1_000_000_000:
            bucket.add(val / 1_000_000_000)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_allowed_numbers(v, bucket)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_allowed_numbers(item, bucket)


def _audit_report_numbers(
    content: ExecutiveReportContent, report_payload: dict[str, Any]
) -> tuple[list[dict[str, str]], bool, list[float], list[str]]:
    """Confere se os números escritos nas descobertas existem no JSON calculado."""
    allowed: set[float] = {1.0, 2.0, 3.0, 4.0, 5.0}
    _collect_allowed_numbers(report_payload, allowed)

    rendered: list[dict[str, str]] = []
    missing: list[float] = []
    problems: list[str] = []

    if not content.descobertas:
        problems.append("Nenhuma descoberta executiva retornada pela IA.")

    for idx, item in enumerate(content.descobertas, start=1):
        titulo = item.titulo.strip()
        texto = item.texto.strip()
        rendered.append({"titulo": titulo, "texto": texto})

        for num in _extract_numbers_from_text(texto):
            target = abs(float(num))
            grounded = any(abs(target - a) <= max(0.15, a * 0.02) for a in allowed)
            if not grounded:
                if num not in missing:
                    missing.append(num)
                problems.append(
                    f"Descoberta {idx}: número '{num}' não encontrado nos indicadores."
                )

    approved = len(problems) == 0 and len(missing) == 0
    return rendered, approved, missing, problems


def _compact_payload_for_llm(payload: dict[str, Any]) -> dict[str, Any]:
    """Remove os 36 pontos brutos e a matriz 5x4 do prompt do LLM, preservando índices reais para auditoria."""
    resumo = {
        k: v
        for k, v in (payload.get("resumo") or {}).items()
        if k != "colunas_por_tipo"
    }
    ind = payload.get("indicadores") or {}

    metricas_compactas = [
        {
            k: m[k]
            for k in (
                "coluna",
                "papel",
                "agregacao_principal",
                "total",
                "media",
                "mediana",
                "minimo",
                "maximo",
                "preenchidos",
            )
            if k in m
        }
        for m in (ind.get("metricas") or [])[:4]
    ]

    categorias_compactas = [
        {
            "coluna": cat.get("coluna"),
            "metrica": cat.get("metrica"),
            "operacao": cat.get("operacao"),
            "total_categorias": cat.get("total_categorias"),
            "concentracao_top2_percentual": cat.get("concentracao_top2_percentual"),
            "concentracao_top3_percentual": cat.get("concentracao_top3_percentual"),
            "principais": (cat.get("principais") or [])[:3],
        }
        for cat in (ind.get("por_categoria") or [])[:3]
    ]

    compact_ind: dict[str, Any] = {
        "metricas": metricas_compactas,
        "por_categoria": categorias_compactas,
    }

    ts = ind.get("serie_temporal")
    if isinstance(ts, dict):
        periodos = ts.get("periodos") or []
        alvos = {
            ts.get("ultimo_periodo_com_dado"),
            ts.get("periodo_anterior_com_dado"),
            ts.get("melhor_periodo"),
            ts.get("pior_periodo"),
        }
        alvos.discard(None)

        pontos_chave: list[dict[str, Any]] = []
        for idx, p in enumerate(periodos):
            if p.get("valor") is None:
                continue
            if not pontos_chave or p.get("periodo") in alvos:
                item = {
                    "indice_periodos": idx,
                    "periodo": p["periodo"],
                    "valor": p["valor"],
                }
                if p.get("valor_comparativo") is not None:
                    item["valor_comparativo"] = p["valor_comparativo"]
                pontos_chave.append(item)

        razoes = ts.get("razao_valor_comparativo") or []
        razoes_chave = []
        if razoes:
            indices_r = sorted({0, len(razoes) - 1})
            razoes_chave = [
                {
                    "indice_razao": idx,
                    "periodo": razoes[idx]["periodo"],
                    "razao_percentual": razoes[idx]["razao_percentual"],
                }
                for idx in indices_r
            ]

        ts_compacto = {
            k: v
            for k, v in ts.items()
            if k not in {"periodos", "razao_valor_comparativo"}
        }
        ts_compacto["pontos_chave"] = pontos_chave
        if razoes_chave:
            ts_compacto["razoes_chave"] = razoes_chave
        compact_ind["serie_temporal"] = ts_compacto

    anomalias_compactas = [
        {
            k: a[k]
            for k in ("tipo", "coluna", "gravidade", "quantidade", "percentual_registros")
            if k in a
        }
        for a in (payload.get("anomalias_dados") or [])[:3]
    ]

    out: dict[str, Any] = {"resumo": resumo, "indicadores": compact_ind}
    if anomalias_compactas:
        out["anomalias_dados"] = anomalias_compactas
    return out


def generate_executive_report(
    report: AnalysisReport,
    client: Any | None = None,
    model: str | None = None,
    api_key: str | None = None,
    usage_sink: dict[str, Any] | None = None,
) -> AuditedExecutiveReport:
    """Gera descobertas executivas unificadas e audita os números citados contra o JSON."""
    resolved_model = (
        model
        or os.getenv("OPENAI_REPORT_MODEL")
        or os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
    ).strip()
    if client is None:
        resolved_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not resolved_key or resolved_key == "cole_sua_chave_localmente":
            raise ExecutiveReportError(
                "OPENAI_API_KEY não configurada. Adicione sua chave no .env ou na barra lateral."
            )
        client = OpenAI(api_key=resolved_key)

    payload = report.to_report_dict()
    llm_payload = _compact_payload_for_llm(payload)
    user_prompt = (
        "Gere o relatório executivo unificado com base exclusivamente nestes indicadores:\n"
        + json.dumps(llm_payload, ensure_ascii=False, separators=(",", ":"))
    )

    try:
        response = client.responses.parse(
            model=resolved_model,
            instructions=REPORT_SYSTEM_PROMPT,
            input=user_prompt,
            text_format=ExecutiveReportContent,
            reasoning={"effort": "none"},
            max_output_tokens=2048,
            prompt_cache_key="si2_report_v1",
            store=False,
        )
    except AuthenticationError as exc:
        raise ExecutiveReportError(
            "Chave da API OpenAI inválida ou expirada."
        ) from exc
    except RateLimitError as exc:
        raise ExecutiveReportError(
            "Limite de requisições ou créditos da OpenAI atingido."
        ) from exc
    except APIConnectionError as exc:
        raise ExecutiveReportError(
            "Falha de conexão com a API da OpenAI."
        ) from exc
    except APIError as exc:
        raise ExecutiveReportError(f"Erro na API da OpenAI: {exc}") from exc
    except ValidationError as exc:
        raise ExecutiveReportError(
            "A resposta do modelo veio incompleta ou inválida ao gerar o relatório. Tente novamente."
        ) from exc

    if usage_sink is not None:
        usage_sink.update(extract_response_usage(response, resolved_model))

    parsed = getattr(response, "output_parsed", None)
    if parsed is None:
        raise ExecutiveReportError(
            "A IA não retornou um relatório estruturado válido."
        )

    rendered, approved, ungrounded, problems = _audit_report_numbers(
        parsed, payload
    )
    return AuditedExecutiveReport(
        conteudo=parsed,
        descobertas_renderizadas=rendered,
        auditoria_aprovada=approved,
        numeros_nao_encontrados=ungrounded,
        problemas_auditoria=problems,
    )


def format_executive_report_markdown(audited: AuditedExecutiveReport) -> str:
    """Formata o relatório unificado em Markdown para exibição na interface."""
    c = audited.conteudo
    items = audited.descobertas_renderizadas or [
        {"titulo": d.titulo, "texto": d.texto} for d in c.descobertas
    ]
    lines = [
        f"### {c.titulo_relatorio}",
        "",
        "**Principais Descobertas & Síntese Executiva**",
    ]
    for item in items[:6]:
        lines.append(f"- **{item['titulo']}:** {item['texto']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Geração Local dos Gráficos Orientados aos Dados (0 tokens)
# ---------------------------------------------------------------------------
def _fmt_short(val: float) -> str:
    abs_v = abs(val)
    if abs_v >= 1_000_000_000:
        return f"{val / 1_000_000_000:,.2f}B".replace(",", "X").replace(".", ",").replace("X", ".")
    if abs_v >= 1_000_000:
        return f"{val / 1_000_000:,.1f}M".replace(",", "X").replace(".", ",").replace("X", ".")
    if abs_v >= 1_000:
        return f"{val / 1_000:,.1f}k".replace(",", "X").replace(".", ",").replace("X", ".")
    if float(val).is_integer():
        return f"{int(val)}"
    return f"{val:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


_SHORT_FMT = FuncFormatter(lambda v, _pos: _fmt_short(v))


def _label_indices(vals: list[float]) -> set[int]:
    """Rótulos de dados só nos pontos que importam: primeiro, último, máximo e mínimo."""
    valid = [i for i, v in enumerate(vals) if not np.isnan(v)]
    if not valid:
        return set()
    arr = np.array([vals[i] for i in valid])
    return {valid[0], valid[-1], valid[int(arr.argmax())], valid[int(arr.argmin())]}


def _truncate_label(text: Any, max_len: int = 20) -> str:
    s = str(text)
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


def build_report_charts(report: AnalysisReport, max_charts: int = 4) -> list[tuple[str, bytes]]:
    """Seleciona e renderiza gráficos do catálogo conforme o perfil dos dados (0 tokens)."""
    from charts_catalog import select_and_render  # import tardio: evita ciclo

    return select_and_render(report, max_charts=max_charts)


def _build_legacy_charts(report: AnalysisReport) -> list[tuple[str, bytes]]:
    """Gráficos base (série temporal, ranking, cruzamento/distribuição) usados pelo catálogo."""
    charts: list[tuple[str, bytes]] = []
    plt.rcParams.update(
        {
            "font.sans-serif": "DejaVu Sans",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )

    # -----------------------------------------------------------------------
    # Gráfico 1: Evolução Temporal & Variação Período a Período
    # -----------------------------------------------------------------------
    ts = report.indicadores.get("serie_temporal")
    if ts and ts.get("periodos"):
        periods_data = ts["periodos"]
        labels = [_truncate_label(p["periodo"], 26) for p in periods_data]
        vals = [np.nan if p["valor"] is None else float(p["valor"]) for p in periods_data]
        comp_vals = (
            [
                np.nan if p.get("valor_comparativo") is None else float(p["valor_comparativo"])
                for p in periods_data
            ]
            if ts.get("metrica_comparativa")
            else None
        )

        pct_changes: list[float] = [np.nan]
        for idx in range(1, len(vals)):
            prev_v, curr_v = vals[idx - 1], vals[idx]
            if not np.isnan(prev_v) and not np.isnan(curr_v) and prev_v != 0:
                pct_changes.append((curr_v - prev_v) / abs(prev_v) * 100)
            else:
                pct_changes.append(np.nan)

        has_changes = any(not np.isnan(x) for x in pct_changes)
        if has_changes and len(labels) >= 2:
            fig, (ax_top, ax_bot) = plt.subplots(
                2,
                1,
                figsize=(8.4, 3.8),
                dpi=180,
                sharex=True,
                gridspec_kw={"height_ratios": [2.2, 1]},
            )
        else:
            fig, ax_top = plt.subplots(figsize=(8.4, 3.0), dpi=180)
            ax_bot = None

        x = np.arange(len(labels))
        ax_top.plot(
            x,
            vals,
            marker="o",
            linewidth=2.2,
            color="#1E40AF",
            label=f"{ts['metrica']} ({ts['operacao']})",
        )
        valid_mask = ~np.isnan(vals)
        if valid_mask.any():
            ax_top.fill_between(x, vals, alpha=0.10, color="#1E40AF", where=valid_mask)
            keep = _label_indices(vals)
            for xi, yi in zip(x, vals):
                if xi in keep and not np.isnan(yi):
                    ax_top.annotate(
                        _fmt_short(yi),
                        (xi, yi),
                        textcoords="offset points",
                        xytext=(0, 6),
                        ha="center",
                        fontsize=7,
                        color="#1E293B",
                    )

        if comp_vals is not None and any(not np.isnan(c) for c in comp_vals):
            ax_top.plot(
                x,
                comp_vals,
                marker="s",
                linestyle="--",
                linewidth=1.6,
                color="#D97706",
                label=f"{ts['metrica_comparativa']} (comparativo)",
            )

        ax_top.set_title(
            f"Evolução Temporal — {ts['operacao'].capitalize()} de {ts['metrica']}",
            loc="left",
            color="#0F172A",
            pad=22,
        )
        ax_top.grid(axis="y", linestyle=":", alpha=0.55)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)
        ax_top.yaxis.set_major_formatter(_SHORT_FMT)
        ax_top.margins(y=0.14)
        ax_top.legend(
            frameon=False,
            fontsize=8,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.0),
            ncol=2,
            borderaxespad=0.1,
        )

        if ax_bot is not None:
            bar_colors = [
                "#16A34A" if (not np.isnan(v) and v >= 0) else "#DC2626"
                for v in pct_changes
            ]
            clean_bars = [0.0 if np.isnan(v) else v for v in pct_changes]
            ax_bot.bar(x, clean_bars, color=bar_colors, alpha=0.82, width=0.55)
            ax_bot.axhline(0, color="#64748B", linewidth=0.8)
            ax_bot.set_ylabel("Var. %", fontsize=7.5)
            ax_bot.grid(axis="y", linestyle=":", alpha=0.45)
            ax_bot.spines["top"].set_visible(False)
            ax_bot.spines["right"].set_visible(False)
            target_ax = ax_bot
        else:
            target_ax = ax_top

        step = max(1, -(-len(labels) // 12))
        target_ax.set_xticks(x[::step])
        target_ax.set_xticklabels(labels[::step], rotation=35, ha="right")

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        charts.append(("1. Evolução Temporal e Variação por Período", buf.getvalue()))

    # -----------------------------------------------------------------------
    # Gráfico 2: Concentração & Ranking por Dimensões (Painel Duplo)
    # -----------------------------------------------------------------------
    rankings = [r for r in report.indicadores.get("por_categoria", []) if r.get("principais")]
    if rankings:
        top_rankings = rankings[:2]
        ncols = len(top_rankings)
        fig, axes = plt.subplots(1, ncols, figsize=(8.4, 3.2), dpi=180)
        if ncols == 1:
            axes = [axes]

        palette = ["#1D4ED8", "#0F766E"]
        for idx, (ax, rk) in enumerate(zip(axes, top_rankings)):
            items = list(reversed(rk["principais"]))
            cats = [_truncate_label(it["categoria"], 22) for it in items]
            vals = [float(it["valor"]) for it in items]
            shares = [it.get("participacao_percentual") for it in items]

            bars = ax.barh(cats, vals, color=palette[idx % len(palette)], height=0.62, alpha=0.9)
            max_val = max(vals) if vals else 1.0
            ax.set_xlim(0, max_val * 1.32 if max_val > 0 else 1.0)

            for bar, v, sh in zip(bars, vals, shares):
                lbl = _fmt_short(v)
                if sh is not None:
                    lbl += f" ({sh:.1f}%)".replace(".", ",")
                ax.text(
                    v + (max_val * 0.02 if max_val > 0 else 0.05),
                    bar.get_y() + bar.get_height() / 2,
                    lbl,
                    va="center",
                    ha="left",
                    fontsize=7.2,
                    color="#1E293B",
                )

            ax.set_title(
                f"{rk['coluna']} ({rk['operacao']} de {rk['metrica']})",
                loc="left",
                color="#0F172A",
            )
            ax.grid(axis="x", linestyle=":", alpha=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.xaxis.set_major_formatter(_SHORT_FMT)

        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        charts.append(("2. Concentração e Ranking por Dimensões", buf.getvalue()))

    # -----------------------------------------------------------------------
    # Gráfico 3: Matriz Cruzada (Heatmap) ou Distribuição por Grupo (Boxplot)
    # -----------------------------------------------------------------------
    cross = report.indicadores.get("cruzamento_dimensoes")
    primary_col = report.resumo.get("metrica_principal")

    if cross and cross.get("matriz") and len(cross["linhas"]) >= 2 and len(cross["colunas"]) >= 2:
        mat = np.array(cross["matriz"], dtype=float)
        row_labels = [_truncate_label(r, 18) for r in cross["linhas"]]
        col_labels = [_truncate_label(c, 16) for c in cross["colunas"]]

        fig, ax = plt.subplots(figsize=(8.4, 3.1), dpi=180)
        im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=min(0.0, float(mat.min())))
        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_xticklabels(col_labels)
        ax.set_yticklabels(row_labels)

        thresh = mat.max() * 0.55 if mat.size else 0
        for r_i in range(mat.shape[0]):
            for c_i in range(mat.shape[1]):
                val = mat[r_i, c_i]
                ax.text(
                    c_i,
                    r_i,
                    _fmt_short(val),
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    fontweight="bold",
                    color="white" if val > thresh else "#0F172A",
                )

        ax.set_title(
            f"Composição Cruzada (Top {len(row_labels)} × Top {len(col_labels)}): "
            f"{cross['dimensao_linhas']} × {cross['dimensao_colunas']} ({cross['operacao']} de {cross['metrica']})",
            loc="left",
            color="#0F172A",
            pad=10,
        )
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02).ax.yaxis.set_major_formatter(_SHORT_FMT)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        charts.append(("3. Composição Cruzada entre Dimensões", buf.getvalue()))

    elif primary_col and primary_col in report.dataframe.columns:
        df_clean = report.dataframe
        cat_dims = [
            p.coluna
            for p in report.colunas
            if p.tipo == "categorico" and p.papel != "periodo" and p.distintos >= 2
        ]
        if cat_dims:
            dim = cat_dims[0]
            sub = df_clean[[dim, primary_col]].dropna()
            top_cats = sub[dim].value_counts().head(5).index.tolist()
            box_groups = [
                sub.loc[sub[dim] == c, primary_col].astype(float).tolist()
                for c in top_cats
            ]
            if any(len(g) >= 2 for g in box_groups):
                fig, ax = plt.subplots(figsize=(8.4, 3.0), dpi=180)
                bp = ax.boxplot(
                    box_groups,
                    tick_labels=[_truncate_label(c, 16) for c in top_cats],
                    patch_artist=True,
                )
                for patch in bp["boxes"]:
                    patch.set_facecolor("#BFDBFE")
                    patch.set_edgecolor("#1D4ED8")
                ax.set_title(
                    f"Distribuição de {primary_col} por {dim} (Top 5 grupos)",
                    loc="left",
                    color="#0F172A",
                )
                ax.grid(axis="y", linestyle=":", alpha=0.55)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                fig.tight_layout()
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight")
                plt.close(fig)
                charts.append(("3. Distribuição Estatística por Grupo", buf.getvalue()))
        else:
            vals = df_clean[primary_col].dropna().astype(float)
            if len(vals) >= 4:
                fig, ax = plt.subplots(figsize=(8.4, 2.8), dpi=180)
                ax.hist(
                    vals,
                    bins=min(20, max(5, len(vals) // 3)),
                    color="#2563EB",
                    alpha=0.85,
                    edgecolor="white",
                )
                ax.axvline(
                    vals.median(),
                    color="#DC2626",
                    linestyle="--",
                    linewidth=1.4,
                    label=f"Mediana: {_fmt_short(vals.median())}",
                )
                ax.axvline(
                    vals.mean(),
                    color="#D97706",
                    linestyle=":",
                    linewidth=1.4,
                    label=f"Média: {_fmt_short(vals.mean())}",
                )
                ax.set_title(
                    f"Distribuição de Frequência — {primary_col}",
                    loc="left",
                    color="#0F172A",
                )
                ax.legend(frameon=False, fontsize=8)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                fig.tight_layout()
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight")
                plt.close(fig)
                charts.append(("3. Distribuição da Métrica Principal", buf.getvalue()))

    return charts[:3]


# ---------------------------------------------------------------------------
# Exportação PDF (KPIs -> Descobertas Unificadas no Topo -> Gráficos)
# ---------------------------------------------------------------------------
def _pdf_safe_text(text: str) -> str:
    replacements = {
        "—": "-",
        "–": "-",
        "•": "-",
        "…": "...",
        "≤": "<=",
        "≥": ">=",
        "×": "x",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
    }
    out = str(text)
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out.encode("latin-1", errors="replace").decode("latin-1")


def generate_executive_report_pdf(
    audited: AuditedExecutiveReport,
    report: AnalysisReport | None = None,
) -> bytes:
    """Gera o PDF executivo com bloco único de descobertas no topo seguido pelos gráficos."""
    c = audited.conteudo
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    # Cabeçalho Executivo
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 24, style="F")
    pdf.set_xy(14, 7)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 8, _pdf_safe_text(c.titulo_relatorio), ln=True)
    pdf.set_xy(14, 15)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(0, 5, "Relatorio Executivo Analitico | Spreadsheet Intelligence 2", ln=True)

    pdf.set_y(29)

    # Faixa de KPIs (direto dos dados calculados)
    if report is not None:
        summary = report.resumo
        kpi_cards: list[tuple[str, str]] = []
        primary = summary.get("metrica_principal")
        if primary:
            m_entry = next(
                (m for m in report.indicadores.get("metricas", []) if m["coluna"] == primary),
                None,
            )
            if m_entry and "total" in m_entry:
                kpi_cards.append((f"Total - {primary}", _fmt_short(float(m_entry["total"]))))
            elif m_entry:
                kpi_cards.append((f"Media - {primary}", _fmt_short(float(m_entry["media"]))))
        n_total = int(summary.get("registros", 0))
        n_metric = (
            int(report.dataframe[primary].notna().sum())
            if primary and primary in report.dataframe.columns
            else n_total
        )
        reg_txt = f"{n_metric:,}".replace(",", ".")
        if n_metric != n_total:
            reg_txt += f" de {n_total:,}".replace(",", ".")
        kpi_cards.append((f"Registros com {primary}" if primary else "Registros Analisados", reg_txt))
        if summary.get("periodo_inicio") is not None:
            p_ini, p_fim = summary["periodo_inicio"], summary["periodo_fim"]
            p_txt = (
                f"{p_ini:%d/%m/%Y} a {p_fim:%d/%m/%Y}"
                if hasattr(p_ini, "strftime")
                else f"{p_ini} - {p_fim}"
            )
            kpi_cards.append(("Horizonte", p_txt))

        if kpi_cards:
            card_w = (182 - (len(kpi_cards) - 1) * 4) / len(kpi_cards)
            start_y = pdf.get_y()
            for idx, (k_lbl, k_val) in enumerate(kpi_cards):
                x_pos = 14 + idx * (card_w + 4)
                pdf.set_fill_color(241, 245, 249)
                pdf.rect(x_pos, start_y, card_w, 15, style="F")
                pdf.set_xy(x_pos + 3, start_y + 2)
                pdf.set_font("Helvetica", "", 7.5)
                pdf.set_text_color(71, 85, 105)
                pdf.cell(card_w - 6, 4, _pdf_safe_text(k_lbl[:32]), ln=True)
                pdf.set_xy(x_pos + 3, start_y + 7)
                pdf.set_text_color(15, 23, 42)
                fsize = 10.5
                pdf.set_font("Helvetica", "B", fsize)
                while fsize > 6.5 and pdf.get_string_width(_pdf_safe_text(k_val)) > card_w - 6:
                    fsize -= 0.5
                    pdf.set_font("Helvetica", "B", fsize)
                pdf.cell(card_w - 6, 6, _pdf_safe_text(k_val), ln=True)
            pdf.set_y(start_y + 19)

    # Bloco Único no Topo da Página 1 (antes dos gráficos)
    items = audited.descobertas_renderizadas or [
        {"titulo": d.titulo, "texto": d.texto} for d in c.descobertas
    ]
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(30, 58, 138)
    pdf.cell(0, 6, "Sintese Executiva & Principais Descobertas", ln=True)
    pdf.ln(0.5)

    for item in items[:6]:
        title_txt = _pdf_safe_text(item["titulo"])
        body_txt = _pdf_safe_text(item["texto"])
        row_y = pdf.get_y()
        pdf.set_fill_color(29, 78, 216)
        pdf.rect(14.5, row_y + 1.0, 1.2, 3.4, style="F")
        pdf.set_x(18)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(15, 23, 42)
        pdf.cell(0, 4.4, title_txt, ln=True)
        pdf.set_x(18)
        pdf.set_font("Helvetica", "", 8.8)
        pdf.set_text_color(51, 65, 85)
        pdf.multi_cell(176, 4.3, body_txt)
        pdf.ln(1.4)

    notes: list[str] = []
    if report is not None:
        ts_info = report.indicadores.get("serie_temporal") or {}
        if ts_info.get("ordem_suspeita"):
            notes.append("a ordem cronologica dos periodos pode estar errada (buracos no meio da serie)")
        for conv in report.conversoes:
            if conv.get("conversao") == "zeros_como_ausentes":
                notes.append(f"zeros da coluna '{conv['coluna']}' tratados como ausentes por decisao do usuario")
    if notes:
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(146, 64, 14)
        pdf.multi_cell(0, 4.2, _pdf_safe_text("Nota metodologica: " + "; ".join(notes) + "."))
        pdf.set_text_color(30, 41, 59)
        pdf.ln(1)

    pdf.ln(1.5)

    # Gráficos Compostos (logo abaixo do texto unificado, endossando as descobertas)
    if report is not None:
        charts = build_report_charts(report)
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, (chart_title, png_bytes) in enumerate(charts):
                if pdf.get_y() > 215:
                    pdf.add_page()
                img_path = Path(tmpdir) / f"chart_{idx}.png"
                img_path.write_bytes(png_bytes)
                pdf.set_font("Helvetica", "B", 9.5)
                pdf.set_text_color(15, 23, 42)
                pdf.cell(0, 5.5, _pdf_safe_text(chart_title), ln=True)
                pdf.image(str(img_path), x=14, w=182)
                pdf.ln(2.5)

    output = pdf.output()
    return bytes(output) if isinstance(output, (bytes, bytearray)) else output.encode("latin-1")