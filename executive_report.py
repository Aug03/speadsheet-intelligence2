"""Relatório Executivo Visual (Descobertas Unificadas no Topo + Gráficos) em PDF.

Princípios do spreadsheet-intelligence2:
- Envia à IA APENAS `report.to_report_dict()` (estatísticas limpas dos dados, sem ruído
  estrutural da planilha como nulos, conversões ou linhas duplicadas).
- Proíbe recomendações de limpeza/formatação de planilha e proíbe citar colunas vazias de
  contexto; exige nomear as categorias dominantes e seus pesos reais.
- Unifica síntese e inferências em um único bloco coeso no topo da Página 1 (antes dos
  gráficos), seguido pelos gráficos que endossam as descobertas.
- Fidelidade numérica e de entidade determinística: a IA retorna frases-template com
  placeholders (`{v1}`, `{v2}`) + referências exatas ao JSON (`caminho_json`, `entidade`,
  `formato`), e o código Python valida a posse do dado pela entidade citada, extrai o
  valor real e formata no padrão pt-BR sem inventar unidades físicas/monetárias.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from dotenv import load_dotenv
from fpdf import FPDF
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError
from pydantic import BaseModel, Field

from analyzer import AnalysisReport

load_dotenv()

ReferenceFormat = Literal["quantidade", "percentual", "inteiro"]


class ExecutiveReportError(Exception):
    """Erro ao gerar ou validar o relatório executivo."""


class MetricReference(BaseModel):
    id: str = Field(
        description="Identificador curto do placeholder usado no texto (ex.: 'v1', 'v2')."
    )
    caminho_json: str = Field(
        description=(
            "Caminho exato até o campo numérico no JSON usando pontos e colchetes "
            "(ex.: 'indicadores.metricas[0].total', "
            "'indicadores.por_categoria[0].principais[0].participacao_percentual', "
            "'indicadores.serie_temporal.variacao_ultimo_periodo_percentual', "
            "'resumo.registros')."
        )
    )
    entidade: str | None = Field(
        default=None,
        description=(
            "Nome exato da entidade dona deste número no mesmo objeto do JSON, quando existir: "
            "valor de 'categoria' (em principais), 'coluna' (em metricas/por_categoria/anomalias_dados), "
            "ou 'periodo' (em periodos/razao_valor_comparativo). Use null apenas para campos globais sem entidade."
        ),
    )
    formato: ReferenceFormat = Field(
        default="quantidade",
        description=(
            "'quantidade' para totais, médias, volumes ou valores numéricos; "
            "'percentual' para participações, taxas ou variações percentuais (adiciona '%'); "
            "'inteiro' para contagens de registros ou categorias."
        ),
    )


class ExecutiveFindingItem(BaseModel):
    titulo: str = Field(
        description="Rótulo executivo curto (2 a 5 palavras) da descoberta."
    )
    texto_template: str = Field(
        description=(
            "Frase objetiva (máximo 28 palavras) usando placeholders '{id}' (ex.: '{v1}') para TODOS os "
            "números citados, nomeando explicitamente as categorias/períodos relevantes."
        )
    )
    referencias: list[MetricReference] = Field(
        default_factory=list,
        description="Lista exata das referências ao JSON que preenchem os placeholders de `texto_template`.",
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
    descobertas_renderizadas: list[dict[str, str]] = Field(
        default_factory=list,
        description="Lista de {'titulo': ..., 'texto': ...} já com os valores interpolados e formatados em pt-BR.",
    )
    auditoria_aprovada: bool
    numeros_nao_encontrados: list[float] = Field(default_factory=list)
    problemas_auditoria: list[str] = Field(default_factory=list)


REPORT_SYSTEM_PROMPT = """Você é um analista sênior de Business Intelligence redigindo um relatório executivo conciso.
Receba o JSON de estatísticas limpas (`to_report_dict`) e produza uma lista única de 4 a 6 descobertas principais que serão exibidas no topo da Página 1 (antes dos gráficos).

Regras estritas:
1. Bloco único e coeso (4 a 6 descobertas): cubra, nesta ordem lógica:
   - Desempenho geral da métrica principal (total ou média e volume de registros);
   - Concentração e liderança nas principais dimensões categóricas (citando as categorias líderes e seus pesos);
   - Comportamento temporal / variação recente (quando houver série temporal válida) ou destaque comparativo.
2. ZERO dicas estruturais de planilha: NUNCA comente sobre nulos, formatação de células, cabeçalhos, linhas duplicadas ou qualidade da extração. Fale exclusivamente sobre o comportamento dos dados de negócio.
3. Concentração com nomes reais das categorias (NUNCA cite apenas nomes de colunas):
   - PROIBIDO escrever frases genéricas como "O volume está altamente concentrado em COLUNA_A e COLUNA_B" ou "Top 2 de Categoria somam X%".
   - OBRIGATÓRIO citar as categorias dominantes (`principais[i].categoria`) e seus pesos individuais (`principais[i].participacao_percentual`) ou valores (`principais[i].valor`).
   - Exemplo de padrão esperado: "Alta concentração em Categoria X ({v1} do total) e nos itens Categoria Y ({v2}) e Categoria Z ({v3})".
4. Referências determinísticas ao JSON (ZERO números soltos no texto):
   - NUNCA escreva valores numéricos diretamente em `texto_template` (exceto rótulos exatos de período ou nomes de categoria que já contenham dígitos, como '2026-11').
   - Para TODO número citado, insira um placeholder `{v1}`, `{v2}`, ... em `texto_template` e declare a referência correspondente em `referencias` com:
     * `caminho_json`: caminho exato no JSON (ex.: `indicadores.por_categoria[0].principais[0].participacao_percentual`);
     * `entidade`: nome exato da entidade dona do número no mesmo objeto JSON (`categoria`, `coluna` ou `periodo`);
     * `formato`: `'quantidade'`, `'percentual'` ou `'inteiro'`.
   - O código Python validará se `entidade` corresponde ao objeto apontado por `caminho_json` e formatará os números automaticamente no padrão pt-BR (não inclua símbolos de moeda ou unidades inventadas).
5. Respeite o tipo de agregação: se `operacao` for 'media', refira-se sempre à média (nunca chame média de 'total').
6. Série temporal: "último período" é SEMPRE `ultimo_periodo_com_dado`, comparado a `periodo_anterior_com_dado`. Se `ordem_suspeita` for true ou `lacunas_internas` > 0, NÃO conclua nada sobre tendência, pico ou vale temporal.
7. Para relacionar valor e comparativo use somente `razao_valor_comparativo` (já calculada)."""


# ---------------------------------------------------------------------------
# Formatação pt-BR Determinística (sem inventar unidades físicas/monetárias)
# ---------------------------------------------------------------------------
def format_pt_br_value(val: float, fmt: ReferenceFormat = "quantidade") -> str:
    """Formata um número no padrão pt-BR conforme o tipo da variável, sem inventar unidades."""
    num = float(val)
    if abs(num) < 1e-12:
        num = 0.0

    if fmt == "percentual":
        if num != 0.0 and abs(num) < 0.1:
            return f"{num:.2f}".replace(".", ",") + "%"
        return f"{num:.1f}".replace(".", ",") + "%"

    if fmt == "inteiro":
        return f"{int(round(num)):,}".replace(",", ".")

    # fmt == "quantidade"
    abs_v = abs(num)
    if abs_v >= 1_000_000_000:
        scaled = num / 1_000_000_000
        unit = "bilhão" if abs(scaled) < 2.0 else "bilhões"
        formatted = f"{scaled:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
        return f"{formatted} {unit}"

    if abs_v >= 1_000_000:
        scaled = num / 1_000_000
        decimals = 2 if abs(scaled) < 10.0 else 1
        formatted = f"{scaled:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")
        return f"{formatted}M"

    if abs(num - round(num)) < 1e-9:
        return f"{int(round(num)):,}".replace(",", ".")

    if abs_v >= 1.0:
        return f"{num:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")

    trimmed = f"{num:.4f}".rstrip("0").rstrip(".")
    return trimmed.replace(".", ",")


# ---------------------------------------------------------------------------
# Resolução Determinística de Caminhos JSON & Auditoria de Entidade
# ---------------------------------------------------------------------------
_PATH_TOKEN_RE = re.compile(r"([^\.\[\]]+)|\[(\d+)\]")
_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")
_NUM_IN_TEXT_RE = re.compile(r"(?<![\w/-])[-+]?\d+(?:[.,]\d+)?(?:\s?%)?(?![\w/-])")


def _norm_entity(text: Any) -> str:
    s = unicodedata.normalize("NFKC", str(text)).strip().lower()
    return re.sub(r"\s+", " ", s)


def _numbers_in_text(text: str) -> list[float]:
    out: list[float] = []
    for tok in _NUM_IN_TEXT_RE.findall(text):
        try:
            out.append(float(tok.replace("%", "").strip().replace(",", ".")))
        except ValueError:
            continue
    return out


def _collect_string_labels(obj: Any, bucket: set[str]) -> None:
    if isinstance(obj, str):
        s = obj.strip()
        if s:
            bucket.add(s)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_string_labels(v, bucket)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_string_labels(item, bucket)


def _resolve_json_path(
    payload: dict[str, Any], path: str
) -> tuple[float, list[dict[str, Any]], list[int]]:
    """Navega em `payload` seguindo `caminho_json` e retorna (valor_numerico, dicts_ancestrais, indices_lista)."""
    clean = path.strip()
    if clean.startswith("$"):
        clean = clean[1:]
    clean = clean.lstrip(".")
    if not clean:
        raise ValueError("Caminho JSON vazio.")

    pos = 0
    tokens: list[tuple[str, str | int]] = []
    while pos < len(clean):
        if clean[pos] == ".":
            pos += 1
            if pos >= len(clean) or clean[pos] == ".":
                raise ValueError(f"Sintaxe inválida no caminho JSON: '{path}'.")
            continue
        m = _PATH_TOKEN_RE.match(clean, pos)
        if not m:
            raise ValueError(f"Token inválido em '{path}' na posição {pos}.")
        if m.group(1) is not None:
            tokens.append(("key", m.group(1)))
        else:
            tokens.append(("idx", int(m.group(2))))
        pos = m.end()

    curr: Any = payload
    ancestors: list[dict[str, Any]] = []
    list_indices: list[int] = []
    for kind, tok in tokens:
        if kind == "key":
            if not isinstance(curr, dict) or tok not in curr:
                raise KeyError(f"Campo '{tok}' não encontrado em '{path}'.")
            ancestors.append(curr)
            curr = curr[tok]
        else:
            if not isinstance(curr, (list, tuple)) or not (0 <= int(tok) < len(curr)):
                raise IndexError(f"Índice [{tok}] fora dos limites em '{path}'.")
            list_indices.append(int(tok))
            curr = curr[int(tok)]

    if isinstance(curr, bool) or curr is None or not isinstance(curr, (int, float)):
        raise TypeError(f"O destino de '{path}' não é numérico ({type(curr).__name__}).")
    val = float(curr)
    if math.isnan(val) or math.isinf(val):
        raise ValueError(f"Valor inválido (NaN/Inf) em '{path}'.")
    return val, ancestors, list_indices


def _verify_entity_binding(
    ref: MetricReference,
    sentence_template: str,
    ancestors: list[dict[str, Any]],
    list_indices: list[int],
) -> str | None:
    """Verifica se o nó JSON apontado realmente pertence à entidade citada na frase."""
    parent = ancestors[-1] if ancestors else {}
    norm_sentence = _norm_entity(sentence_template)

    # Caso 1: Matriz cruzada (cruzamento_dimensoes.matriz[r][c])
    if "matriz" in parent and "linhas" in parent and "colunas" in parent and len(list_indices) >= 2:
        r_idx, c_idx = list_indices[-2], list_indices[-1]
        linhas = parent.get("linhas", [])
        colunas = parent.get("colunas", [])
        if 0 <= r_idx < len(linhas) and 0 <= c_idx < len(colunas):
            r_ent, c_ent = str(linhas[r_idx]), str(colunas[c_idx])
            if ref.entidade:
                norm_decl = _norm_entity(ref.entidade)
                if _norm_entity(r_ent) not in norm_decl and _norm_entity(c_ent) not in norm_decl:
                    return (
                        f"Referência '{{{ref.id}}}' ({ref.caminho_json}) corresponde a "
                        f"'{r_ent}' × '{c_ent}', não a '{ref.entidade}'."
                    )
            if _norm_entity(r_ent) not in norm_sentence and _norm_entity(c_ent) not in norm_sentence:
                return (
                    f"Referência '{{{ref.id}}}' pertence ao cruzamento '{r_ent}' × '{c_ent}', "
                    "não citado na frase."
                )
        return None

    # Caso 2: Objeto de categoria, período ou coluna
    entity_key: str | None = None
    actual_entity: str | None = None
    for candidate_key in ("categoria", "periodo", "coluna"):
        if candidate_key in parent and parent[candidate_key] is not None:
            entity_key = candidate_key
            actual_entity = str(parent[candidate_key])
            break

    if entity_key is not None and actual_entity is not None:
        if ref.entidade is not None and ref.entidade.strip() != "":
            if _norm_entity(ref.entidade) != _norm_entity(actual_entity):
                return (
                    f"Referência '{{{ref.id}}}' ({ref.caminho_json}) pertence a "
                    f"{entity_key}='{actual_entity}', não a '{ref.entidade}'."
                )
        if entity_key in ("categoria", "periodo") and _norm_entity(actual_entity) not in norm_sentence:
            return (
                f"Referência '{{{ref.id}}}' pertence a {entity_key}='{actual_entity}', "
                "que não está mencionada na frase."
            )
        return None

    # Caso 3: Objeto sem chave direta de entidade (ex.: resumo ou serie_temporal raiz)
    if ref.entidade is not None and ref.entidade.strip() != "":
        allowed_meta = {
            _norm_entity(v)
            for v in parent.values()
            if isinstance(v, str) and v.strip() != ""
        }
        if allowed_meta and _norm_entity(ref.entidade) not in allowed_meta:
            return (
                f"Referência '{{{ref.id}}}' ({ref.caminho_json}) declarou entidade='{ref.entidade}', "
                "incompatível com o escopo do campo no JSON."
            )

    return None


def _resolve_and_audit_findings(
    content: ExecutiveReportContent,
    report_payload: dict[str, Any],
) -> tuple[list[dict[str, str]], bool, list[float], list[str]]:
    """Interpola os placeholders a partir do JSON e audita caminho, entidade e ausência de chutes."""
    rendered: list[dict[str, str]] = []
    problems: list[str] = []
    ungrounded_numbers: list[float] = []

    known_labels: set[str] = set()
    _collect_string_labels(report_payload, known_labels)
    sorted_labels = sorted(known_labels, key=len, reverse=True)

    for idx, item in enumerate(content.descobertas, start=1):
        ref_map: dict[str, MetricReference] = {}
        for ref in item.referencias:
            if ref.id in ref_map:
                problems.append(
                    f"Descoberta {idx}: identificador de referência duplicado '{{{ref.id}}}'."
                )
            ref_map[ref.id] = ref

        placeholders_in_text = _PLACEHOLDER_RE.findall(item.texto_template)
        for ph in placeholders_in_text:
            if ph not in ref_map:
                problems.append(
                    f"Descoberta {idx}: placeholder '{{{ph}}}' usado no texto sem referência declarada."
                )

        resolved_strings: dict[str, str] = {}
        for ref_id, ref in ref_map.items():
            if ref_id not in placeholders_in_text:
                problems.append(
                    f"Descoberta {idx}: referência '{{{ref_id}}}' declarada mas não utilizada no texto."
                )
            try:
                num_val, ancestors, list_indices = _resolve_json_path(
                    report_payload, ref.caminho_json
                )
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                problems.append(f"Descoberta {idx} ('{{{ref_id}}}'): {exc}")
                continue

            binding_err = _verify_entity_binding(
                ref, item.texto_template, ancestors, list_indices
            )
            if binding_err:
                problems.append(f"Descoberta {idx}: {binding_err}")
                continue

            resolved_strings[ref_id] = format_pt_br_value(num_val, ref.formato)

        # Verifica se a IA inseriu números literais soltos fora dos placeholders e rótulos conhecidos
        stripped_template = _PLACEHOLDER_RE.sub(" ", item.texto_template)
        for lbl in sorted_labels:
            if any(ch.isdigit() for ch in lbl):
                stripped_template = stripped_template.replace(lbl, " ")
        for stray in _numbers_in_text(stripped_template):
            if stray not in ungrounded_numbers:
                ungrounded_numbers.append(stray)
            problems.append(
                f"Descoberta {idx}: número literal '{stray}' escrito diretamente no texto sem referência ao JSON."
            )

        def _replace_match(m: re.Match[str]) -> str:
            key = m.group(1)
            return resolved_strings.get(key, f"[{key}]")

        final_text = _PLACEHOLDER_RE.sub(_replace_match, item.texto_template)
        rendered.append({"titulo": item.titulo.strip(), "texto": final_text.strip()})

    if not content.descobertas:
        problems.append("Nenhuma descoberta executiva retornada pela IA.")

    approved = len(problems) == 0 and len(ungrounded_numbers) == 0
    return rendered, approved, ungrounded_numbers, problems


def generate_executive_report(
    report: AnalysisReport,
    client: Any | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> AuditedExecutiveReport:
    """Gera descobertas executivas unificadas, resolve valores do JSON e audita entidades."""
    resolved_model = (model or os.getenv("OPENAI_MODEL", "gpt-5.4-mini")).strip()
    if client is None:
        resolved_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not resolved_key or resolved_key == "cole_sua_chave_localmente":
            raise ExecutiveReportError(
                "OPENAI_API_KEY não configurada. Adicione sua chave no .env ou na barra lateral."
            )
        client = OpenAI(api_key=resolved_key)

    payload = report.to_report_dict()
    user_prompt = (
        "Gere o relatório executivo unificado com base exclusivamente nestes indicadores:\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )

    try:
        response = client.responses.parse(
            model=model or resolved_model,
            instructions=REPORT_SYSTEM_PROMPT,
            input=user_prompt,
            text_format=ExecutiveReportContent,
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

    parsed = getattr(response, "output_parsed", None)
    if parsed is None:
        raise ExecutiveReportError(
            "A IA não retornou um relatório estruturado válido."
        )

    rendered, approved, ungrounded, problems = _resolve_and_audit_findings(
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
        {"titulo": d.titulo, "texto": d.texto_template} for d in c.descobertas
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


def build_report_charts(report: AnalysisReport, max_charts: int = 3) -> list[tuple[str, bytes]]:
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
        {"titulo": d.titulo, "texto": d.texto_template} for d in c.descobertas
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