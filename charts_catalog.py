"""Catálogo de gráficos com seleção determinística pelo PERFIL dos dados (0 tokens).

Princípios:
- Nenhuma regra depende de nome de coluna, idioma, domínio ou rótulo. O seletor olha só para a
  FORMA dos dados: tipos/papéis do esquema confirmado, cardinalidades, nº de períodos válidos,
  sobreposição entre métrica e comparativa, correlação numérica.
- Cada entrada do catálogo é (id, família, pontuação, render). Para adicionar um gráfico novo,
  basta registrar uma entrada em `_entries()`.
- Limiares ficam em `CONFIG` (um único lugar), não espalhados pelo código.
- A seleção ocupa "vagas" por família: 1) tempo, 2) estrutura/concentração, 3+) explicação.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyzer import AnalysisReport
from executive_report import _SHORT_FMT, _build_legacy_charts, _fmt_short, _truncate_label

CONFIG = {
    "PARETO_MIN_CATEGORIES": 8,    # só faz sentido Pareto com muitas categorias
    "PARETO_TOP": 15,
    "COMPOSITION_TOP": 5,
    "COMPOSITION_MAX_CATEGORIES": 30,
    "MIN_PERIODS_COMPOSITION": 3,
    "MAX_PERIODS_COMPOSITION": 24,
    "MIN_PAIRS_SCATTER": 30,
    "CORR_MIN": 0.30,
    "SCATTER_MAX_POINTS": 3000,
    "NEGATIVE_SHARE_TOLERANCE": 0.05,
    "CONTRIBUTION_EACH_SIDE": 4,
}

_BLUE, _TEAL, _AMBER, _GREEN, _RED = "#1D4ED8", "#0F766E", "#D97706", "#16A34A", "#DC2626"
_PALETTE = ["#1D4ED8", "#0F766E", "#D97706", "#7C3AED", "#DB2777", "#64748B"]


@dataclass
class Ctx:
    report: AnalysisReport
    df: pd.DataFrame
    ts: dict[str, Any] | None
    primary: str | None
    additive: bool
    agg: str
    cat_dims: list[str]
    period_of_row: pd.Series | None
    cache: dict[str, Any] = field(default_factory=dict)


def _png(fig) -> bytes:
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _style(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _build_ctx(report: AnalysisReport) -> Ctx:
    df = report.dataframe
    ts = report.indicadores.get("serie_temporal")
    primary = report.resumo.get("metrica_principal")
    additive = report.resumo.get("operacao_metrica_principal") == "soma"

    period_of_row = None
    if ts and ts.get("coluna_data") in df.columns:
        col = df[ts["coluna_data"]]
        if ts.get("granularidade") == "mensal":
            period_of_row = col.dt.to_period("M").astype(str).where(col.notna())
        else:
            period_of_row = col.astype(str).str.strip().where(col.notna())

    ranked = [r["coluna"] for r in report.indicadores.get("por_categoria", []) if r.get("coluna") in df.columns]
    period_col = ts.get("coluna_data") if ts else None
    others = [
        p.coluna
        for p in report.colunas
        if p.tipo == "categorico" and p.papel != "periodo" and p.coluna not in ranked and 2 <= p.distintos
    ]
    cat_dims = [c for c in [*ranked, *others] if c != period_col]
    return Ctx(report, df, ts, primary, additive, "sum" if additive else "mean", cat_dims, period_of_row)


def _distinct(ctx: Ctx, dim: str) -> int:
    return int(ctx.df[dim].nunique(dropna=True))


def _first_dim(ctx: Ctx, lo: int, hi: int | None = None) -> str | None:
    for d in ctx.cat_dims:
        n = _distinct(ctx, d)
        if n >= lo and (hi is None or n <= hi):
            return d
    return None


def _valid_period_labels(ctx: Ctx) -> list[str]:
    if not ctx.ts:
        return []
    return [p["periodo"] for p in ctx.ts["periodos"] if p.get("valor") is not None]


# ---------------------------------------------------------------------------
# Gráficos novos
# ---------------------------------------------------------------------------
def _score_attainment(ctx: Ctx) -> float:
    rows = (ctx.ts or {}).get("razao_valor_comparativo") or []
    return 0.95 if len(rows) >= 2 else 0.0


def _render_attainment(ctx: Ctx):
    ts = ctx.ts
    rows = ts["razao_valor_comparativo"]
    labels = [_truncate_label(r["periodo"], 26) for r in rows]
    vals = [r["razao_percentual"] for r in rows]
    fig, ax = plt.subplots(figsize=(8.4, 2.9), dpi=180)
    ax.bar(labels, vals, color=[_GREEN if v >= 100 else _RED for v in vals], alpha=0.85, width=0.55)
    ax.axhline(100, color="#64748B", linewidth=0.9, linestyle="--")
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.1f}%".replace(".", ","), (i, v), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7.5)
    ax.set_title(
        f"{ts['metrica']} ÷ {ts['metrica_comparativa']} (%) nos períodos com ambos", loc="left", color="#0F172A"
    )
    ax.margins(y=0.18)
    plt.setp(ax.get_xticklabels(), rotation=25 if len(vals) > 6 else 0, ha="right" if len(vals) > 6 else "center")
    _style(ax)
    return "Realizado vs Comparativo", _png(fig)


def _score_contribution(ctx: Ctx) -> float:
    ts = ctx.ts or {}
    if not (ts.get("ultimo_periodo_com_dado") and ts.get("periodo_anterior_com_dado")):
        return 0.0
    if ctx.period_of_row is None or not ctx.primary:
        return 0.0
    return 0.9 if _first_dim(ctx, 3) else 0.0


def _render_contribution(ctx: Ctx):
    last, prev = ctx.ts["ultimo_periodo_com_dado"], ctx.ts["periodo_anterior_com_dado"]
    dim = _first_dim(ctx, 3)
    sub = ctx.df.assign(_p=ctx.period_of_row)
    sub = sub[sub["_p"].isin([last, prev])]
    piv = sub.groupby([dim, "_p"])[ctx.primary].agg(ctx.agg).unstack("_p").reindex(columns=[prev, last]).fillna(0.0)
    delta = (piv[last] - piv[prev]).sort_values()
    k = CONFIG["CONTRIBUTION_EACH_SIDE"]
    pick = pd.concat([delta.head(k), delta.tail(k)])
    pick = pick[~pick.index.duplicated()]
    pick = pick[pick != 0]
    if len(pick) < 2:
        return None
    fig, ax = plt.subplots(figsize=(8.4, max(2.4, 0.38 * len(pick) + 1.0)), dpi=180)
    names = [_truncate_label(i, 28) for i in pick.index]
    ax.barh(names, pick.values, color=[_GREEN if v >= 0 else _RED for v in pick.values], alpha=0.85, height=0.62)
    span = float(np.abs(pick.values).max()) or 1.0
    for i, v in enumerate(pick.values):
        ax.text(v + (span * 0.02 if v >= 0 else -span * 0.02), i, _fmt_short(v), va="center", ha="left" if v >= 0 else "right", fontsize=7.2)
    ax.axvline(0, color="#64748B", linewidth=0.8)
    ax.set_xlim(min(0, pick.min()) - span * 0.18, max(0, pick.max()) + span * 0.18)
    ax.xaxis.set_major_formatter(_SHORT_FMT)
    total = float(delta.sum())
    ax.set_title(
        f"O que explica a variação {_truncate_label(prev, 18)} → {_truncate_label(last, 18)} "
        f"por {dim} (total {_fmt_short(total)})",
        loc="left", color="#0F172A",
    )
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    _style(ax)
    return "Contribuição para a Variação", _png(fig)


def _score_pareto(ctx: Ctx) -> float:
    if not (ctx.additive and ctx.primary):
        return 0.0
    return 0.65 if _first_dim(ctx, CONFIG["PARETO_MIN_CATEGORIES"]) else 0.0


def _render_pareto(ctx: Ctx):
    dim = _first_dim(ctx, CONFIG["PARETO_MIN_CATEGORIES"])
    g = ctx.df.groupby(dim)[ctx.primary].sum().sort_values(ascending=False)
    total = float(g.sum())
    if total <= 0 or abs(float(g[g < 0].sum())) > CONFIG["NEGATIVE_SHARE_TOLERANCE"] * total:
        return None
    top = g.head(CONFIG["PARETO_TOP"])
    cum = top.cumsum() / total * 100
    fig, ax = plt.subplots(figsize=(8.4, 3.1), dpi=180)
    ax.bar([_truncate_label(i, 14) for i in top.index], top.values, color=_BLUE, alpha=0.88, width=0.65)
    ax.yaxis.set_major_formatter(_SHORT_FMT)
    ax2 = ax.twinx()
    ax2.plot(range(len(top)), cum.values, color=_AMBER, marker="o", markersize=3.5, linewidth=1.6)
    ax2.axhline(80, color="#64748B", linewidth=0.8, linestyle=":")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("% acumulado", fontsize=7.5)
    n80 = int((cum < 80).sum()) + 1
    ax.set_title(f"Pareto de {dim}: {n80} de {len(g)} categorias somam 80% ({ctx.primary})", loc="left", color="#0F172A")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    _style(ax)
    ax2.spines["top"].set_visible(False)
    return "Concentração Acumulada (Pareto)", _png(fig)


def _score_composition(ctx: Ctx) -> float:
    if not (ctx.additive and ctx.primary) or ctx.period_of_row is None:
        return 0.0
    if len(_valid_period_labels(ctx)) < CONFIG["MIN_PERIODS_COMPOSITION"]:
        return 0.0
    return 0.7 if _first_dim(ctx, 2, CONFIG["COMPOSITION_MAX_CATEGORIES"]) else 0.0


def _render_composition(ctx: Ctx):
    dim = _first_dim(ctx, 2, CONFIG["COMPOSITION_MAX_CATEGORIES"])
    labels = _valid_period_labels(ctx)[-CONFIG["MAX_PERIODS_COMPOSITION"]:]
    sub = ctx.df.assign(_p=ctx.period_of_row)
    sub = sub[sub["_p"].isin(labels)]
    piv = sub.groupby(["_p", dim])[ctx.primary].sum().unstack(dim).reindex(labels).fillna(0.0)
    total = float(piv.values.sum())
    if total <= 0 or abs(float(piv.values[piv.values < 0].sum())) > CONFIG["NEGATIVE_SHARE_TOLERANCE"] * total:
        return None
    keep = piv.sum().sort_values(ascending=False).head(CONFIG["COMPOSITION_TOP"]).index
    out = piv[keep].copy()
    rest = piv.drop(columns=keep).sum(axis=1)
    if float(rest.sum()) > 0:
        out["Outros"] = rest
    share = out.div(out.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
    fig, ax = plt.subplots(figsize=(8.4, 3.2), dpi=180)
    bottom = np.zeros(len(share))
    for i, col in enumerate(share.columns):
        ax.bar(range(len(share)), share[col].values, bottom=bottom, color=_PALETTE[i % len(_PALETTE)], width=0.8, label=_truncate_label(col, 18))
        bottom += share[col].values
    step = max(1, -(-len(share) // 12))
    ax.set_xticks(range(0, len(share), step))
    ax.set_xticklabels([_truncate_label(l, 26) for l in share.index[::step]], rotation=35, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("% do total", fontsize=7.5)
    ax.set_title(f"Composição por {dim} ao longo do tempo (% de {ctx.primary})", loc="left", color="#0F172A")
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _style(ax)
    return "Composição ao Longo do Tempo", _png(fig)


def _best_scatter(ctx: Ctx) -> tuple[str, float, int] | None:
    if "scatter" in ctx.cache:
        return ctx.cache["scatter"]
    best = None
    if ctx.primary:
        for p in ctx.report.colunas:
            if p.tipo != "numerico" or p.coluna == ctx.primary or p.coluna not in ctx.df.columns:
                continue
            pair = ctx.df[[ctx.primary, p.coluna]].dropna()
            if len(pair) < CONFIG["MIN_PAIRS_SCATTER"] or pair.iloc[:, 0].std() == 0 or pair.iloc[:, 1].std() == 0:
                continue
            r = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
            if not np.isnan(r) and (best is None or abs(r) > abs(best[1])):
                best = (p.coluna, r, len(pair))
    ctx.cache["scatter"] = best
    return best


def _score_scatter(ctx: Ctx) -> float:
    b = _best_scatter(ctx)
    return 0.3 + 0.6 * abs(b[1]) if b and abs(b[1]) >= CONFIG["CORR_MIN"] else 0.0


def _render_scatter(ctx: Ctx):
    other, r, n = _best_scatter(ctx)
    pair = ctx.df[[other, ctx.primary]].dropna()
    if len(pair) > CONFIG["SCATTER_MAX_POINTS"]:
        pair = pair.sample(CONFIG["SCATTER_MAX_POINTS"], random_state=0)
    fig, ax = plt.subplots(figsize=(8.4, 3.1), dpi=180)
    ax.scatter(pair[other], pair[ctx.primary], s=9, alpha=0.35, color=_BLUE, edgecolor="none")
    slope, intercept = np.polyfit(pair[other], pair[ctx.primary], 1)
    xs = np.array([pair[other].min(), pair[other].max()])
    ax.plot(xs, slope * xs + intercept, color=_AMBER, linewidth=1.5)
    ax.set_xlabel(other, fontsize=8)
    ax.set_ylabel(ctx.primary, fontsize=8)
    ax.xaxis.set_major_formatter(_SHORT_FMT)
    ax.yaxis.set_major_formatter(_SHORT_FMT)
    ax.set_title(f"{ctx.primary} × {other} (correlação r = {r:.2f}, n = {n})".replace(".", ","), loc="left", color="#0F172A")
    ax.grid(linestyle=":", alpha=0.4)
    _style(ax)
    return "Relação entre Métricas", _png(fig)


# ---------------------------------------------------------------------------
# Seleção
# ---------------------------------------------------------------------------
_NEW_ENTRIES: list[tuple[str, str, Callable[[Ctx], float], Callable[[Ctx], Any]]] = [
    ("attainment", "explicacao", _score_attainment, _render_attainment),
    ("contribution", "explicacao", _score_contribution, _render_contribution),
    ("pareto", "estrutura", _score_pareto, _render_pareto),
    ("composition", "tempo", _score_composition, _render_composition),
    ("scatter", "explicacao", _score_scatter, _render_scatter),
]


def _strip_number(title: str) -> str:
    return re.sub(r"^\d+\.\s*", "", title)


def select_and_render(report: AnalysisReport, max_charts: int = 4) -> list[tuple[str, bytes]]:
    legacy = _build_legacy_charts(report)
    plt.rcParams.update({"font.sans-serif": "DejaVu Sans"})
    ctx = _build_ctx(report)

    ready: dict[str, tuple[str, bytes]] = {}
    scores: dict[str, tuple[float, str]] = {}
    for title, png in legacy:
        t = _strip_number(title)
        if t.startswith("Evolução Temporal"):
            ready["timeseries"], scores["timeseries"] = (t, png), (1.0, "tempo")
        elif t.startswith("Concentração"):
            ready["ranking"], scores["ranking"] = (t, png), (0.9, "estrutura")
        elif t.startswith("Composição Cruzada"):
            ready["cross"], scores["cross"] = (t, png), (0.8, "explicacao")
        else:  # boxplot por grupo / histograma
            ready["distribution"], scores["distribution"] = (t, png), (0.45, "explicacao")
    new_fns: dict[str, Callable[[Ctx], Any]] = {}
    for cid, family, score_fn, render_fn in _NEW_ENTRIES:
        sc = score_fn(ctx)
        if sc > 0:
            scores[cid], new_fns[cid] = (sc, family), render_fn

    def get(cid: str):
        if cid in ready:
            return ready[cid]
        if cid in new_fns:
            try:
                res = new_fns[cid](ctx)
            except Exception:  # um gráfico opcional nunca derruba o relatório
                res = None
            if res:
                ready[cid] = res
                return res
        scores.pop(cid, None)
        return None

    chosen: list[tuple[str, tuple[str, bytes]]] = []

    def take(cid: str) -> bool:
        res = get(cid)
        if res and cid not in {c for c, _ in chosen}:
            chosen.append((cid, res))
            return True
        return False

    # Vaga 1: tempo | Vaga 2: estrutura
    take("timeseries") or take("composition")
    take("ranking") or take("pareto")
    # Vaga 3: explicação preferencial (contribuição > attainment > scatter > cross)
    for cid in ("contribution", "attainment", "scatter", "cross", "distribution"):
        if take(cid):
            break
    # Vaga 4: próxima explicação disponível na mesma ordem
    for cid in ("cross", "scatter", "attainment", "contribution", "distribution"):
        if take(cid):
            break
    # Se ainda faltar vaga (max_charts > 4 ou algum preferencial falhou), completa por score
    while len(chosen) < max_charts:
        taken = {c for c, _ in chosen}
        pool = {c: s for c, (s, _) in scores.items() if c not in taken}
        if not pool:
            break
        for cid in sorted(pool, key=pool.get, reverse=True):
            if take(cid):
                break
        else:
            break

    return [(f"{i}. {res[0]}", res[1]) for i, (_, res) in enumerate(chosen[:max_charts], start=1)]
