"""Motor analítico determinístico do spreadsheet-intelligence2.

Princípios:
- Zero heurísticas de domínio ou regex de calendário/idioma.
- Exige esquema validado pelo gatekeeper antes de rodar qualquer cálculo.
- Nunca soma papéis não aditivos ('percentual', 'preco', 'metrica'): calcula apenas
  média, mediana, quartis e dispersão — tanto na tabela de métricas quanto nos rankings
  e na série temporal.
- Séries temporais categóricas obedecem `ColumnSchema.ordem_periodos` (excluindo rótulos
  marcados como `eh_agregado=True` da curva de evolução) e tratam períodos sem registros
  como lacunas (`None`), nunca como queda artificial para zero.
- Separa o payload analítico limpo (`to_report_dict()`) do diagnóstico estrutural da
  planilha (`to_dict()`), garantindo que o relatório PDF foque apenas nos dados.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from data_processor import FORMULA_ERROR_PATTERN, DataFileError, diagnose_dataframe
from schema_inference import (
    MAX_CATEGORICAL_PERIOD_LABELS,
    ColumnSchema,
    DateFormat,
    NumberFormat,
    SheetSchema,
    check_schema_ready_for_analysis,
)

__all__ = ["AnalysisReport", "ColumnProfile", "analyze_dataframe", "parse_number"]

MIN_ROWS_FOR_OUTLIERS = 8
IQR_FACTOR = 1.5
EXTREME_IQR_FACTOR = 3.0
TOP_N = 5
MAX_CATEGORY_COLUMNS = 5
MAX_PERIODS = 36
MISSING_RATIO_ALERT = 0.2
MIN_VALID_YEAR, MAX_VALID_YEAR = 1900, 2100

_BR_THOUSANDS = re.compile(r"^\d{1,3}(?:\.\d{3})+(?:,\d+)?$")
_US_THOUSANDS = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_COMMA_DECIMAL = re.compile(r"^\d+,\d+$")
_PLAIN_NUMBER = re.compile(r"^\d+(?:\.\d+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}")

ADDITIVE_ROLES = {"valor", "quantidade"}
NON_ADDITIVE_ROLES = {"preco", "percentual", "metrica"}
SEVERITY_ORDER = {"alta": 0, "media": 1, "baixa": 2}
STRUCTURAL_ANOMALY_TYPES = {
    "erro_formula",
    "valores_nao_convertidos",
    "coluna_vazia",
    "muitos_ausentes",
    "linhas_duplicadas",
}


@dataclass
class ColumnProfile:
    coluna: str
    tipo: str
    papel: str | None
    preenchidos: int
    ausentes: int
    distintos: int
    percentual_ausente: float


@dataclass
class AnalysisReport:
    resumo: dict[str, Any]
    colunas: list[ColumnProfile]
    conversoes: list[dict[str, Any]]
    indicadores: dict[str, Any]
    anomalias: list[dict[str, Any]]
    avisos_qualidade: list[str]
    dataframe: pd.DataFrame = field(repr=False, compare=False)
    original: pd.DataFrame = field(repr=False, compare=False)

    def registros_afetados(self, anomalia: dict[str, Any]) -> pd.DataFrame | None:
        """Linhas da planilha original afetadas por uma anomalia."""
        positions = anomalia.get("_registros")
        if not positions:
            return None
        frame = self.original.reset_index(drop=True).iloc[positions].copy()
        frame.columns = self.dataframe.columns
        column = anomalia.get("coluna")
        if column in frame.columns:
            frame = frame[[column] + [c for c in frame.columns if c != column]]
        label = "registro"
        while label in frame.columns:
            label = "_" + label
        frame.insert(0, label, [position + 1 for position in positions])
        return frame.reset_index(drop=True)

    def to_dict(self) -> dict[str, Any]:
        """Resumo completo serializável em JSON (usado no Dashboard)."""
        return _clean(
            {
                "resumo": self.resumo,
                "colunas": [asdict(column) for column in self.colunas],
                "conversoes": self.conversoes,
                "indicadores": self.indicadores,
                "anomalias": self.anomalias,
                "avisos_qualidade": self.avisos_qualidade,
            }
        )

    def to_report_dict(self) -> dict[str, Any]:
        """Payload limpo enviado ao Relatório Executivo (sem ruído estrutural da planilha)."""
        data_anomalies = [
            a for a in self.anomalias if a.get("tipo") not in STRUCTURAL_ANOMALY_TYPES
        ]
        return _clean(
            {
                "resumo": self.resumo,
                "indicadores": self.indicadores,
                "anomalias_dados": data_anomalies,
            }
        )

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, allow_nan=False)

    def to_report_json(self, indent: int | None = 2) -> str:
        return json.dumps(
            self.to_report_dict(), ensure_ascii=False, indent=indent, allow_nan=False
        )


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            str(key): _clean(value)
            for key, value in obj.items()
            if not str(key).startswith("_")
        }
    if isinstance(obj, (list, tuple)):
        return [_clean(value) for value in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        number = float(obj)
        if math.isnan(number) or math.isinf(number):
            return None
        if number.is_integer() and abs(number) < 1e15:
            return int(number)
        return round(number, 2 if abs(number) >= 1 else 4)
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, pd.Period):
        return str(obj)
    if obj is pd.NaT or obj is pd.NA:
        return None
    return obj


def _object_series(values: list[Any], index: pd.Index) -> pd.Series:
    return pd.Series(values, index=index, dtype=object)


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    return isinstance(value, float) and math.isnan(value)


def _normalize_cell(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else np.nan
    return np.nan if _is_missing(value) else value


def _format_text_or_id(value: Any) -> Any:
    if _is_missing(value):
        return np.nan
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _unique_names(columns: pd.Index) -> tuple[list[str], list[dict[str, Any]]]:
    used: set[str] = set()
    names: list[str] = []
    notes: list[dict[str, Any]] = []
    for column in columns:
        base = str(column)
        name, counter = base, 1
        while name in used:
            counter += 1
            name = f"{base}_{counter}"
        used.add(name)
        names.append(name)
        if name != base:
            notes.append(
                _note(name, "nome_duplicado_renomeado", detalhe=f"nome original: {base}")
            )
    return names, notes


def _note(column: str, kind: str, **extra: Any) -> dict[str, Any]:
    return {"coluna": column, "conversao": kind, **extra}


def _natural_sort_key(text: str) -> list[Any]:
    parts = re.split(r"(\d+)", str(text))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


# ---------------------------------------------------------------------------
# Parsing objetivo guiado pelo esquema
# ---------------------------------------------------------------------------
def parse_number(value: Any, locale: NumberFormat = "BR") -> float | None:
    """Converte número conforme a localidade definida no esquema ('BR', 'US' ou 'neutro')."""
    if isinstance(value, (bool, np.bool_)) or _is_missing(value):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if not isinstance(value, str):
        return None

    text = value.strip()
    sign = 1.0
    if text.startswith("(") and text.endswith(")"):
        sign, text = -1.0, text[1:-1]
    text = re.sub(r"R\$|\$|\s", "", text, flags=re.IGNORECASE)
    if text.endswith("%"):
        text = text[:-1]
    if text.startswith("-"):
        sign, text = -sign, text[1:]
    elif text.startswith("+"):
        text = text[1:]

    if locale == "US":
        if _US_THOUSANDS.fullmatch(text):
            text = text.replace(",", "")
        elif not _PLAIN_NUMBER.fullmatch(text):
            return None
    elif locale == "BR":
        if _BR_THOUSANDS.fullmatch(text):
            text = text.replace(".", "").replace(",", ".")
        elif _COMMA_DECIMAL.fullmatch(text):
            text = text.replace(",", ".")
        elif not _PLAIN_NUMBER.fullmatch(text):
            return None
    else:
        # neutro: aceita apenas inteiros ou decimais simples com ponto (sem separador de milhar)
        if not _PLAIN_NUMBER.fullmatch(text):
            return None

    return sign * float(text)


def _convert_numeric_series(
    series: pd.Series, locale: NumberFormat
) -> tuple[pd.Series, dict[str, Any]]:
    values = series.dropna()
    if values.empty:
        return pd.Series(np.nan, index=series.index, dtype="float64"), {
            "convertidos": 0,
            "nao_convertidos": 0,
            "exemplos_nao_convertidos": [],
            "_registros": [],
        }

    parsed = pd.to_numeric(
        values.map(lambda v: parse_number(v, locale=locale)), errors="coerce"
    )
    ok = parsed.notna()
    converted = pd.Series(np.nan, index=series.index, dtype="float64")
    converted.loc[parsed.index] = parsed.astype("float64")

    from_text = int(values[ok].map(lambda v: isinstance(v, str)).sum())
    info = {
        "convertidos": from_text,
        "nao_convertidos": int((~ok).sum()),
        "exemplos_nao_convertidos": [str(v) for v in values[~ok].head(3)],
        "_registros": values[~ok].index.tolist(),
    }
    return converted, info


def _convert_date_series(
    series: pd.Series, date_format: DateFormat
) -> tuple[pd.Series, dict[str, Any]]:
    values = series.dropna()
    if values.empty:
        return pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]"), {
            "convertidos": 0,
            "nao_convertidos": 0,
            "exemplos_nao_convertidos": [],
            "_registros": [],
        }

    is_date_obj = values.map(lambda v: isinstance(v, (datetime, date, pd.Timestamp)))
    is_text = values.map(lambda v: isinstance(v, str))

    parts: list[pd.Series] = []
    if is_date_obj.any():
        parts.append(pd.to_datetime(values[is_date_obj], errors="coerce"))

    text = values[is_text].map(str.strip)
    if not text.empty:
        iso = text[text.map(lambda v: bool(_ISO_DATE_RE.match(v)))]
        if not iso.empty:
            normalized_iso = iso.str.replace(r"[/.]", "-", regex=True)
            parts.append(pd.to_datetime(normalized_iso, format="mixed", errors="coerce"))

        non_iso = text.drop(iso.index)
        if not non_iso.empty:
            normalized = non_iso.str.replace(r"[-.]", "/", regex=True)
            dayfirst = date_format != "MDY"
            parts.append(
                pd.to_datetime(
                    normalized, format="mixed", dayfirst=dayfirst, errors="coerce"
                )
            )

    if parts:
        parsed = pd.concat(parts).reindex(series.index)
    else:
        parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    parsed = parsed.where(parsed.dt.year.between(MIN_VALID_YEAR, MAX_VALID_YEAR))
    ok = parsed.loc[values.index].notna()
    from_text = int(is_text[ok].sum())
    info = {
        "convertidos": from_text,
        "nao_convertidos": int((~ok).sum()),
        "exemplos_nao_convertidos": [str(v) for v in values[~ok].head(3)],
        "_registros": values[~ok].index.tolist(),
    }
    return parsed, info


def _apply_column_schema(
    name: str,
    raw: pd.Series,
    col_schema: ColumnSchema,
) -> tuple[pd.Series, str, str | None, list[dict[str, Any]]]:
    """Aplica estritamente o esquema validado a uma coluna."""
    notes: list[dict[str, Any]] = []
    cells = _object_series([_normalize_cell(v) for v in raw.tolist()], raw.index)

    is_error = cells.map(
        lambda v: isinstance(v, str) and bool(FORMULA_ERROR_PATTERN.fullmatch(v))
    )
    if is_error.any():
        notes.append(
            _note(
                name,
                "erros_formula_removidos",
                convertidos=int(is_error.sum()),
                detalhe="células com #REF!, #DIV/0! etc. tratadas como ausentes na análise",
                _registros=is_error[is_error].index.tolist(),
            )
        )
        cells = cells.mask(is_error, np.nan)

    if col_schema.tipo == "vazio" or cells.dropna().empty:
        return cells, "vazio", None, notes

    if col_schema.tipo == "identificador":
        return cells.map(_format_text_or_id).astype(object), "identificador", None, notes

    if col_schema.tipo == "booleano":
        return cells, "booleano", None, notes

    if col_schema.tipo == "data":
        parsed, info = _convert_date_series(cells, col_schema.formato_data)
        if info["convertidos"] or info["nao_convertidos"]:
            notes.append(_note(name, "texto_para_data", **info))
        return parsed, "data", None, notes

    if col_schema.tipo == "numerico":
        converted, info = _convert_numeric_series(cells, col_schema.formato_numero)
        if info["convertidos"] or info["nao_convertidos"]:
            notes.append(_note(name, "texto_para_numero", **info))
        role = col_schema.papel or "metrica"
        return converted, "numerico", role, notes

    if col_schema.tipo == "categorico":
        role = "periodo" if col_schema.papel == "periodo" else None
        return cells.map(_format_text_or_id).astype(object), "categorico", role, notes

    return cells.map(_format_text_or_id).astype(object), "texto", None, notes


def prepare_analysis_frame(
    dataframe: pd.DataFrame,
    schema: SheetSchema,
) -> tuple[pd.DataFrame, list[ColumnProfile], list[dict[str, Any]]]:
    """Gera a cópia limpa, os perfis de coluna e o registro de conversões."""
    source = dataframe.reset_index(drop=True)
    names, conversions = _unique_names(source.columns)
    schema_by_col = {c.coluna: c for c in schema.colunas}

    cleaned: dict[str, pd.Series] = {}
    profiles: list[ColumnProfile] = []

    for position, name in enumerate(names):
        base_name = str(source.columns[position])
        col_schema = schema_by_col.get(base_name) or schema_by_col.get(name)
        if col_schema is None:
            col_schema = ColumnSchema(
                coluna=name,
                tipo="texto",
                confianca="incerta",
                justificativa="Coluna ausente no esquema.",
            )

        series, kind, role, notes = _apply_column_schema(
            name, source.iloc[:, position], col_schema
        )
        if kind == "numerico" and getattr(col_schema, "zero_e_ausente", False):
            n_zero = int((series == 0).sum())
            series = series.where(series != 0)  # zero = "não lançado" (decisão confirmada pelo usuário)
            notes = [*notes, _note(name, "zeros_como_ausentes", quantidade=n_zero)]
        conversions.extend(notes)
        cleaned[name] = series
        filled = int(series.notna().sum())
        profiles.append(
            ColumnProfile(
                coluna=name,
                tipo=kind,
                papel=role,
                preenchidos=filled,
                ausentes=len(series) - filled,
                distintos=int(series.nunique(dropna=True)),
                percentual_ausente=round((len(series) - filled) / len(series) * 100, 2),
            )
        )
    return pd.DataFrame(cleaned, index=source.index), profiles, conversions


# ---------------------------------------------------------------------------
# Indicadores (respeitando aditividade: valor/quantidade somam; preco/percentual/metrica = média)
# ---------------------------------------------------------------------------
def _pick_primary_metric(
    profiles: list[ColumnProfile], schema: SheetSchema
) -> ColumnProfile | None:
    numeric = [p for p in profiles if p.tipo == "numerico" and p.preenchidos > 0]
    if not numeric:
        return None
    if schema.metrica_principal:
        for p in numeric:
            if p.coluna == schema.metrica_principal:
                return p
    for preferred_role in ("valor", "quantidade", "metrica", "preco", "percentual"):
        candidates = [p for p in numeric if p.papel == preferred_role]
        if candidates:
            return candidates[0]
    return numeric[0]


def _pick_comparative_metric(
    profiles: list[ColumnProfile], primary: ColumnProfile | None
) -> ColumnProfile | None:
    if primary is None:
        return None
    for p in profiles:
        if (
            p.tipo == "numerico"
            and p.preenchidos > 0
            and p.coluna != primary.coluna
            and p.papel == primary.papel
        ):
            return p
    return None


def _is_additive(profile: ColumnProfile | None) -> bool:
    if profile is None:
        return True
    return (profile.papel or "metrica") in ADDITIVE_ROLES


def _metric_indicators(df: pd.DataFrame, profiles: list[ColumnProfile]) -> list[dict[str, Any]]:
    indicators = []
    for profile in profiles:
        if profile.tipo != "numerico" or profile.preenchidos == 0:
            continue
        values = df[profile.coluna].dropna()
        role = profile.papel or "metrica"
        item: dict[str, Any] = {
            "coluna": profile.coluna,
            "papel": role,
            "agregacao_principal": "soma" if role in ADDITIVE_ROLES else "media",
        }
        if role in ADDITIVE_ROLES:
            item["total"] = values.sum()
        item.update(
            media=values.mean(),
            desvio_padrao=values.std() if len(values) > 1 else None,
            minimo=values.min(),
            quartil_1=values.quantile(0.25),
            mediana=values.median(),
            quartil_3=values.quantile(0.75),
            maximo=values.max(),
            preenchidos=len(values),
        )
        indicators.append(item)
    return indicators


def _category_rankings(
    df: pd.DataFrame,
    profiles: list[ColumnProfile],
    primary: ColumnProfile | None,
) -> list[dict[str, Any]]:
    # Exclui colunas temporais (papel == 'periodo') dos rankings de dimensão
    candidates = [
        p
        for p in profiles
        if p.tipo == "categorico" and p.papel != "periodo" and p.distintos >= 2
    ]
    candidates = sorted(candidates, key=lambda p: p.distintos)[:MAX_CATEGORY_COLUMNS]

    additive = _is_additive(primary)
    agg_func = "sum" if additive else "mean"
    operation_label = "soma" if additive else "media"

    rankings = []
    for profile in candidates:
        column = profile.coluna
        if primary:
            valid_rows = df[[column, primary.coluna]].dropna()
            if valid_rows.empty:
                continue
            grouped = valid_rows.groupby(column)[primary.coluna].agg([agg_func, "count"])
            grouped = grouped.sort_values(agg_func, ascending=False)
            values_ser, counts = grouped[agg_func], grouped["count"]
            operation = operation_label
            metric_name = primary.coluna
        else:
            counts = df[column].dropna().value_counts()
            if counts.empty:
                continue
            values_ser, operation = counts.astype(float), "contagem"
            metric_name = "registros"

        grand_total = float(values_ser.sum()) if (primary is None or additive) else None
        top = values_ser.head(TOP_N)
        entries = [
            {
                "categoria": category,
                "valor": value,
                "registros": int(counts[category]),
                "participacao_percentual": (
                    value / grand_total * 100
                    if grand_total is not None and grand_total > 0
                    else None
                ),
            }
            for category, value in top.items()
        ]
        rest = values_ser.iloc[TOP_N:]
        top2_share = (
            float(values_ser.iloc[:2].sum()) / grand_total * 100
            if grand_total is not None and grand_total > 0 and len(values_ser) >= 2
            else None
        )
        top3_share = (
            float(values_ser.iloc[:3].sum()) / grand_total * 100
            if grand_total is not None and grand_total > 0 and len(values_ser) >= 3
            else None
        )
        rankings.append(
            {
                "coluna": column,
                "metrica": metric_name,
                "operacao": operation,
                "total_categorias": int(len(values_ser)),
                "concentracao_top2_percentual": top2_share,
                "concentracao_top3_percentual": top3_share,
                "principais": entries,
                "demais": {
                    "categorias": int(len(rest)),
                    "participacao_percentual": (
                        float(rest.sum()) / grand_total * 100
                        if len(rest) and grand_total is not None and grand_total > 0
                        else None
                    ),
                },
            }
        )
    return rankings


def _cross_tabulation(
    df: pd.DataFrame,
    profiles: list[ColumnProfile],
    primary: ColumnProfile | None,
) -> dict[str, Any] | None:
    """Matriz cruzada das 2 principais dimensões categóricas (alimenta o Gráfico 3 composto)."""
    dims = [
        p
        for p in profiles
        if p.tipo == "categorico" and p.papel != "periodo" and 2 <= p.distintos <= 30
    ]
    if len(dims) < 2:
        return None
    dims = sorted(dims, key=lambda p: p.distintos)[:2]
    dim1, dim2 = dims[0].coluna, dims[1].coluna

    additive = _is_additive(primary)
    agg_func = "sum" if additive else "mean"
    op_label = "soma" if additive else "media"

    if primary:
        sub = df[[dim1, dim2, primary.coluna]].dropna()
        if sub.empty:
            return None
        top_r = (
            sub.groupby(dim1)[primary.coluna]
            .agg(agg_func)
            .sort_values(ascending=False)
            .head(5)
            .index.tolist()
        )
        top_c = (
            sub.groupby(dim2)[primary.coluna]
            .agg(agg_func)
            .sort_values(ascending=False)
            .head(4)
            .index.tolist()
        )
        filtered = sub[sub[dim1].isin(top_r) & sub[dim2].isin(top_c)]
        piv = filtered.pivot_table(
            index=dim1,
            columns=dim2,
            values=primary.coluna,
            aggfunc=agg_func,
            fill_value=0.0,
        ).reindex(index=top_r, columns=top_c, fill_value=0.0)
        metric_name = primary.coluna
    else:
        sub = df[[dim1, dim2]].dropna()
        if sub.empty:
            return None
        top_r = sub[dim1].value_counts().head(5).index.tolist()
        top_c = sub[dim2].value_counts().head(4).index.tolist()
        filtered = sub[sub[dim1].isin(top_r) & sub[dim2].isin(top_c)]
        piv = (
            pd.crosstab(filtered[dim1], filtered[dim2])
            .reindex(index=top_r, columns=top_c, fill_value=0)
            .astype(float)
        )
        metric_name = "registros"
        op_label = "contagem"

    return {
        "dimensao_linhas": dim1,
        "dimensao_colunas": dim2,
        "metrica": metric_name,
        "operacao": op_label,
        "linhas": [str(r) for r in piv.index.tolist()],
        "colunas": [str(c) for c in piv.columns.tolist()],
        "matriz": [[float(v) for v in row] for row in piv.values.tolist()],
    }


def _internal_gaps(values: list[float | None]) -> int:
    """Lacunas (None) ENTRE o primeiro e o último ponto com dado."""
    idx = [i for i, v in enumerate(values) if v is not None]
    return 0 if len(idx) < 2 else sum(1 for v in values[idx[0] : idx[-1] + 1] if v is None)


def _ratio_to_comparative(period_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Razão valor/comparativo (%) nos períodos em que AMBOS existem e o comparativo != 0."""
    out = []
    for p in period_items:
        v, c = p.get("valor"), p.get("valor_comparativo")
        if v is not None and c not in (None, 0):
            out.append({"periodo": p["periodo"], "razao_percentual": v / c * 100})
    return out


def _time_series(
    df: pd.DataFrame,
    profiles: list[ColumnProfile],
    primary: ColumnProfile | None,
    comparative: ColumnProfile | None,
    schema: SheetSchema,
) -> dict[str, Any] | None:
    """Constrói série temporal (data nativa ou categórico+período com ordem semântica)."""
    temporal_profiles = [
        p
        for p in profiles
        if (p.tipo == "data" or (p.tipo == "categorico" and p.papel == "periodo"))
        and p.preenchidos > 0
    ]
    if not temporal_profiles:
        return None

    chosen: ColumnProfile | None = None
    if schema.coluna_data_principal:
        for p in temporal_profiles:
            if p.coluna == schema.coluna_data_principal:
                chosen = p
                break
    if chosen is None:
        chosen = max(temporal_profiles, key=lambda p: p.preenchidos)

    additive = _is_additive(primary)
    agg_func = "sum" if additive else "mean"
    op_label = "soma" if primary and additive else ("media" if primary else "contagem")

    # Caso 1: Coluna de data real de calendário
    if chosen.tipo == "data":
        dates = df[chosen.coluna]
        valid = dates.notna()
        periods = dates[valid].dt.to_period("M")

        if primary:
            grouped = df.loc[valid, primary.coluna].groupby(periods).agg([agg_func, "count"])
            monthly = grouped[agg_func].where(grouped["count"] > 0, np.nan)
        else:
            monthly = pd.Series(1.0, index=periods.index).groupby(periods).sum()

        full_range = pd.period_range(monthly.index.min(), monthly.index.max(), freq="M")
        monthly = monthly.reindex(full_range)  # meses sem registros ficam NaN (lacuna real)

        comp_monthly: pd.Series | None = None
        if comparative:
            comp_g = df.loc[valid, comparative.coluna].groupby(periods).agg([agg_func, "count"])
            comp_monthly = comp_g[agg_func].where(comp_g["count"] > 0, np.nan).reindex(full_range)

        last_date = dates[valid].max()
        last_month_end = (last_date + pd.offsets.MonthEnd(0)).normalize()

        shown = monthly.tail(MAX_PERIODS)
        period_items = []
        valid_pairs: list[tuple[str, float]] = []
        for p, val in shown.items():
            p_str = str(p)
            num_val = None if pd.isna(val) else float(val)
            entry: dict[str, Any] = {"periodo": p_str, "valor": num_val}
            if comp_monthly is not None:
                c_val = comp_monthly.loc[p]
                entry["valor_comparativo"] = None if pd.isna(c_val) else float(c_val)
            period_items.append(entry)
            if num_val is not None:
                valid_pairs.append((p_str, num_val))

        prev_change = None
        if len(valid_pairs) >= 2 and valid_pairs[-2][1] != 0:
            prev_change = (valid_pairs[-1][1] - valid_pairs[-2][1]) / abs(valid_pairs[-2][1]) * 100

        best_p = max(valid_pairs, key=lambda x: x[1])[0] if valid_pairs else None
        worst_p = min(valid_pairs, key=lambda x: x[1])[0] if valid_pairs else None

        return {
            "coluna_data": chosen.coluna,
            "metrica": primary.coluna if primary else "registros",
            "metrica_comparativa": comparative.coluna if comparative else None,
            "operacao": op_label,
            "granularidade": "mensal",
            "ultimo_periodo_com_dado": valid_pairs[-1][0] if valid_pairs else None,
            "periodo_anterior_com_dado": valid_pairs[-2][0] if len(valid_pairs) >= 2 else None,
            "razao_valor_comparativo": _ratio_to_comparative(period_items),
            "inicio": dates[valid].min(),
            "fim": last_date,
            "registros_sem_data": int((~valid).sum()),
            "periodos": period_items,
            "periodos_agregados_excluidos": [],
            "melhor_periodo": best_p,
            "pior_periodo": worst_p,
            "variacao_ultimo_periodo_percentual": prev_change,
            "ultimo_periodo_pode_estar_incompleto": bool(last_date.normalize() < last_month_end),
        }

    # Caso 2: Coluna categórica com papel='periodo' (ordem definida pelo esquema/usuário)
    col_schema = next((c for c in schema.colunas if c.coluna == chosen.coluna), None)
    raw_series = df[chosen.coluna]
    valid_mask = raw_series.notna()
    labels_present = list(
        dict.fromkeys(str(v).strip() for v in raw_series[valid_mask].tolist() if str(v).strip())
    )

    excluded_aggregates: list[dict[str, Any]] = []
    ordered_active_labels: list[str] = []

    if col_schema and col_schema.ordem_periodos:
        sorted_items = sorted(col_schema.ordem_periodos, key=lambda x: x.ordem)
        present_set = set(labels_present)
        for item in sorted_items:
            if item.rotulo not in present_set:
                continue
            if item.eh_agregado:
                sub = df.loc[raw_series == item.rotulo]
                agg_val = (
                    float(sub[primary.coluna].dropna().agg(agg_func))
                    if primary and not sub[primary.coluna].dropna().empty
                    else float(len(sub))
                )
                excluded_aggregates.append({"periodo": item.rotulo, "valor": agg_val})
            else:
                ordered_active_labels.append(item.rotulo)
        # Garante inclusão de eventual rótulo novo não listado
        mapped_set = {i.rotulo for i in sorted_items}
        for lbl in labels_present:
            if lbl not in mapped_set:
                ordered_active_labels.append(lbl)
    else:
        # Alta cardinalidade (> 60) ou fallback explícito escolhido pelo usuário
        if col_schema and col_schema.ordenacao_alta_cardinalidade == "aparicao":
            ordered_active_labels = labels_present
        else:
            ordered_active_labels = sorted(labels_present, key=_natural_sort_key)

    period_items = []
    valid_pairs = []
    for lbl in ordered_active_labels[-MAX_PERIODS:]:
        sub = df.loc[raw_series == lbl]
        if primary:
            valid_vals = sub[primary.coluna].dropna()
            num_val = float(valid_vals.agg(agg_func)) if not valid_vals.empty else None
        else:
            num_val = float(len(sub))

        entry = {"periodo": lbl, "valor": num_val}
        if comparative:
            comp_vals = sub[comparative.coluna].dropna()
            entry["valor_comparativo"] = (
                float(comp_vals.agg(agg_func)) if not comp_vals.empty else None
            )
        period_items.append(entry)
        if num_val is not None:
            valid_pairs.append((lbl, num_val))

    prev_change = None
    if len(valid_pairs) >= 2 and valid_pairs[-2][1] != 0:
        prev_change = (valid_pairs[-1][1] - valid_pairs[-2][1]) / abs(valid_pairs[-2][1]) * 100

    best_p = max(valid_pairs, key=lambda x: x[1])[0] if valid_pairs else None
    worst_p = min(valid_pairs, key=lambda x: x[1])[0] if valid_pairs else None

    # Diagnóstico de ordem (neutro): outra ordenação candidata deixaria menos buracos no meio?
    by_label = {p["periodo"]: p["valor"] for p in period_items}
    chosen_labels = [p["periodo"] for p in period_items]
    gaps_chosen = _internal_gaps([by_label[l] for l in chosen_labels])
    alt_orders = [sorted(chosen_labels, key=_natural_sort_key)] + [
        [l for l in labels_present if l in by_label]
    ]
    gaps_alt = min(_internal_gaps([by_label[l] for l in o]) for o in alt_orders)

    return {
        "coluna_data": chosen.coluna,
        "metrica": primary.coluna if primary else "registros",
        "metrica_comparativa": comparative.coluna if comparative else None,
        "operacao": op_label,
        "granularidade": "categorica_ordenada",
        "ultimo_periodo_com_dado": valid_pairs[-1][0] if valid_pairs else None,
        "periodo_anterior_com_dado": valid_pairs[-2][0] if len(valid_pairs) >= 2 else None,
        "lacunas_internas": gaps_chosen,
        "ordem_suspeita": bool(gaps_chosen > 0 and gaps_alt < gaps_chosen),
        "razao_valor_comparativo": _ratio_to_comparative(period_items),
        "inicio": ordered_active_labels[0] if ordered_active_labels else None,
        "fim": ordered_active_labels[-1] if ordered_active_labels else None,
        "registros_sem_data": int((~valid_mask).sum()),
        "periodos": period_items,
        "periodos_agregados_excluidos": excluded_aggregates,
        "melhor_periodo": best_p,
        "pior_periodo": worst_p,
        "variacao_ultimo_periodo_percentual": prev_change,
        "ultimo_periodo_pode_estar_incompleto": False,
    }


# ---------------------------------------------------------------------------
# Anomalias (dados + qualidade estrutural para o Dashboard)
# ---------------------------------------------------------------------------
def _outlier_anomalies(df: pd.DataFrame, profiles: list[ColumnProfile]) -> list[dict[str, Any]]:
    found = []
    for profile in profiles:
        if profile.tipo != "numerico":
            continue
        values = df[profile.coluna].dropna()
        if len(values) < MIN_ROWS_FOR_OUTLIERS:
            continue
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        low, high = q1 - IQR_FACTOR * iqr, q3 + IQR_FACTOR * iqr
        outliers = values[(values < low) | (values > high)]
        if outliers.empty:
            continue
        distance = np.maximum(low - outliers, outliers - high)
        extreme = int((distance > (EXTREME_IQR_FACTOR - IQR_FACTOR) * iqr).sum())
        worst_first = distance.sort_values(ascending=False).index
        found.append(
            {
                "tipo": "outlier_iqr",
                "coluna": profile.coluna,
                "gravidade": "media" if extreme else "baixa",
                "quantidade": int(len(outliers)),
                "percentual_registros": len(outliers) / len(df) * 100,
                "limite_inferior": low,
                "limite_superior": high,
                "descricao": (
                    f"{len(outliers)} valor(es) fora do intervalo esperado "
                    f"(método IQR) em '{profile.coluna}'."
                ),
                "exemplos": [
                    {"registro": int(i) + 1, "valor": float(outliers[i])}
                    for i in worst_first[:TOP_N]
                ],
                "_registros": worst_first.tolist(),
            }
        )
    return found


def _quality_anomalies(
    df: pd.DataFrame,
    profiles: list[ColumnProfile],
    conversions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []

    for item in conversions:
        if item["conversao"] == "erros_formula_removidos":
            found.append(
                {
                    "tipo": "erro_formula",
                    "coluna": item["coluna"],
                    "gravidade": "alta",
                    "quantidade": item["convertidos"],
                    "descricao": f"{item['convertidos']} célula(s) com erro de fórmula em '{item['coluna']}'.",
                    "_registros": item["_registros"],
                }
            )
        elif (
            item["conversao"] in ("texto_para_numero", "texto_para_data")
            and item["nao_convertidos"]
        ):
            found.append(
                {
                    "tipo": "valores_nao_convertidos",
                    "coluna": item["coluna"],
                    "gravidade": "media",
                    "quantidade": item["nao_convertidos"],
                    "descricao": (
                        f"{item['nao_convertidos']} valor(es) de '{item['coluna']}' não puderam "
                        "ser interpretados e foram ignorados nos cálculos."
                    ),
                    "exemplos": item["exemplos_nao_convertidos"],
                    "_registros": item["_registros"],
                }
            )

    for profile in profiles:
        if profile.tipo == "vazio":
            found.append(
                {
                    "tipo": "coluna_vazia",
                    "coluna": profile.coluna,
                    "gravidade": "baixa",
                    "quantidade": profile.ausentes,
                    "descricao": f"A coluna '{profile.coluna}' não possui valores utilizáveis.",
                }
            )
            continue
        if profile.percentual_ausente / 100 > MISSING_RATIO_ALERT:
            found.append(
                {
                    "tipo": "muitos_ausentes",
                    "coluna": profile.coluna,
                    "gravidade": "alta" if profile.percentual_ausente > 50 else "media",
                    "quantidade": profile.ausentes,
                    "percentual_registros": profile.percentual_ausente,
                    "descricao": (
                        f"{profile.percentual_ausente:.1f}% dos registros de "
                        f"'{profile.coluna}' estão ausentes."
                    ),
                    "_registros": df.index[df[profile.coluna].isna()].tolist(),
                }
            )
        if profile.tipo == "numerico" and profile.papel in ("quantidade", "preco"):
            negative_rows = df.index[df[profile.coluna] < 0].tolist()
            negatives = len(negative_rows)
            if negatives:
                found.append(
                    {
                        "tipo": "valores_negativos",
                        "coluna": profile.coluna,
                        "gravidade": "media",
                        "quantidade": negatives,
                        "descricao": (
                            f"{negatives} valor(es) negativo(s) em '{profile.coluna}', "
                            "coluna em que negativos normalmente não são esperados."
                        ),
                        "_registros": negative_rows,
                    }
                )

    duplicates = int(df.duplicated().sum())
    if duplicates:
        members = df[df.duplicated(keep=False)]
        group = members.groupby(list(members.columns), sort=False, dropna=False).ngroup()
        duplicate_rows = group.sort_values(kind="stable").index.tolist()
        found.append(
            {
                "tipo": "linhas_duplicadas",
                "coluna": None,
                "gravidade": "media",
                "quantidade": duplicates,
                "percentual_registros": duplicates / len(df) * 100,
                "descricao": f"{duplicates} registro(s) completamente duplicado(s).",
                "_registros": duplicate_rows,
            }
        )
    return found


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------
def analyze_dataframe(
    dataframe: pd.DataFrame,
    schema: SheetSchema,
    extra_warnings: list[str] | None = None,
) -> AnalysisReport:
    """Executa o motor analítico completo guiado pelo esquema semântico confirmado."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("analyze_dataframe espera um pandas.DataFrame.")
    if not isinstance(schema, SheetSchema):
        raise TypeError("analyze_dataframe requer um SheetSchema validado.")
    if dataframe.empty:
        raise DataFileError("Não há dados para analisar.")

    ready, blockers = check_schema_ready_for_analysis(schema, table=dataframe)
    if not ready:
        raise DataFileError(
            "Esquema possui ambiguidades não resolvidas: " + " | ".join(blockers)
        )

    clean, profiles, conversions = prepare_analysis_frame(dataframe, schema)
    primary = _pick_primary_metric(profiles, schema)
    comparative = _pick_comparative_metric(profiles, primary)
    series = _time_series(clean, profiles, primary, comparative, schema)

    anomalies = _outlier_anomalies(clean, profiles) + _quality_anomalies(
        clean, profiles, conversions
    )
    anomalies.sort(key=lambda a: SEVERITY_ORDER[a["gravidade"]])

    type_counts: dict[str, int] = {}
    for profile in profiles:
        type_counts[profile.tipo] = type_counts.get(profile.tipo, 0) + 1

    summary = {
        "registros": len(clean),
        "colunas": len(profiles),
        "colunas_por_tipo": type_counts,
        "metrica_principal": primary.coluna if primary else None,
        "papel_metrica_principal": primary.papel if primary else None,
        "operacao_metrica_principal": (
            ("soma" if _is_additive(primary) else "media") if primary else None
        ),
        "coluna_data_principal": series["coluna_data"] if series else None,
        "periodo_inicio": series["inicio"] if series else None,
        "periodo_fim": series["fim"] if series else None,
    }
    indicators = {
        "metricas": _metric_indicators(clean, profiles),
        "por_categoria": _category_rankings(clean, profiles, primary),
        "serie_temporal": series,
        "cruzamento_dimensoes": _cross_tabulation(clean, profiles, primary),
    }
    warnings = diagnose_dataframe(dataframe).warnings + list(extra_warnings or [])

    return AnalysisReport(
        resumo=summary,
        colunas=profiles,
        conversoes=conversions,
        indicadores=indicators,
        anomalias=anomalies,
        avisos_qualidade=warnings,
        dataframe=clean,
        original=dataframe,
    )
