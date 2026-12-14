"""Ingestão bruta, triagem estrutural pelo usuário e diagnósticos para o Dashboard.

Princípios do spreadsheet-intelligence2:
- Zero heurísticas de domínio ou descarte silencioso de colunas com dados.
- Remove automaticamente apenas linhas e colunas 100% vazias.
- Expõe metadados de leitura CSV (separador e encoding detectados) para ajuste manual
  na Etapa 1 caso necessário.
- Detecta colunas sem cabeçalho ('Unnamed: X') que contenham dados preenchidos para que
  o usuário possa nomeá-las ou descartá-las antes da chamada à IA.
- Isola irregularidades estruturais (nulos, duplicatas, erros de fórmula, tipos mistos)
  exclusivamente para o Dashboard (nunca enviadas ao relatório PDF).
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
CSV_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
CSV_SEPARATORS = (";", ",", "\t", "|")
FORMULA_ERROR_PATTERN = re.compile(
    r"^#(?:REF!|DIV/0!|VALUE!|NAME\?|N/A|NUM!|NULL!)$", re.IGNORECASE
)


class DataFileError(Exception):
    """Erro de leitura, formato ou estrutura da planilha."""


@dataclass
class RawGridResult:
    grid: pd.DataFrame
    file_format: str
    csv_encoding: str | None = None
    csv_separator: str | None = None


@dataclass
class UnnamedColumnCandidate:
    coluna_original: str
    indice: int
    preenchidos: int
    total_linhas: int
    percentual_preenchido: float
    exemplos: list[str]


@dataclass
class DataDiagnostics:
    total_linhas: int
    total_colunas: int
    linhas_duplicadas: int
    colunas_vazias: list[str]
    colunas_com_nulos: dict[str, int]
    tipos_mistos: dict[str, list[str]]
    erros_formula: dict[str, int]
    warnings: list[str]


def _read_bytes(
    source: str | Path | bytes | io.BytesIO, filename: str | None = None
) -> tuple[bytes, str]:
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise DataFileError(f"Arquivo não encontrado: {path}")
        return path.read_bytes(), path.name
    if isinstance(source, bytes):
        if not filename:
            raise DataFileError("Nome do arquivo é obrigatório ao passar bytes.")
        return source, filename
    if hasattr(source, "read"):
        raw = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        resolved_name = filename or getattr(source, "name", "")
        if not resolved_name:
            raise DataFileError("Nome do arquivo não identificado.")
        return raw, resolved_name
    raise TypeError("Fonte de dados inválida. Envie caminho, bytes ou buffer.")


def _validate_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DataFileError(
            f"Formato '{ext or 'desconhecido'}' não suportado. Use CSV, XLSX ou XLS."
        )
    return ext


def list_excel_sheets(
    source: str | Path | bytes | io.BytesIO,
    filename: str | None = None,
) -> list[str]:
    """Lista os nomes das abas de um arquivo Excel."""
    raw, resolved_name = _read_bytes(source, filename)
    ext = _validate_extension(resolved_name)
    if ext == ".csv":
        return []
    try:
        with pd.ExcelFile(io.BytesIO(raw)) as xls:
            return list(xls.sheet_names)
    except Exception as exc:
        raise DataFileError(f"Não foi possível abrir o arquivo Excel: {exc}") from exc


def _decode_csv_grid(
    raw: bytes,
    preferred_encoding: str | None = None,
    preferred_separator: str | None = None,
) -> tuple[pd.DataFrame, str, str]:
    if not raw or not raw.strip():
        raise DataFileError("O arquivo CSV está vazio.")

    encodings = (
        [preferred_encoding] + [e for e in CSV_ENCODINGS if e != preferred_encoding]
        if preferred_encoding
        else list(CSV_ENCODINGS)
    )

    best_df: pd.DataFrame | None = None
    best_meta: tuple[str, str] = ("utf-8", ";")
    best_cols = 0

    for enc in encodings:
        try:
            text = raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue

        if preferred_separator:
            candidates = [preferred_separator]
        else:
            sample = text[:8192]
            detected_sep: str | None = None
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters="".join(CSV_SEPARATORS))
                detected_sep = dialect.delimiter
            except csv.Error:
                detected_sep = None

            candidates = (
                [detected_sep] + [s for s in CSV_SEPARATORS if s != detected_sep]
                if detected_sep
                else list(CSV_SEPARATORS)
            )

        for sep in candidates:
            try:
                df = pd.read_csv(
                    io.StringIO(text),
                    sep=sep,
                    header=None,
                    dtype=object,
                    keep_default_na=True,
                )
            except Exception:
                continue
            if df.shape[1] > best_cols:
                best_cols = df.shape[1]
                best_df = df
                best_meta = (enc, sep)
            if preferred_separator or df.shape[1] > 1:
                return df, enc, sep

    if best_df is not None and not best_df.empty:
        return best_df, best_meta[0], best_meta[1]
    raise DataFileError("Não foi possível interpretar o conteúdo do arquivo CSV.")


def _df_map(df: pd.DataFrame, func: Any) -> pd.DataFrame:
    return df.map(func) if hasattr(df, "map") else df.applymap(func)


def _drop_completely_empty_axes(grid: pd.DataFrame) -> pd.DataFrame:
    """Remove apenas linhas e colunas 100% vazias (incluindo strings só de espaços)."""
    cleaned = grid.copy()
    cleaned = _df_map(cleaned,
        lambda v: pd.NA if isinstance(v, str) and v.strip() == "" else v
    )
    cleaned = cleaned.dropna(axis=0, how="all").dropna(axis=1, how="all")
    cleaned = cleaned.reset_index(drop=True)
    cleaned.columns = range(cleaned.shape[1])
    return cleaned


def load_raw_grid_with_meta(
    source: str | Path | bytes | io.BytesIO,
    filename: str | None = None,
    sheet_name: str | int | None = 0,
    csv_encoding: str | None = None,
    csv_separator: str | None = None,
) -> RawGridResult:
    """Carrega a grade bruta e retorna metadados de leitura (útil para ajuste de CSV)."""
    raw, resolved_name = _read_bytes(source, filename)
    if not raw:
        raise DataFileError("O arquivo enviado está vazio.")
    ext = _validate_extension(resolved_name)

    if ext == ".csv":
        grid, used_enc, used_sep = _decode_csv_grid(
            raw,
            preferred_encoding=csv_encoding,
            preferred_separator=csv_separator,
        )
        cleaned = _drop_completely_empty_axes(grid)
        if cleaned.empty or cleaned.shape[0] < 2:
            raise DataFileError(
                "A planilha não possui linhas suficientes para formar cabeçalho e dados."
            )
        return RawGridResult(
            grid=cleaned,
            file_format="csv",
            csv_encoding=used_enc,
            csv_separator=used_sep,
        )

    try:
        target_sheet = 0 if sheet_name is None else sheet_name
        grid = pd.read_excel(
            io.BytesIO(raw),
            sheet_name=target_sheet,
            header=None,
            dtype=object,
        )
    except Exception as exc:
        raise DataFileError(f"Erro ao ler a aba do arquivo Excel: {exc}") from exc

    cleaned = _drop_completely_empty_axes(grid)
    if cleaned.empty or cleaned.shape[0] < 2:
        raise DataFileError(
            "A planilha não possui linhas suficientes para formar cabeçalho e dados."
        )
    return RawGridResult(grid=cleaned, file_format="excel")


def load_raw_grid(
    source: str | Path | bytes | io.BytesIO,
    filename: str | None = None,
    sheet_name: str | int | None = 0,
    csv_encoding: str | None = None,
    csv_separator: str | None = None,
) -> pd.DataFrame:
    """Carrega a planilha como grade bruta e remove somente eixos 100% vazios."""
    return load_raw_grid_with_meta(
        source,
        filename=filename,
        sheet_name=sheet_name,
        csv_encoding=csv_encoding,
        csv_separator=csv_separator,
    ).grid


def extract_table_with_header(
    raw_grid: pd.DataFrame,
    header_row: int = 0,
    ignore_rows: list[int] | None = None,
) -> pd.DataFrame:
    """Fatia a grade bruta usando a linha de cabeçalho e exclusões definidas pelo usuário."""
    if header_row < 0 or header_row >= len(raw_grid) - 1:
        raise DataFileError(
            f"Linha de cabeçalho inválida ({header_row}). Escolha entre 0 e {len(raw_grid) - 2}."
        )

    raw_headers = raw_grid.iloc[header_row].tolist()
    col_names: list[str] = []
    seen_named: dict[str, int] = {}
    for idx, cell in enumerate(raw_headers):
        text = "" if pd.isna(cell) else str(cell).strip()
        if not text:
            col_names.append(f"Unnamed: {idx}")
        else:
            count = seen_named.get(text, 0) + 1
            seen_named[text] = count
            col_names.append(text if count == 1 else f"{text}_{count}")

    ignored = set(ignore_rows or [])
    data_indices = [
        idx for idx in range(header_row + 1, len(raw_grid)) if idx not in ignored
    ]
    if not data_indices:
        raise DataFileError("Nenhuma linha de dados restou após aplicar as exclusões.")

    table = raw_grid.iloc[data_indices].copy()
    table.columns = col_names

    non_empty_mask = ~_df_map(table,
        lambda v: pd.isna(v) or (isinstance(v, str) and v.strip() == "")
    ).all(axis=1)
    table = table.loc[non_empty_mask].reset_index(drop=True)

    if table.empty:
        raise DataFileError("A tabela resultante não contém registros preenchidos.")
    return table


def detect_unnamed_columns(table: pd.DataFrame) -> list[UnnamedColumnCandidate]:
    """Localiza colunas sem cabeçalho ('Unnamed: X') que possuem dados preenchidos."""
    candidates: list[UnnamedColumnCandidate] = []
    total_rows = len(table)
    if total_rows == 0:
        return candidates

    for idx in range(table.shape[1]):
        col_name = str(table.columns[idx])
        if not col_name.startswith("Unnamed:"):
            continue
        series = table.iloc[:, idx]
        non_null = [
            str(v).strip()
            for v in series.tolist()
            if not pd.isna(v) and str(v).strip() != ""
        ]
        if not non_null:
            continue
        examples = list(dict.fromkeys(non_null))[:4]
        candidates.append(
            UnnamedColumnCandidate(
                coluna_original=col_name,
                indice=idx,
                preenchidos=len(non_null),
                total_linhas=total_rows,
                percentual_preenchido=round(len(non_null) / total_rows * 100, 1),
                exemplos=examples,
            )
        )
    return candidates


def apply_user_column_triaging(
    table: pd.DataFrame,
    renamed_map: dict[str, str] | None = None,
    drop_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Aplica renomeações (ex.: colunas Unnamed nomeadas pelo usuário) e descartes pré-IA."""
    to_drop = set(drop_columns or [])
    renames = {
        k: v.strip()
        for k, v in (renamed_map or {}).items()
        if v and v.strip() and k not in to_drop
    }

    kept_positions: list[int] = []
    new_names: list[str] = []

    for idx in range(table.shape[1]):
        orig_name = str(table.columns[idx])
        if orig_name in to_drop:
            continue
        final_name = renames.get(orig_name, orig_name)
        kept_positions.append(idx)
        new_names.append(final_name)

    if not kept_positions:
        raise DataFileError(
            "Todas as colunas foram descartadas. Mantenha ao menos uma coluna."
        )

    if len(set(new_names)) != len(new_names):
        seen: set[str] = set()
        dups: list[str] = []
        for n in new_names:
            if n in seen and n not in dups:
                dups.append(n)
            seen.add(n)
        raise DataFileError(
            "Existem nomes de colunas duplicados após a renomeação: "
            + ", ".join(dups)
            + ". Escolha nomes únicos antes de continuar."
        )

    triaged = table.iloc[:, kept_positions].copy()
    triaged.columns = new_names
    return triaged.reset_index(drop=True)


def diagnose_dataframe(df: pd.DataFrame) -> DataDiagnostics:
    """Auditoria estrutural da planilha (exibida exclusivamente no Dashboard)."""
    total_rows, total_cols = df.shape
    duplicates = int(df.duplicated().sum()) if total_rows else 0

    empty_cols: list[str] = []
    missing_cols: dict[str, int] = {}
    mixed_types: dict[str, list[str]] = {}
    formula_errors: dict[str, int] = {}
    warnings: list[str] = []

    for idx in range(total_cols):
        col_name = str(df.columns[idx])
        series = df.iloc[:, idx]
        normalized = series.map(
            lambda v: pd.NA if isinstance(v, str) and v.strip() == "" else v
        )
        null_count = int(normalized.isna().sum())
        if null_count == total_rows:
            empty_cols.append(col_name)
            continue
        if null_count > 0:
            missing_cols[col_name] = null_count

        non_null = normalized.dropna().tolist()
        py_types: set[str] = set()
        err_count = 0
        for val in non_null:
            if isinstance(val, str):
                if FORMULA_ERROR_PATTERN.fullmatch(val.strip()):
                    err_count += 1
                py_types.add("texto")
            elif isinstance(val, bool):
                py_types.add("booleano")
            elif isinstance(val, (int, float)):
                py_types.add("numero")
            elif isinstance(val, (datetime, date, pd.Timestamp)):
                py_types.add("data")

        if err_count:
            formula_errors[col_name] = err_count
            warnings.append(
                f"Coluna '{col_name}' contém {err_count} célula(s) com erro de fórmula (#REF!, #DIV/0!, etc.)."
            )
        if len(py_types) > 1:
            sorted_types = sorted(py_types)
            mixed_types[col_name] = sorted_types
            warnings.append(
                f"Coluna '{col_name}' mistura tipos diferentes ({', '.join(sorted_types)})."
            )

    if empty_cols:
        warnings.append("Colunas completamente vazias: " + ", ".join(empty_cols) + ".")
    if duplicates:
        warnings.append(
            f"Foram encontradas {duplicates} linha(s) totalmente duplicada(s)."
        )

    return DataDiagnostics(
        total_linhas=total_rows,
        total_colunas=total_cols,
        linhas_duplicadas=duplicates,
        colunas_vazias=empty_cols,
        colunas_com_nulos=missing_cols,
        tipos_mistos=mixed_types,
        erros_formula=formula_errors,
        warnings=warnings,
    )


def prepare_dataframe_for_display(df: pd.DataFrame, max_rows: int = 200) -> pd.DataFrame:
    """Prepara uma cópia segura para exibição no Streamlit (evita erro Arrow em colunas mistas)."""
    preview = df.head(max_rows).copy()
    used: set[str] = set()
    safe_cols: list[str] = []
    for col in preview.columns:
        base = str(col)
        name, n = base, 1
        while name in used:
            n += 1
            name = f"{base}_{n}"
        used.add(name)
        safe_cols.append(name)
    preview.columns = safe_cols

    for idx in range(preview.shape[1]):
        series = preview.iloc[:, idx]
        if series.dtype == object:
            preview.iloc[:, idx] = series.map(
                lambda v: "" if pd.isna(v) else str(v)
            )
    return preview
