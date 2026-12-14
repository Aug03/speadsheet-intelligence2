import io
import pandas as pd
import pytest

from data_processor import (
    DataFileError,
    apply_user_column_triaging,
    detect_unnamed_columns,
    diagnose_dataframe,
    extract_table_with_header,
    load_raw_grid_with_meta,
)


def test_csv_metadata_and_empty_axes_only():
    csv_bytes = "Regiao;Valor;;\nSul;100;;\n;;;\nNorte;200;;\n".encode("utf-8")
    res = load_raw_grid_with_meta(csv_bytes, filename="vendas.csv")
    assert res.file_format == "csv"
    assert res.csv_separator == ";"
    assert res.grid.shape == (3, 2)


def test_unnamed_columns_detected_and_triaged_by_user():
    raw = pd.DataFrame(
        [
            ["Produto", None, "Receita", None],
            ["Item A", "Online", 1000, "nota lixo"],
            ["Item B", "Loja", 2000, None],
        ]
    )
    table = extract_table_with_header(raw, header_row=0)
    unnamed = detect_unnamed_columns(table)
    assert [u.coluna_original for u in unnamed] == ["Unnamed: 1", "Unnamed: 3"]
    assert unnamed[0].percentual_preenchido == 100.0

    triaged = apply_user_column_triaging(
        table,
        renamed_map={"Unnamed: 1": "Canal"},
        drop_columns=["Unnamed: 3"],
    )
    assert list(triaged.columns) == ["Produto", "Canal", "Receita"]


def test_duplicate_names_after_renaming_raise_error():
    table = pd.DataFrame({"Canal": ["A"], "Unnamed: 1": ["B"]})
    with pytest.raises(DataFileError, match="duplicados"):
        apply_user_column_triaging(table, renamed_map={"Unnamed: 1": "Canal"})


def test_diagnose_dataframe_isolates_structural_issues():
    df = pd.DataFrame(
        {
            "A": [10, "#REF!", 10],
            "B": ["x", None, "x"],
        }
    )
    diag = diagnose_dataframe(df)
    assert diag.linhas_duplicadas == 1
    assert diag.erros_formula == {"A": 1}
    assert "A" in diag.tipos_mistos
