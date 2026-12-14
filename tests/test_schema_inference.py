import pandas as pd

from schema_inference import (
    ColumnSchema,
    PeriodOrderItem,
    SheetSchema,
    build_schema_sample,
    check_schema_ready_for_analysis,
    validate_schema_against_data,
)


def test_smart_sample_prioritizes_decisive_examples():
    # 50 datas ambíguas + 1 data decisiva no final
    dates = ["01/02/2026"] * 50 + ["28/02/2026"]
    nums = ["100"] * 50 + ["1.250,50"]
    df = pd.DataFrame({"Data": dates, "Valor": nums})
    sample = build_schema_sample(df, seed=1)
    by_col = {c["coluna"]: c for c in sample["colunas"]}
    assert "28/02/2026" in by_col["Data"]["exemplos_aleatorios"]
    assert "1.250,50" in by_col["Valor"]["exemplos_aleatorios"]


def test_mixed_formats_in_same_column_force_uncertain_and_block():
    df = pd.DataFrame(
        {
            "ValorMisto": ["1.250,50", "1,250.50"],
            "DataMista": ["25/03/2026", "03/25/2026"],
        }
    )
    schema = SheetSchema(
        colunas=[
            ColumnSchema(
                coluna="ValorMisto",
                tipo="numerico",
                papel="valor",
                formato_numero="BR",
                confianca="alta",
                justificativa="teste",
            ),
            ColumnSchema(
                coluna="DataMista",
                tipo="data",
                formato_data="DMY",
                confianca="alta",
                justificativa="teste",
            ),
        ]
    )
    res = validate_schema_against_data(df, schema)
    assert res.pronto_para_calculo is False
    assert set(res.colunas_incertas) == {"ValorMisto", "DataMista"}
    assert any("misto" in a.lower() for a in res.alertas_validacao)


def test_divergence_between_llm_and_data_never_silently_overwrites():
    df = pd.DataFrame({"Dt": ["25/03/2026", "26/03/2026"]})
    schema = SheetSchema(
        colunas=[
            ColumnSchema(
                coluna="Dt",
                tipo="data",
                formato_data="MDY",  # LLM divergiu dos dados
                confianca="alta",
                justificativa="teste",
            )
        ]
    )
    res = validate_schema_against_data(df, schema)
    col = res.schema_validado.colunas[0]
    assert col.formato_data == "MDY"  # não sobrescreveu silenciosamente
    assert col.confianca == "incerta"
    assert res.pronto_para_calculo is False


def test_ambiguous_numbers_and_dates_block_until_resolved():
    df = pd.DataFrame({"Num": ["1,250", "2,500"], "Dt": ["04/05/2026", "06/07/2026"]})
    schema = SheetSchema(
        colunas=[
            ColumnSchema(
                coluna="Num",
                tipo="numerico",
                papel="valor",
                formato_numero="neutro",
                confianca="alta",
                justificativa="teste",
            ),
            ColumnSchema(
                coluna="Dt",
                tipo="data",
                formato_data="neutro",
                confianca="alta",
                justificativa="teste",
            ),
        ]
    )
    res = validate_schema_against_data(df, schema)
    assert res.pronto_para_calculo is False
    ready, blockers = check_schema_ready_for_analysis(res.schema_validado, table=df)
    assert not ready
    assert len(blockers) >= 2


def test_period_order_catches_unmapped_and_duplicate_labels():
    df = pd.DataFrame({"Safra": ["25/26-01-MAR", "25/26-02-ABR", "YTD"]})
    schema = SheetSchema(
        colunas=[
            ColumnSchema(
                coluna="Safra",
                tipo="categorico",
                papel="periodo",
                confianca="alta",
                justificativa="teste",
                ordem_periodos=[
                    PeriodOrderItem(rotulo="25/26-01-MAR", ordem=1, eh_agregado=False),
                    PeriodOrderItem(rotulo="25/26-01-MAR", ordem=2, eh_agregado=False),
                    # '25/26-02-ABR' e 'YTD' omitidos pela IA
                ],
            )
        ]
    )
    res = validate_schema_against_data(df, schema)
    assert res.pronto_para_calculo is False
    assert "Safra" in res.colunas_incertas
