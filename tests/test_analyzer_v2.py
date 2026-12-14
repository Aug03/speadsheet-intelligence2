import pandas as pd
import pytest

from analyzer import analyze_dataframe
from data_processor import DataFileError
from executive_report import (
    AuditedExecutiveReport,
    DataInsightItem,
    ExecutiveReportContent,
    generate_executive_report_pdf,
)
from schema_inference import ColumnSchema, PeriodOrderItem, SheetSchema


def test_gatekeeper_blocks_unconfirmed_schema():
    df = pd.DataFrame({"Vendas": ["1,250", "2,500"]})
    unconfirmed = SheetSchema(
        colunas=[
            ColumnSchema(
                coluna="Vendas",
                tipo="numerico",
                papel="valor",
                formato_numero="neutro",
                confianca="incerta",
                justificativa="ambíguo",
            )
        ]
    )
    with pytest.raises(DataFileError, match="ambiguidades"):
        analyze_dataframe(df, unconfirmed)


def test_non_additive_roles_never_sum_in_metrics_rankings_or_series():
    df = pd.DataFrame(
        {
            "Periodo": ["Q1", "Q1", "Q2"],
            "Regiao": ["Sul", "Sul", "Norte"],
            "Margem": ["10,0%", "20,0%", "30,0%"],
        }
    )
    schema = SheetSchema(
        metrica_principal="Margem",
        coluna_data_principal="Periodo",
        colunas=[
            ColumnSchema(
                coluna="Periodo",
                tipo="categorico",
                papel="periodo",
                confianca="alta",
                justificativa="trimestre",
                ordem_periodos=[
                    PeriodOrderItem(rotulo="Q1", ordem=1, eh_agregado=False),
                    PeriodOrderItem(rotulo="Q2", ordem=2, eh_agregado=False),
                ],
            ),
            ColumnSchema(
                coluna="Regiao",
                tipo="categorico",
                confianca="alta",
                justificativa="dimensão",
            ),
            ColumnSchema(
                coluna="Margem",
                tipo="numerico",
                papel="percentual",
                formato_numero="BR",
                confianca="alta",
                justificativa="percentual",
            ),
        ],
    )
    report = analyze_dataframe(df, schema)
    m_entry = report.indicadores["metricas"][0]
    assert "total" not in m_entry
    assert m_entry["media"] == 20.0

    rk = report.indicadores["por_categoria"][0]
    assert rk["operacao"] == "media"
    sul_item = next(x for x in rk["principais"] if x["categoria"] == "Sul")
    assert sul_item["valor"] == 15.0  # média de 10 e 20, jamais 30!

    ts = report.indicadores["serie_temporal"]
    assert ts["operacao"] == "media"
    q1 = next(p for p in ts["periodos"] if p["periodo"] == "Q1")
    assert q1["valor"] == 15.0


def test_categorical_period_excludes_aggregates_and_preserves_gaps_as_none():
    df = pd.DataFrame(
        {
            "Safra": ["25/26-01-MAR", "25/26-02-ABR", "25/26-03-MAI", "YTD 25/26"],
            "Regiao": ["SP", "RJ", "SP", "SP"],
            "Canal": ["Direto", "Indireto", "Direto", "Direto"],
            "Receita": [100.0, 150.0, None, 250.0],
        }
    )
    schema = SheetSchema(
        metrica_principal="Receita",
        coluna_data_principal="Safra",
        colunas=[
            ColumnSchema(
                coluna="Safra",
                tipo="categorico",
                papel="periodo",
                confianca="alta",
                justificativa="safra",
                ordem_periodos=[
                    PeriodOrderItem(rotulo="25/26-01-MAR", ordem=1, eh_agregado=False),
                    PeriodOrderItem(rotulo="25/26-02-ABR", ordem=2, eh_agregado=False),
                    PeriodOrderItem(rotulo="25/26-03-MAI", ordem=3, eh_agregado=False),
                    PeriodOrderItem(rotulo="YTD 25/26", ordem=4, eh_agregado=True),
                ],
            ),
            ColumnSchema(coluna="Regiao", tipo="categorico", confianca="alta", justificativa="dim"),
            ColumnSchema(coluna="Canal", tipo="categorico", confianca="alta", justificativa="dim"),
            ColumnSchema(
                coluna="Receita",
                tipo="numerico",
                papel="valor",
                formato_numero="neutro",
                confianca="alta",
                justificativa="valor",
            ),
        ],
    )
    report = analyze_dataframe(df, schema)
    ts = report.indicadores["serie_temporal"]
    assert [p["periodo"] for p in ts["periodos"]] == [
        "25/26-01-MAR",
        "25/26-02-ABR",
        "25/26-03-MAI",
    ]
    # Período futuro sem realização fica None, não 0.0
    assert ts["periodos"][2]["valor"] is None
    assert ts["periodos_agregados_excluidos"] == [{"periodo": "YTD 25/26", "valor": 250}]

    # Payload do relatório omite ruído estrutural
    rep_dict = report.to_report_dict()
    assert "conversoes" not in rep_dict
    assert "avisos_qualidade" not in rep_dict

    # Gera PDF completo com os 3 gráficos compostos
    audited = AuditedExecutiveReport(
        conteudo=ExecutiveReportContent(
            titulo_relatorio="Analise Comercial",
            sintese_bullets=["Receita avancou 50% entre marco e abril."],
            inferencias=[
                DataInsightItem(
                    titulo="Crescimento no segundo mes",
                    inferencia="A receita subiu de 100 para 150 em abril (+50%).",
                    valores_citados=[100.0, 150.0, 50.0],
                )
            ],
        ),
        auditoria_aprovada=True,
        numeros_nao_encontrados=[],
    )
    pdf_bytes = generate_executive_report_pdf(audited, report=report)
    assert pdf_bytes.startswith(b"%PDF")


def test_high_cardinality_categorical_period_uses_configured_sort_rule():
    labels = [f"2026-W{w:02d}" for w in range(1, 66)]
    df = pd.DataFrame(
        {
            "Semana": list(reversed(labels)),
            "Volume": list(range(1, 66)),
        }
    )
    schema = SheetSchema(
        metrica_principal="Volume",
        coluna_data_principal="Semana",
        colunas=[
            ColumnSchema(
                coluna="Semana",
                tipo="categorico",
                papel="periodo",
                confianca="alta",
                justificativa="65 semanas fiscais",
                ordem_periodos=[],
                ordenacao_alta_cardinalidade="natural",
            ),
            ColumnSchema(
                coluna="Volume",
                tipo="numerico",
                papel="quantidade",
                formato_numero="neutro",
                confianca="alta",
                justificativa="volume",
            ),
        ],
    )
    report = analyze_dataframe(df, schema)
    ts = report.indicadores["serie_temporal"]
    assert ts["inicio"] == "2026-W01"
    assert ts["fim"] == "2026-W65"


def test_non_computational_columns_never_block_gatekeeper():
    df = pd.DataFrame(
        {
            "ID_Cliente": ["00123", "00456"],
            "Obs": ["1,250", "04/05/2026"],
            "Total": [500.0, 700.0],
        }
    )
    schema = SheetSchema(
        metrica_principal="Total",
        colunas=[
            ColumnSchema(
                coluna="ID_Cliente",
                tipo="identificador",
                formato_numero="BR",
                confianca="baixa",
                justificativa="id",
            ),
            ColumnSchema(
                coluna="Obs",
                tipo="texto",
                formato_data="DMY",
                confianca="incerta",
                justificativa="texto livre",
            ),
            ColumnSchema(
                coluna="Total",
                tipo="numerico",
                papel="valor",
                formato_numero="neutro",
                confianca="alta",
                justificativa="total",
            ),
        ],
    )
    report = analyze_dataframe(df, schema)
    assert report.dataframe["ID_Cliente"].tolist() == ["00123", "00456"]
    assert report.indicadores["metricas"][0]["total"] == 1200


def test_audit_report_numbers_catches_hallucinated_figures():
    from executive_report import _audit_report_numbers

    content = ExecutiveReportContent(
        titulo_relatorio="Teste Auditoria",
        sintese_bullets=["Resumo."],
        inferencias=[
            DataInsightItem(
                titulo="Numero inventado",
                inferencia="O faturamento atingiu 999999 reais.",
                valores_citados=[999999.0],
            )
        ],
    )
    ok, missing = _audit_report_numbers(content, {"resumo": {"registros": 10}})
    assert ok is False
    assert missing == [999999.0]
