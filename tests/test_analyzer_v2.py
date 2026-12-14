import pandas as pd
import pytest

from analyzer import analyze_dataframe
from data_processor import DataFileError
from executive_report import (
    AuditedExecutiveReport,
    ExecutiveFindingItem,
    ExecutiveReportContent,
    MetricReference,
    _resolve_and_audit_findings,
    format_pt_br_value,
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
            descobertas=[
                ExecutiveFindingItem(
                    titulo="Crescimento no segundo mes",
                    texto_template="A receita subiu para {v1} em 25/26-02-ABR ({v2}).",
                    referencias=[
                        MetricReference(
                            id="v1",
                            caminho_json="indicadores.serie_temporal.periodos[1].valor",
                            entidade="25/26-02-ABR",
                            formato="quantidade",
                        ),
                        MetricReference(
                            id="v2",
                            caminho_json="indicadores.serie_temporal.variacao_ultimo_periodo_percentual",
                            formato="percentual",
                        ),
                    ],
                )
            ],
        ),
        descobertas_renderizadas=[
            {
                "titulo": "Crescimento no segundo mes",
                "texto": "A receita subiu para 150 em 25/26-02-ABR (50,0%).",
            }
        ],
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


def test_resolve_and_audit_interpolates_pt_br_and_enforces_entity_binding():
    payload = {
        "resumo": {"registros": 450},
        "indicadores": {
            "metricas": [{"coluna": "Volume", "total": 1774700000}],
            "por_categoria": [
                {
                    "coluna": "Segmento",
                    "principais": [
                        {"categoria": "Posto Revendedor", "valor": 1394914200, "participacao_percentual": 78.6},
                        {"categoria": "Consumidor Final", "valor": 379785800, "participacao_percentual": 21.4},
                    ],
                }
            ],
            "serie_temporal": {"variacao_ultimo_periodo_percentual": -14.9},
        },
    }

    valid_content = ExecutiveReportContent(
        titulo_relatorio="Analise de Volume",
        descobertas=[
            ExecutiveFindingItem(
                titulo="Desempenho e Concentracao",
                texto_template=(
                    "Volume total de {v1} em {v2} registros, com alta concentracao em "
                    "Posto Revendedor ({v3}) e retracao recente de {v4}."
                ),
                referencias=[
                    MetricReference(
                        id="v1",
                        caminho_json="indicadores.metricas[0].total",
                        entidade="Volume",
                        formato="quantidade",
                    ),
                    MetricReference(id="v2", caminho_json="resumo.registros", formato="inteiro"),
                    MetricReference(
                        id="v3",
                        caminho_json="indicadores.por_categoria[0].principais[0].participacao_percentual",
                        entidade="Posto Revendedor",
                        formato="percentual",
                    ),
                    MetricReference(
                        id="v4",
                        caminho_json="indicadores.serie_temporal.variacao_ultimo_periodo_percentual",
                        formato="percentual",
                    ),
                ],
            )
        ],
    )
    rendered, ok, missing, probs = _resolve_and_audit_findings(valid_content, payload)
    assert ok is True, probs
    assert not missing and not probs
    assert rendered[0]["texto"] == (
        "Volume total de 1,77 bilhão em 450 registros, com alta concentracao em "
        "Posto Revendedor (78,6%) e retracao recente de -14,9%."
    )
    assert format_pt_br_value(1_774_700, "quantidade") == "1,77M"

    # Bloqueia número pertencente a 'Consumidor Final' quando atribuído a 'Posto Revendedor'
    wrong_entity = ExecutiveReportContent(
        titulo_relatorio="Teste Entidade Trocada",
        descobertas=[
            ExecutiveFindingItem(
                titulo="Atribuicao errada",
                texto_template="Posto Revendedor responde por {v1} do total.",
                referencias=[
                    MetricReference(
                        id="v1",
                        caminho_json="indicadores.por_categoria[0].principais[1].participacao_percentual",
                        entidade="Posto Revendedor",
                        formato="percentual",
                    )
                ],
            )
        ],
    )
    _, ok2, _, probs2 = _resolve_and_audit_findings(wrong_entity, payload)
    assert ok2 is False
    assert any("Consumidor Final" in p for p in probs2)

    # Bloqueia número literal solto no texto sem referência ao JSON
    stray_num = ExecutiveReportContent(
        titulo_relatorio="Teste Chute",
        descobertas=[
            ExecutiveFindingItem(
                titulo="Numero solto",
                texto_template="O faturamento atingiu 999999 no periodo.",
                referencias=[],
            )
        ],
    )
    _, ok3, missing3, _ = _resolve_and_audit_findings(stray_num, payload)
    assert ok3 is False
    assert missing3 == [999999.0]


# ---------------------------------------------------------------------------
# Regressões genéricas (sem nomes/rótulos de domínio nas regras; só estrutura dos dados)
# ---------------------------------------------------------------------------
def _two_cycle_df():
    keys = []
    for cyc in ("C1", "C2"):
        keys += [f"{cyc}-11-x", f"{cyc}-12-y", f"{cyc}-01-z", f"{cyc}-02-w"]
    real = {k: float(10 + n) for n, k in enumerate(keys)}
    real["C2-11-x"] = real["C2-12-y"] = None  # ainda sem realizado no começo do ciclo 2
    return pd.DataFrame(
        {"P": keys, "Real": [real[k] for k in keys], "Ref": [0.0 if k.startswith("C1") else 70.0 for k in keys]}
    )


def _two_cycle_schema(order, zero_flag=False):
    return SheetSchema(
        metrica_principal="Real",
        coluna_data_principal="P",
        colunas=[
            ColumnSchema(coluna="P", tipo="categorico", papel="periodo", confianca="alta", justificativa="p",
                         ordem_periodos=[PeriodOrderItem(rotulo=l, ordem=i + 1) for i, l in enumerate(order)]),
            ColumnSchema(coluna="Real", tipo="numerico", papel="quantidade", confianca="alta", justificativa="v"),
            ColumnSchema(coluna="Ref", tipo="numerico", papel="quantidade", confianca="alta",
                         justificativa="v", zero_e_ausente=zero_flag),
        ],
    )


def test_validation_exposes_order_candidates_but_never_replaces_ai_order():
    from schema_inference import validate_schema_against_data

    df = _two_cycle_df()
    ai_order = list(dict.fromkeys(df["P"]))
    res = validate_schema_against_data(df, _two_cycle_schema(ai_order))
    kept = [o.rotulo for o in sorted(res.schema_validado.colunas[0].ordem_periodos, key=lambda o: o.ordem)]
    assert kept == ai_order                       # nada é sobrescrito em silêncio
    cand = res.ordens_candidatas["P"]
    assert cand["buracos"]["ia"] > cand["buracos"]["alfanumerica"] == 0
    assert cand["melhor"] == "alfanumerica"
    assert "P" in res.colunas_incertas            # exige decisão humana
    assert any("zeros exatos" in a for a in res.alertas_validacao)  # alerta de zeros em bloco


def test_zero_is_missing_only_when_confirmed_and_analyzer_flags_bad_order():
    df = _two_cycle_df()
    order = sorted(df["P"])
    off = analyze_dataframe(df, _two_cycle_schema(order, zero_flag=False)).indicadores["serie_temporal"]
    assert off["periodos"][0]["valor_comparativo"] == 0.0     # sem decisão do usuário, zero é zero
    rep = analyze_dataframe(df, _two_cycle_schema(order, zero_flag=True))
    on = rep.indicadores["serie_temporal"]
    assert on["periodos"][0]["valor_comparativo"] is None and on["periodos"][-1]["valor_comparativo"] == 70.0
    assert any(c.get("conversao") == "zeros_como_ausentes" for c in rep.conversoes)
    assert on["ordem_suspeita"] is False and on["lacunas_internas"] == 0
    bad = analyze_dataframe(df, _two_cycle_schema(list(dict.fromkeys(df["P"])))).indicadores["serie_temporal"]
    assert bad["ordem_suspeita"] is True and bad["lacunas_internas"] > 0


def test_chart_catalog_returns_distinct_charts_without_crashing():
    from executive_report import build_report_charts

    df = _two_cycle_df()
    rep = analyze_dataframe(df, _two_cycle_schema(sorted(df["P"]), zero_flag=True))
    charts = build_report_charts(rep)
    assert 1 <= len(charts) <= 3 and len({t for t, _ in charts}) == len(charts)
    assert all(png[:4] == b"\x89PNG" for _, png in charts)
