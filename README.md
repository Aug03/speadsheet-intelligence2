# Spreadsheet Intelligence 2

Aplicação local em Streamlit para análise de planilhas corporativas (`.xlsx`, `.xls`, `.csv`) com foco em **versatilidade**, **zero heurísticas hardcoded de domínio**, **confirmação humana rigorosa antes dos cálculos** e **relatório executivo visual orientado a gráficos**.

## Arquitetura em 5 Etapas

1. **Ingestão Bruta & Triagem Estrutural (`data_processor.py`):**
   - Remove automaticamente apenas linhas e colunas **100% vazias**.
   - Permite escolher a linha de cabeçalho, excluir rodapés (`TOTAL`), ajustar separador/encoding de CSV e **nomear manualmente colunas `Unnamed:`** que contenham dados úteis antes da chamada à IA.
2. **Inferência Semântica Leve (`schema_inference.py`):**
   - Extrai amostra informativa (priorizando provas de formato decimal/milhar e datas > 12) e consulta a OpenAI (`store=False`, `gpt-5.4-mini` + Pydantic) em 1 única chamada.
   - A IA é proibida de chutar formatos ambíguos (`confianca="incerta"`, `formato="neutro"`).
   - Ordena rótulos categóricos de período (`ordem_periodos` por coluna) e identifica acumulados (`YTD`, `Ano`, `Total`) sem regex hardcoded.
3. **Portão Bloqueante de Confirmação (`app.py` + `check_schema_ready_for_analysis`):**
   - Nenhum cálculo roda antes de você clicar em **Confirmar Esquema e Calcular**.
   - Detecta formatos mistos (`BR` + `US` ou `DMY` + `MDY` na mesma coluna), bloqueia ambiguidades não resolvidas e exibe explicitamente a regra de agregação de cada coluna (`Soma + Média` vs. `Apenas Média/Mediana`).
4. **Motor Analítico & Dashboard (`analyzer.py`):**
   - Nunca soma `percentual`, `preco` ou `metrica` (em KPIs, rankings ou séries temporais).
   - Isola todas as irregularidades estruturais da planilha (nulos, duplicatas, erros de fórmula, unidades mistas) exclusivamente na aba de diagnóstico do Dashboard.
5. **Relatório Executivo Visual (`executive_report.py`):**
   - Gera **3 gráficos compostos** (Evolução Temporal + Variação %, Concentração por Dimensões e Matriz Cruzada/Distribuição) + bullets concisos auditados numericamente.

## Instalação e Execução

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Preencha OPENAI_API_KEY no arquivo .env

pytest -v
python check_api.py
streamlit run app.py
```
