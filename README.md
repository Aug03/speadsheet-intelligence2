# Spreadsheet Intelligence 2

Aplicação local em Streamlit para análise de planilhas corporativas (`.xlsx`, `.csv`) com foco em **versatilidade**, **zero heurísticas hardcoded de domínio**, **confirmação humana rigorosa antes dos cálculos** e **relatório executivo visual orientado ao perfil dos dados**.

## Arquitetura em 5 Etapas

1. **Ingestão Bruta & Triagem Estrutural (`data_processor.py`):**
   - Remove automaticamente apenas linhas e colunas **100% vazias**.
   - Permite escolher a linha de cabeçalho, excluir rodapés (`TOTAL`), ajustar separador/encoding de CSV e **nomear manualmente colunas `Unnamed:`** que contenham dados úteis antes da chamada à IA.
2. **Inferência Semântica Leve (`schema_inference.py`):**
   - Extrai amostra informativa (priorizando provas de formato decimal/milhar e datas > 12) e consulta a OpenAI (`store=False`, `gpt-5.4-mini` + Pydantic) em 1 única chamada.
   - A IA é proibida de chutar formatos ambíguos (`confianca="incerta"`, `formato="neutro"`) e de assumir ordem cronológica pela ordem de aparição das linhas.
   - Ordena rótulos categóricos de período (`ordem_periodos` por coluna), identifica acumulados (`YTD`, `Ano`, `Total`), avalia ordens candidatas por lacunas na série e sinaliza colunas com blocos inteiros de zeros exatos.
3. **Portão Bloqueante de Confirmação (`app.py` + `check_schema_ready_for_analysis`):**
   - Nenhum cálculo roda antes de você clicar em **Confirmar Esquema e Calcular**.
   - Detecta formatos mistos (`BR` + `US` ou `DMY` + `MDY` na mesma coluna), permite escolher a ordem cronológica candidata com evidência objetiva de lacunas, confirmar quando `Zero = ausente` e revisar a regra de agregação de cada coluna (`Soma + Média` vs. `Apenas Média/Mediana`).
4. **Motor Analítico & Dashboard (`analyzer.py`):**
   - Nunca soma `percentual`, `preco` ou `metrica` (em KPIs, rankings ou séries temporais).
   - Isola todas as irregularidades estruturais da planilha (nulos, duplicatas, erros de fórmula, unidades mistas) exclusivamente na aba de diagnóstico do Dashboard.
5. **Relatório Executivo Visual & Catálogo de Gráficos (`executive_report.py` + `charts_catalog.py`):**
   - Gera um **bloco único de 4 a 6 descobertas principais no topo da Página 1** usando templates com placeholders (`{v1}`, `{v2}`) interpolados deterministicamente do JSON, com formatação pt-BR e auditoria de entidade (`entidade` × `caminho_json`).
   - Seleciona e renderiza automaticamente até **3 gráficos** (0 tokens) dentre 9 modelos disponíveis conforme o perfil estatístico dos dados (série temporal, realizados vs. comparativo, contribuição para variação, rankings, Pareto, composição temporal, matriz cruzada, dispersão e distribuição).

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