"""Interface completa do Spreadsheet Intelligence 2.

Fluxo rigoroso em 5 etapas:
1. Ingestão Bruta + Triagem Estrutural pelo Usuário (cabeçalho, exclusões, CSV sep/enc
   e nomeação manual de colunas 'Unnamed:' úteis antes da IA).
2. Inferência Semântica Leve (1 chamada API, store=False, IA proibida de chutar formatos).
3. Portão Bloqueante de Confirmação (`st.form` + gatekeeper matemático: nenhum cálculo
   roda antes da confirmação explícita e resolução de ambiguidades).
4. Motor Analítico + Dashboard em 3 Abas (irregularidades estruturais isoladas na Aba 2).
5. Relatório Executivo Visual em PDF (gráficos orientados aos dados + bullets com auditoria numérica).
"""
from __future__ import annotations

import hashlib
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from analyzer import ADDITIVE_ROLES, analyze_dataframe
from data_processor import (
    CSV_ENCODINGS,
    CSV_SEPARATORS,
    DataFileError,
    apply_user_column_triaging,
    detect_unnamed_columns,
    diagnose_dataframe,
    extract_table_with_header,
    list_excel_sheets,
    load_raw_grid_with_meta,
    prepare_dataframe_for_display,
)
from executive_report import (
    ExecutiveReportError,
    format_executive_report_markdown,
    generate_executive_report,
    generate_executive_report_pdf,
)
from schema_inference import (
    MAX_CATEGORICAL_PERIOD_LABELS,
    ColumnSchema,
    PeriodOrderItem,
    SchemaInferenceError,
    SheetSchema,
    build_schema_sample,
    check_schema_ready_for_analysis,
    infer_sheet_schema,
    validate_schema_against_data,
)

load_dotenv()

SEVERITY_LABEL = {"alta": "🔴 Alta", "media": "🟡 Média", "baixa": "🔵 Baixa"}
MAX_ROWS_SHOWN = 200

TIPO_OPTIONS = [
    "numerico",
    "data",
    "categorico",
    "identificador",
    "texto",
    "booleano",
    "vazio",
]
PAPEL_OPTIONS = ["(nenhum)", "valor", "preco", "quantidade", "percentual", "metrica", "periodo"]
FORMATO_NUM_OPTIONS = ["neutro", "BR", "US"]
FORMATO_DATA_OPTIONS = ["neutro", "DMY", "MDY", "ISO"]


def format_number(value: float) -> str:
    number = float(value)
    text = f"{int(number):,}" if number.is_integer() else f"{number:,.2f}"
    return text.replace(",", "X").replace(".", ",").replace("X", ".")


def _file_signature(file_bytes: bytes, sheet_name: str | None) -> str:
    digest = hashlib.sha256(file_bytes).hexdigest()[:16]
    return f"{digest}:{sheet_name or 'csv'}"


def _column_preview_samples(series: pd.Series, limit: int = 3) -> str:
    non_null = [
        str(v).strip()
        for v in series.dropna().tolist()
        if str(v).strip() != ""
    ]
    unique_samples = list(dict.fromkeys(non_null))[:limit]
    return ", ".join(unique_samples) if unique_samples else "—"


def _describe_aggregation_rule(tipo: str, papel: str | None) -> str:
    if tipo == "numerico":
        effective = papel or "metrica"
        if effective in ADDITIVE_ROLES:
            return "Soma Total + Média/Mediana"
        return "Apenas Média/Mediana (NUNCA soma)"
    if tipo == "data" or (tipo == "categorico" and papel == "periodo"):
        return "Eixo Temporal (Cronológico)"
    if tipo == "categorico":
        return "Agrupamento / Ranking"
    if tipo == "identificador":
        return "Contagem de distintos (NUNCA soma)"
    return "Informativo / Filtro"


st.set_page_config(
    page_title="Spreadsheet Intelligence 2",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Barra lateral — Configuração da API
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Configuração da IA")
    env_key = os.getenv("OPENAI_API_KEY", "").strip()
    has_env_key = bool(env_key and env_key != "cole_sua_chave_localmente")

    if has_env_key:
        st.success("OPENAI_API_KEY carregada do .env")
        api_key_input = env_key
    else:
        api_key_input = st.text_input(
            "OPENAI_API_KEY",
            type="password",
            placeholder="sk-proj-...",
            help="Você também pode salvar no arquivo .env na raiz do projeto.",
        ).strip()

    model_options = ["gpt-5.4-nano", "gpt-5.4-mini", "gpt-5.4"]
    default_schema_model = (
        os.getenv("OPENAI_SCHEMA_MODEL") or os.getenv("OPENAI_MODEL", "gpt-5.4-nano")
    ).strip()
    default_report_model = (
        os.getenv("OPENAI_REPORT_MODEL") or os.getenv("OPENAI_MODEL", "gpt-5.4-mini")
    ).strip()

    schema_model_input = st.selectbox(
        "Modelo — Etapa 2 (Esquema)",
        options=model_options,
        index=model_options.index(default_schema_model)
        if default_schema_model in model_options
        else 0,
        help="gpt-5.4-nano é ~73% mais barato e protegido pela validação matemática.",
    )
    report_model_input = st.selectbox(
        "Modelo — Etapa 5 (Relatório)",
        options=model_options,
        index=model_options.index(default_report_model)
        if default_report_model in model_options
        else 1,
        help="gpt-5.4-mini entrega melhor redação executiva.",
    )

    st.divider()
    st.subheader("Telemetria de Tokens & Custo")
    usage_log = st.session_state.get("api_usage_log", {})
    if usage_log:
        total_in = sum(u["input_tokens"] for u in usage_log.values())
        total_cached = sum(u["cached_tokens"] for u in usage_log.values())
        total_out = sum(u["output_tokens"] for u in usage_log.values())
        total_cost = sum(u["cost_usd"] for u in usage_log.values())

        c_u1, c_u2 = st.columns(2)
        c_u1.metric("Custo Acumulado", f"US$ {total_cost:.5f}")
        c_u2.metric("Tokens Totais", f"{total_in + total_out:,}".replace(",", "."))
        st.caption(
            f"Entrada: {total_in:,} ({total_cached:,} em cache) | Saída: {total_out:,}".replace(
                ",", "."
            )
        )
        for step_name, u in usage_log.items():
            st.caption(
                f"• **{step_name}** (`{u['modelo']}`): {u['input_tokens']} in / "
                f"{u['output_tokens']} out → **US$ {u['cost_usd']:.5f}**"
            )
    else:
        st.caption("Nenhuma chamada à API realizada nesta sessão.")

    st.caption(
        "Privacidade: todas as chamadas usam `store=False` e `reasoning='none'`. "
        "Irregularidades estruturais ficam restritas ao Dashboard."
    )

st.title("Spreadsheet Intelligence 2")
st.caption(
    "Versatilidade sem regras hardcoded: triagem estrutural pelo usuário, inferência "
    "semântica sem chutes, portão bloqueante de confirmação e relatório visual."
)

# ---------------------------------------------------------------------------
# Etapa 1 — Upload & Triagem Estrutural pelo Usuário (Pré-IA)
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "1. Selecione uma planilha (.xlsx ou .csv)",
    type=["xlsx", "csv"],
)

if uploaded_file is None:
    st.info("Envie uma planilha para iniciar a triagem estrutural.")
    st.stop()

file_bytes = uploaded_file.getvalue()
selected_sheet = None
is_csv = uploaded_file.name.lower().endswith(".csv")

if not is_csv:
    try:
        sheets = list_excel_sheets(file_bytes, filename=uploaded_file.name)
        selected_sheet = (
            st.selectbox("Selecione a aba", options=sheets)
            if len(sheets) > 1
            else sheets[0]
        )
    except DataFileError as error:
        st.error(str(error))
        st.stop()

csv_sep_override: str | None = None
csv_enc_override: str | None = None
if is_csv:
    with st.expander("Ajuste de leitura CSV (separador e encoding)", expanded=False):
        c_sep, c_enc = st.columns(2)
        with c_sep:
            sep_choice = st.selectbox(
                "Separador de colunas",
                options=["Automático", ";", ",", "\t (Tab)", "|"],
            )
            if sep_choice == "\t (Tab)":
                csv_sep_override = "	"
            elif sep_choice != "Automático":
                csv_sep_override = sep_choice
        with c_enc:
            enc_choice = st.selectbox(
                "Codificação (Encoding)",
                options=["Automático"] + list(CSV_ENCODINGS),
            )
            if enc_choice != "Automático":
                csv_enc_override = enc_choice

try:
    raw_result = load_raw_grid_with_meta(
        file_bytes,
        filename=uploaded_file.name,
        sheet_name=selected_sheet,
        csv_encoding=csv_enc_override,
        csv_separator=csv_sep_override,
    )
    raw_grid = raw_result.grid
except DataFileError as error:
    st.error(str(error))
    st.stop()

if is_csv:
    st.caption(
        f"CSV lido com encoding `{raw_result.csv_encoding}` e separador `{repr(raw_result.csv_separator)}`."
    )

with st.expander("Pré-visualização da grade bruta (primeiras 15 linhas numeradas)", expanded=True):
    preview_grid = prepare_dataframe_for_display(raw_grid.head(15))
    preview_grid.insert(0, "Índice Linha", list(range(len(preview_grid))))
    st.dataframe(preview_grid, use_container_width=True, hide_index=True)

st.subheader("Triagem Estrutural (antes de acionar a IA)")
t_col1, t_col2 = st.columns(2)
with t_col1:
    header_row_input = st.number_input(
        "Índice da linha de cabeçalho (0 = primeira linha)",
        min_value=0,
        max_value=max(0, len(raw_grid) - 2),
        value=0,
        step=1,
    )
with t_col2:
    ignore_rows_str = st.text_input(
        "Índices de linhas a excluir (ex.: rodapés de TOTAL, separados por vírgula)",
        value="",
        placeholder="Ex.: 42, 43",
    )

parsed_ignored: list[int] = []
for tok in ignore_rows_str.split(","):
    tok = tok.strip()
    if tok.isdigit():
        parsed_ignored.append(int(tok))

try:
    extracted_table = extract_table_with_header(
        raw_grid, header_row=int(header_row_input), ignore_rows=parsed_ignored
    )
except DataFileError as error:
    st.error(str(error))
    st.stop()

# Triagem de colunas Unnamed: com dados úteis (usuário nomeia antes da IA)
unnamed_candidates = detect_unnamed_columns(extracted_table)
renamed_map: dict[str, str] = {}
dropped_pre_ai: list[str] = []

if unnamed_candidates:
    st.markdown("**Colunas sem cabeçalho (`Unnamed:`) detectadas com dados preenchidos**")
    st.caption(
        "Dê um nome de negócio para incluir a coluna na inferência da IA ou marque **Descartar** se for lixo/anotação auxiliar."
    )
    unnamed_rows = [
        {
            "coluna_original": item.coluna_original,
            "preenchido": f"{item.percentual_preenchido:.1f}% ({item.preenchidos}/{item.total_linhas})",
            "exemplos": ", ".join(item.exemplos),
            "novo_nome": "",
            "descartar": False,
        }
        for item in unnamed_candidates
    ]
    edited_unnamed = st.data_editor(
        pd.DataFrame(unnamed_rows),
        use_container_width=True,
        hide_index=True,
        disabled=["coluna_original", "preenchido", "exemplos"],
        column_config={
            "coluna_original": st.column_config.TextColumn("Coluna Original"),
            "preenchido": st.column_config.TextColumn("Preenchimento"),
            "exemplos": st.column_config.TextColumn("Amostra de Valores"),
            "novo_nome": st.column_config.TextColumn(
                "Nome da Coluna (preencha para usar)",
                help="Digite um nome claro (ex.: Canal, Observação) para a IA analisar esta coluna.",
            ),
            "descartar": st.column_config.CheckboxColumn("Descartar", default=False),
        },
        key=f"unnamed_editor:{_file_signature(file_bytes, selected_sheet)}:{header_row_input}",
    )

    unresolved_unnamed: list[str] = []
    for _, urow in edited_unnamed.iterrows():
        orig = str(urow["coluna_original"])
        new_n = str(urow["novo_nome"] or "").strip()
        if bool(urow["descartar"]):
            dropped_pre_ai.append(orig)
        elif new_n:
            renamed_map[orig] = new_n
        else:
            unresolved_unnamed.append(orig)

    if unresolved_unnamed:
        st.info(
            "Dê um nome ou marque **Descartar** para: " + ", ".join(unresolved_unnamed)
        )

try:
    triaged_table = apply_user_column_triaging(
        extracted_table, renamed_map=renamed_map, drop_columns=dropped_pre_ai
    )
except DataFileError as error:
    st.error(str(error))
    st.stop()

# ---------------------------------------------------------------------------
# Etapa 2 — Inferência Semântica Leve via OpenAI (1 chamada, store=False)
# ---------------------------------------------------------------------------
st.divider()
st.header("2. Inferência Semântica (IA)")

preview_payload = build_schema_sample(triaged_table)
with st.expander("Transparência: amostra exata enviada à OpenAI (store=False)", expanded=False):
    st.json(preview_payload, expanded=False)

triage_sig = hashlib.sha256(
    f"{_file_signature(file_bytes, selected_sheet)}:{header_row_input}:{parsed_ignored}:{list(triaged_table.columns)}".encode()
).hexdigest()[:16]
schema_cache_key = f"v2_schema:{triage_sig}"
confirmed_flag_key = f"v2_confirmed:{triage_sig}"

col_b1, col_b2 = st.columns([2, 1])
with col_b1:
    run_ai_schema = st.button(
        "Classificar colunas com IA",
        type="primary",
        disabled=not bool(api_key_input),
    )
with col_b2:
    if schema_cache_key in st.session_state and st.button("Reclassificar com IA"):
        del st.session_state[schema_cache_key]
        st.session_state.pop(confirmed_flag_key, None)
        run_ai_schema = True

if not api_key_input:
    st.warning("Configure `OPENAI_API_KEY` no `.env` ou na barra lateral para prosseguir.")

if run_ai_schema:
    with st.spinner("Classificando semântica e validando regras matemáticas..."):
        try:
            schema_usage = {}
            inferred, _ = infer_sheet_schema(
                triaged_table,
                model=schema_model_input,
                api_key=api_key_input,
                usage_sink=schema_usage,
            )
            if schema_usage:
                st.session_state.setdefault("api_usage_log", {})[
                    f"Esquema ({triage_sig[:6]})"
                ] = schema_usage
            validation = validate_schema_against_data(triaged_table, inferred)
            st.session_state[schema_cache_key] = validation
            st.session_state.pop(confirmed_flag_key, None)
        except (SchemaInferenceError, DataFileError) as error:
            st.error(str(error))

if schema_cache_key not in st.session_state:
    st.info("Clique em **Classificar colunas com IA** após concluir a triagem acima.")
    st.stop()

validation = st.session_state[schema_cache_key]
current_schema: SheetSchema = validation.schema_validado

# ---------------------------------------------------------------------------
# Etapa 3 — Portão Bloqueante de Confirmação do Esquema
# ---------------------------------------------------------------------------
st.divider()
st.header("3. Confirmação Obrigatória do Esquema")

for alert in validation.alertas_validacao:
    st.warning(f"Validação matemática: {alert}")
for unit_warn in validation.avisos_unidades_mistas:
    st.info(unit_warn)

# Escolha da ordem cronológica (fora do form para reagir na hora). Mostra a evidência objetiva:
# quantos buracos cada ordem candidata deixa no meio da série de dados.
order_choice: dict[str, str] = {}
_ORDER_LABELS = {"ia": "Ordem sugerida pela IA", "alfanumerica": "Alfanumérica dos rótulos", "aparicao": "Ordem de aparição na planilha"}
for _col, _cand in validation.ordens_candidatas.items():
    _opts = list(_cand["candidatas"].keys())
    order_choice[_col] = st.radio(
        f"Ordem cronológica de `{_col}`",
        options=_opts,
        index=_opts.index(_cand["melhor"]),
        format_func=lambda k, c=_cand: (
            f"{_ORDER_LABELS[k]} - começa em {c['candidatas'][k][0]}, "
            f"termina em {c['candidatas'][k][-1]} ({c['buracos'][k]} buraco(s) na série)"
        ),
        key=f"order_choice:{triage_sig}:{_col}",
        horizontal=False,
    )

with st.form(key=f"confirm_form:{triage_sig}"):
    st.caption(
        "Os cálculos e gráficos só são executados após você revisar a tabela abaixo e clicar em **Confirmar Esquema e Calcular**."
    )

    existing_map = {c.coluna: c for c in current_schema.colunas}
    editor_rows = []
    for col in triaged_table.columns:
        col_str = str(col)
        series = triaged_table[col]
        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0]
        c_obj = existing_map.get(col_str)
        tipo_val = c_obj.tipo if c_obj else "texto"
        papel_val = c_obj.papel if c_obj else None
        editor_rows.append(
            {
                "usar": tipo_val != "vazio",
                "coluna": col_str,
                "amostra": _column_preview_samples(series),
                "confianca": c_obj.confianca if c_obj else "incerta",
                "tipo": tipo_val,
                "papel": papel_val or "(nenhum)",
                "agregacao": _describe_aggregation_rule(tipo_val, papel_val),
                "formato_numero": c_obj.formato_numero if c_obj else "neutro",
                "formato_data": c_obj.formato_data if c_obj else "neutro",
                "zero_ausente": bool(c_obj.zero_e_ausente) if c_obj else False,
                "justificativa": c_obj.justificativa if c_obj else "Revise manualmente.",
            }
        )

    edited_df = st.data_editor(
        pd.DataFrame(editor_rows),
        use_container_width=True,
        hide_index=True,
        disabled=["coluna", "amostra", "confianca", "agregacao", "justificativa"],
        column_config={
            "usar": st.column_config.CheckboxColumn("Usar", default=True),
            "coluna": st.column_config.TextColumn("Coluna"),
            "amostra": st.column_config.TextColumn("Amostra"),
            "confianca": st.column_config.TextColumn("Status"),
            "tipo": st.column_config.SelectboxColumn("Tipo", options=TIPO_OPTIONS, required=True),
            "papel": st.column_config.SelectboxColumn("Papel de Negócio", options=PAPEL_OPTIONS, required=True),
            "agregacao": st.column_config.TextColumn("Regra de Cálculo"),
            "formato_numero": st.column_config.SelectboxColumn("Formato Número", options=FORMATO_NUM_OPTIONS, required=True),
            "formato_data": st.column_config.SelectboxColumn("Formato Data", options=FORMATO_DATA_OPTIONS, required=True),
            "zero_ausente": st.column_config.CheckboxColumn("Zero = ausente", help="Marque se zero exato significa 'dado não lançado' (e não zero real). Só vale para colunas numéricas."),
            "justificativa": st.column_config.TextColumn("Observação"),
        },
    )

    # Reconstrói colunas preliminares para exibir seletores de métrica/período e ordem temporal
    draft_cols: list[ColumnSchema] = []
    kept_names: list[str] = []
    for _, row in edited_df.iterrows():
        if not bool(row["usar"]):
            continue
        col_name = str(row["coluna"])
        kept_names.append(col_name)
        tipo_r = str(row["tipo"])
        papel_r = None if row["papel"] == "(nenhum)" else str(row["papel"])
        if tipo_r != "numerico" and papel_r != "periodo":
            papel_r = None
        orig_c = existing_map.get(col_name)
        draft_cols.append(
            ColumnSchema(
                coluna=col_name,
                tipo=tipo_r,
                papel=papel_r,
                formato_numero=str(row["formato_numero"]) if tipo_r == "numerico" else "neutro",
                formato_data=str(row["formato_data"]) if tipo_r == "data" else "neutro",
                zero_e_ausente=bool(row["zero_ausente"]) if tipo_r == "numerico" else False,
                confianca="alta",
                justificativa=str(row["justificativa"]),
                ordem_periodos=orig_c.ordem_periodos if orig_c else [],
                ordenacao_alta_cardinalidade=(
                    orig_c.ordenacao_alta_cardinalidade if orig_c else "natural"
                ),
            )
        )

    num_choices = [c.coluna for c in draft_cols if c.tipo == "numerico"]
    time_choices = [
        c.coluna
        for c in draft_cols
        if c.tipo == "data" or (c.tipo == "categorico" and c.papel == "periodo")
    ]

    sel_c1, sel_c2 = st.columns(2)
    with sel_c1:
        def_m = (
            num_choices.index(current_schema.metrica_principal)
            if current_schema.metrica_principal in num_choices
            else 0
        )
        chosen_metric = (
            st.selectbox("Métrica principal (KPIs e Gráficos)", options=num_choices, index=def_m)
            if num_choices
            else None
        )
    with sel_c2:
        def_t = (
            time_choices.index(current_schema.coluna_data_principal)
            if current_schema.coluna_data_principal in time_choices
            else 0
        )
        chosen_time = (
            st.selectbox("Coluna temporal principal (Eixo X)", options=time_choices, index=def_t)
            if time_choices
            else None
        )

    # Revisão de ordem cronológica para colunas categóricas de período
    period_editors: dict[str, pd.DataFrame] = {}
    high_card_modes: dict[str, str] = {}
    for c_item in draft_cols:
        if c_item.tipo == "categorico" and c_item.papel == "periodo":
            unique_vals = list(
                dict.fromkeys(
                    str(v).strip()
                    for v in triaged_table[c_item.coluna].dropna().tolist()
                    if str(v).strip()
                )
            )
            if len(unique_vals) <= MAX_CATEGORICAL_PERIOD_LABELS:
                st.markdown(f"**Ordem cronológica dos períodos — `{c_item.coluna}`**")
                st.caption(
                    "Ajuste a numeração se necessário e marque **Agregado (YTD/Total)** nos rótulos que não devem entrar na linha de evolução."
                )
                order_map = {p.rotulo: p for p in c_item.ordem_periodos}
                _mode = order_choice.get(c_item.coluna)
                _cand = validation.ordens_candidatas.get(c_item.coluna)
                _rank = (
                    {l: i for i, l in enumerate(_cand["candidatas"][_mode], start=1)}
                    if _cand and _mode
                    else {}
                )
                p_rows = []
                for idx_p, lbl in enumerate(unique_vals, start=1):
                    existing_p = order_map.get(lbl)
                    p_rows.append(
                        {
                            "ordem": _rank.get(lbl, (len(_rank) + idx_p) if _rank else (existing_p.ordem if existing_p else idx_p)),
                            "rotulo": lbl,
                            "eh_agregado": existing_p.eh_agregado if existing_p else False,
                        }
                    )
                p_rows.sort(key=lambda r: r["ordem"])
                period_editors[c_item.coluna] = st.data_editor(
                    pd.DataFrame(p_rows),
                    use_container_width=True,
                    hide_index=True,
                    disabled=["rotulo"],
                    column_config={
                        "ordem": st.column_config.NumberColumn("Ordem", min_value=1, step=1),
                        "rotulo": st.column_config.TextColumn("Rótulo na Planilha"),
                        "eh_agregado": st.column_config.CheckboxColumn("Agregado (YTD/Total)"),
                    },
                    key=f"period_order:{triage_sig}:{c_item.coluna}:{order_choice.get(c_item.coluna, '')}",
                )
            else:
                st.info(
                    f"Coluna `{c_item.coluna}` tem {len(unique_vals)} períodos (> {MAX_CATEGORICAL_PERIOD_LABELS}). Escolha a regra de ordenação:"
                )
                high_card_modes[c_item.coluna] = st.selectbox(
                    f"Ordenação para `{c_item.coluna}`",
                    options=["natural", "aparicao"],
                    format_func=lambda x: (
                        "Ordem natural / alfabética"
                        if x == "natural"
                        else "Ordem de aparição na planilha"
                    ),
                    key=f"hc_mode:{triage_sig}:{c_item.coluna}",
                )

    submitted_confirmation = st.form_submit_button(
        "Confirmar Esquema e Calcular",
        type="primary",
    )

if submitted_confirmation:
    if not kept_names:
        st.error("Selecione ao menos uma coluna para analisar.")
        st.session_state.pop(confirmed_flag_key, None)
    else:
        final_cols: list[ColumnSchema] = []
        for c_item in draft_cols:
            updated_orders = c_item.ordem_periodos
            if c_item.coluna in period_editors:
                p_df = period_editors[c_item.coluna]
                updated_orders = [
                    PeriodOrderItem(
                        rotulo=str(pr["rotulo"]),
                        ordem=int(pr["ordem"]),
                        eh_agregado=bool(pr["eh_agregado"]),
                    )
                    for _, pr in p_df.iterrows()
                ]
            hc_mode = high_card_modes.get(c_item.coluna, c_item.ordenacao_alta_cardinalidade)
            final_cols.append(
                c_item.model_copy(
                    update={
                        "confianca": "alta",
                        "ordem_periodos": updated_orders,
                        "ordenacao_alta_cardinalidade": hc_mode,
                    }
                )
            )

        candidate_schema = SheetSchema(
            metrica_principal=chosen_metric,
            coluna_data_principal=chosen_time,
            colunas=final_cols,
        )
        active_sub = triaged_table[kept_names].copy()
        ready, blockers = check_schema_ready_for_analysis(candidate_schema, table=active_sub)
        if not ready:
            st.error(
                "Não foi possível confirmar porque ainda há ambiguidades pendentes:\n- "
                + "\n- ".join(blockers)
            )
            st.session_state.pop(confirmed_flag_key, None)
        else:
            st.session_state[confirmed_flag_key] = (candidate_schema, active_sub)

if confirmed_flag_key not in st.session_state:
    st.info("Revise o esquema acima e clique em **Confirmar Esquema e Calcular** para liberar os resultados.")
    st.stop()

confirmed_schema, active_table = st.session_state[confirmed_flag_key]

# ---------------------------------------------------------------------------
# Etapa 4 — Motor Analítico & Dashboard em 3 Abas
# ---------------------------------------------------------------------------
st.divider()
st.header("4. Dashboard Analítico")

try:
    diagnostics = diagnose_dataframe(active_table)
    report = analyze_dataframe(
        active_table,
        schema=confirmed_schema,
        extra_warnings=validation.avisos_unidades_mistas,
    )
except DataFileError as error:
    st.error(str(error))
    st.stop()

summary = report.resumo
kpis = [
    ("Registros válidos", f"{summary['registros']:,}".replace(",", "."), None),
    ("Colunas analisadas", str(summary["colunas"]), None),
    ("Irregularidades", str(len(report.anomalias)), "Detalhes na aba Irregularidades Estruturais"),
]
primary = summary["metrica_principal"]
if primary:
    metric_entry = next(
        (m for m in report.indicadores["metricas"] if m["coluna"] == primary), None
    )
    if metric_entry and "total" in metric_entry:
        kpis.insert(0, (f"Total — {primary}", format_number(metric_entry["total"]), None))
    elif metric_entry:
        kpis.insert(0, (f"Média — {primary}", format_number(metric_entry["media"]), None))

if summary["periodo_inicio"] is not None:
    p_ini, p_fim = summary["periodo_inicio"], summary["periodo_fim"]
    period_str = (
        f"{p_ini:%d/%m/%Y} a {p_fim:%d/%m/%Y}"
        if hasattr(p_ini, "strftime")
        else f"{p_ini} a {p_fim}"
    )
    kpis.append(("Período", period_str, f"Eixo: {summary['coluna_data_principal']}"))

for slot, (label, val, help_txt) in zip(st.columns(len(kpis)), kpis):
    slot.metric(label, val, help=help_txt)

tab_dash, tab_anom, tab_data = st.tabs(
    [
        "Indicadores & Gráficos",
        "Irregularidades Estruturais & Qualidade (Só Dashboard)",
        "Dados Limpos & JSON",
    ]
)

with tab_dash:
    if report.indicadores["metricas"]:
        st.subheader("Indicadores Numéricos")
        st.caption("Colunas com papel `percentual`, `preco` ou `metrica` exibem apenas Média/Mediana (nunca Soma).")
        st.dataframe(
            pd.DataFrame(report.indicadores["metricas"]),
            use_container_width=True,
            hide_index=True,
        )

    time_series = report.indicadores["serie_temporal"]
    if time_series:
        st.subheader(f"Evolução Temporal — {time_series['operacao']} de {time_series['metrica']}")
        ts_df = pd.DataFrame(time_series["periodos"]).set_index("periodo")
        chart_cols = ["valor"] + (
            ["valor_comparativo"] if "valor_comparativo" in ts_df.columns else []
        )
        st.line_chart(ts_df[chart_cols])
        change = time_series["variacao_ultimo_periodo_percentual"]
        if change is not None:
            st.caption(f"Variação do último período frente ao anterior: {change:+.1f}%.")
        if time_series.get("periodos_agregados_excluidos"):
            excl = ", ".join(
                f"{x['periodo']} ({format_number(x['valor'])})"
                for x in time_series["periodos_agregados_excluidos"]
            )
            st.caption(f"Acumulados excluídos da curva de evolução: {excl}.")

    if report.indicadores["por_categoria"]:
        st.subheader("Rankings por Dimensão")
        for ranking in report.indicadores["por_categoria"]:
            col_left, col_right = st.columns([1, 1])
            top_df = pd.DataFrame(ranking["principais"])
            with col_left:
                st.markdown(
                    f"**{ranking['coluna']}** ({ranking['operacao']} de `{ranking['metrica']}`)"
                )
                st.dataframe(top_df, use_container_width=True, hide_index=True)
            with col_right:
                if not top_df.empty:
                    st.bar_chart(top_df.set_index("categoria")["valor"])

with tab_anom:
    st.caption(
        "Esta seção concentra irregularidades estruturais da planilha (nulos, duplicatas, "
        "erros de fórmula, conversões e outliers) apenas para diagnóstico aqui no Dashboard — "
        "elas não poluem o Relatório Executivo."
    )
    if diagnostics.warnings or report.avisos_qualidade:
        for warn in dict.fromkeys(diagnostics.warnings + report.avisos_qualidade):
            st.warning(warn)

    if report.anomalias:
        for anomaly in report.anomalias:
            label = f"{SEVERITY_LABEL[anomaly['gravidade']]} · {anomaly['descricao']}"
            affected = report.registros_afetados(anomaly)
            if affected is None:
                st.markdown(label)
                continue
            with st.expander(label):
                if anomaly["tipo"] == "outlier_iqr":
                    st.caption(
                        f"Intervalo esperado (IQR): {format_number(anomaly['limite_inferior'])} "
                        f"a {format_number(anomaly['limite_superior'])}."
                    )
                st.dataframe(
                    prepare_dataframe_for_display(affected.head(MAX_ROWS_SHOWN)),
                    use_container_width=True,
                    hide_index=True,
                )
    else:
        st.success("Nenhuma irregularidade estrutural ou outlier detectado.")

with tab_data:
    st.subheader("Cópia limpa utilizada nos cálculos")
    st.dataframe(
        prepare_dataframe_for_display(report.dataframe.head(100)),
        use_container_width=True,
        hide_index=True,
    )
    with st.expander("JSON limpo enviado ao Relatório Executivo"):
        st.json(report.to_report_dict(), expanded=False)

# ---------------------------------------------------------------------------
# Etapa 5 — Relatório Executivo Visual (Descobertas Unificadas + Gráficos)
# ---------------------------------------------------------------------------
st.divider()
st.header("5. Relatório Executivo Visual (PDF)")
st.caption(
    "Gera um relatório executivo unificado com as principais descobertas no topo "
    "(com auditoria numérica contra os indicadores calculados) seguidas pelos gráficos."
)

exec_cache_key = f"v2_exec:{triage_sig}:{hash(report.to_report_json(indent=None))}"

rep_b1, rep_b2 = st.columns([2, 1])
with rep_b1:
    run_exec_report = st.button(
        "Gerar Relatório Executivo",
        type="primary",
        disabled=not bool(api_key_input) or exec_cache_key in st.session_state,
    )
with rep_b2:
    if exec_cache_key in st.session_state and st.button("Regerar Relatório"):
        del st.session_state[exec_cache_key]
        run_exec_report = True

if run_exec_report:
    with st.spinner("Gerando descobertas executivas e auditando números..."):
        try:
            report_usage = {}
            audited = generate_executive_report(
                report,
                model=report_model_input,
                api_key=api_key_input,
                usage_sink=report_usage,
            )
            if report_usage:
                st.session_state.setdefault("api_usage_log", {})[
                    f"Relatório ({triage_sig[:6]})"
                ] = report_usage
            st.session_state[exec_cache_key] = audited
            st.rerun()
        except ExecutiveReportError as error:
            st.error(str(error))

if exec_cache_key in st.session_state:
    audited = st.session_state[exec_cache_key]
    if audited.auditoria_aprovada:
        st.success(
            "Auditoria numérica aprovada: os valores citados conferem com os indicadores calculados."
        )
    else:
        details = audited.problemas_auditoria or [
            f"valores não encontrados: {', '.join(str(n) for n in audited.numeros_nao_encontrados)}"
        ]
        st.warning("Auditoria numérica: " + " | ".join(details))

    md_text = format_executive_report_markdown(audited)
    st.markdown(md_text)

    pdf_bytes = generate_executive_report_pdf(audited, report=report)
    st.download_button(
        label="Baixar Relatório Executivo (.pdf)",
        data=pdf_bytes,
        file_name="relatorio_executivo_v2.pdf",
        mime="application/pdf",
    )