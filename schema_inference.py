"""Inferência semântica de esquema e ordenação temporal categórica via OpenAI + Pydantic.

Princípios do spreadsheet-intelligence2:
- Opera sobre a tabela já triada e nomeada pelo usuário na Etapa 1 (1 única chamada API).
- Amostra inteligente prioriza valores decisivos (milhar+decimal, dias > 12, variantes de
  pontuação) antes de completar com exemplos aleatórios e outliers estruturais.
- A IA é proibida de "chutar" formatos ambíguos: se não houver prova inequívoca na
  amostra, deve retornar `confianca='incerta'` e `formato='neutro'`.
- Zero regex de idioma ou domínio para ordenar períodos: `ordem_periodos` é armazenada
  por coluna (`ColumnSchema.ordem_periodos`), detectando rótulos omitidos ou duplicados.
- O Python valida matematicamente 100% das linhas, detecta formatos mistos na mesma
  coluna (BR + US ou DMY + MDY), nunca sobrescreve divergências silenciosamente e
  expõe o gatekeeper `pronto_para_calculo`.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
from collections import Counter
from datetime import date, datetime
from typing import Any, Literal

import pandas as pd
from dotenv import load_dotenv
from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError
from pydantic import BaseModel, Field, ValidationError

from data_processor import FORMULA_ERROR_PATTERN

load_dotenv()

MAX_CATEGORICAL_PERIOD_LABELS = 60

MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    # (input, cached_input, output) em US$ por 1M tokens
    "gpt-5.4-nano": (0.20, 0.020, 1.25),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5.4": (2.50, 0.250, 15.00),
}


def extract_response_usage(response: Any, model: str) -> dict[str, Any]:
    """Extrai contagem exata de tokens (entrada, cache, saída) e estima o custo em US$."""
    usage = getattr(response, "usage", None)
    raw_in = getattr(usage, "input_tokens", 0)
    raw_out = getattr(usage, "output_tokens", 0)
    in_tokens = int(raw_in) if isinstance(raw_in, (int, float)) else 0
    out_tokens = int(raw_out) if isinstance(raw_out, (int, float)) else 0

    in_details = getattr(usage, "input_tokens_details", None)
    raw_cached = getattr(in_details, "cached_tokens", 0)
    cached_tokens = int(raw_cached) if isinstance(raw_cached, (int, float)) else 0

    out_details = getattr(usage, "output_tokens_details", None)
    raw_reasoning = getattr(out_details, "reasoning_tokens", 0)
    reasoning_tokens = int(raw_reasoning) if isinstance(raw_reasoning, (int, float)) else 0

    in_price, cache_price, out_price = MODEL_PRICING_PER_1M.get(
        model.strip(), MODEL_PRICING_PER_1M["gpt-5.4-mini"]
    )
    uncached_in = max(0, in_tokens - cached_tokens)
    cost_usd = (
        uncached_in * in_price
        + cached_tokens * cache_price
        + out_tokens * out_price
    ) / 1_000_000

    return {
        "modelo": model.strip(),
        "input_tokens": in_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": out_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cost_usd": cost_usd,
    }

ColumnType = Literal[
    "numerico",
    "data",
    "categorico",
    "identificador",
    "texto",
    "booleano",
    "vazio",
]
ColumnRole = Literal[
    "valor",
    "preco",
    "quantidade",
    "percentual",
    "metrica",
    "periodo",
]
NumberFormat = Literal["BR", "US", "neutro"]
DateFormat = Literal["DMY", "MDY", "ISO", "neutro"]
ConfidenceLevel = Literal["alta", "media", "baixa", "incerta"]
HighCardinalitySortMode = Literal["natural", "aparicao"]


class SchemaInferenceError(Exception):
    """Erro ao inferir ou validar o esquema da planilha."""


class PeriodOrderItem(BaseModel):
    rotulo: str = Field(description="Texto exato do rótulo de período encontrado na coluna.")
    ordem: int = Field(description="Posição cronológica 1-based (1 = período mais antigo).")
    eh_agregado: bool = Field(
        default=False,
        description=(
            "True se o rótulo representar um acumulado/totalizador (ex.: 'YTD', 'Ano 2026', "
            "'Total Geral') que não deve ser plotado como um período individual na evolução."
        ),
    )


class ColumnSchema(BaseModel):
    coluna: str = Field(description="Nome exato da coluna na tabela triada.")
    tipo: ColumnType = Field(
        description=(
            "Tipo semântico: 'numerico' (métricas calculáveis), 'data' (datas de calendário), "
            "'categorico' (dimensões de agrupamento ou períodos textuais), 'identificador' "
            "(IDs, CPFs, CEPs, códigos de pedido/documento que NUNCA são somados), "
            "'texto' (descrições livres), 'booleano' ou 'vazio'."
        )
    )
    papel: ColumnRole | None = Field(
        default=None,
        description=(
            "Papel de negócio: quando tipo='numerico', use 'valor' ou 'quantidade' (somáveis), "
            "ou 'preco', 'percentual', 'metrica' (apenas média/mediana, NUNCA somam). "
            "Quando tipo='categorico', use 'periodo' se representar eixo temporal (ex.: Safra-Mês, Trimestre). "
            "Caso contrário, null."
        ),
    )
    formato_numero: NumberFormat = Field(
        default="neutro",
        description=(
            "'BR' APENAS se houver evidência clara na amostra (ex.: 1.250,50 ou vírgula decimal 50,25); "
            "'US' APENAS se houver evidência clara (ex.: 1,250.50 ou ponto decimal 50.25); "
            "'neutro' para números puros sem pontuação, colunas não numéricas ou casos ambíguos (ex.: 1,250)."
        ),
    )
    formato_data: DateFormat = Field(
        default="neutro",
        description=(
            "'DMY' APENAS se houver evidência inequívoca na amostra (dia > 12 no 1º bloco, ex.: 25/03/2026); "
            "'MDY' APENAS se houver evidência inequívoca (dia > 12 no 2º bloco, ex.: 03/25/2026); "
            "'ISO' para ano-mês-dia (2026-03-25); "
            "'neutro' se todas as datas da amostra tiverem ambos os blocos <= 12 ou para não-datas."
        ),
    )
    confianca: ConfidenceLevel = Field(
        description="Nível de certeza: 'alta', 'media', 'baixa' ou 'incerta'."
    )
    justificativa: str = Field(
        default="",
        description="Preencha (1 frase curta) APENAS se confianca != 'alta'; caso contrário retorne ''.",
    )
    ordem_periodos: list[PeriodOrderItem] = Field(
        default_factory=list,
        description=(
            "Preencha quando tipo='categorico' e papel='periodo' e `valores_unicos_ordenacao` "
            "estiver presente: inclua TODOS os rótulos únicos exatos ordenados cronologicamente "
            "(ordem=1, 2, ...) e marque `eh_agregado=True` para acumulados/totais (YTD, Ano, Total). "
            "Para as demais colunas, retorne lista vazia []."
        ),
    )
    zero_e_ausente: bool = Field(
        default=False,
        description=(
            "Apenas para tipo='numerico': True SOMENTE se a semântica da coluna indicar que o zero "
            "exato significa 'dado não lançado/não aplicável' (e não um zero real). "
            "Quantidades, vendas e saldos que podem ser zero de verdade são False. Na dúvida, False."
        ),
    )
    ordenacao_alta_cardinalidade: HighCardinalitySortMode = Field(
        default="natural",
        description="Regra de ordenação caso tipo='categorico' + papel='periodo' ultrapasse 60 rótulos.",
    )


class SheetSchema(BaseModel):
    metrica_principal: str | None = Field(
        default=None,
        description="Nome da coluna numérica principal para KPIs e gráficos, ou null.",
    )
    coluna_data_principal: str | None = Field(
        default=None,
        description="Nome da coluna temporal principal (tipo='data' ou tipo='categorico' com papel='periodo'), ou null.",
    )
    colunas: list[ColumnSchema]


class SchemaValidationResult(BaseModel):
    schema_validado: SheetSchema
    alertas_validacao: list[str]
    colunas_incertas: list[str]
    avisos_unidades_mistas: list[str]
    ordens_candidatas: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @property
    def pronto_para_calculo(self) -> bool:
        """Gatekeeper: True somente quando nenhuma coluna ativa de cálculo/tempo está ambígua."""
        ok, _ = check_schema_ready_for_analysis(self.schema_validado)
        return ok


SYSTEM_PROMPT = """Você é um especialista em modelagem de dados corporativos e BI.
Receba a amostra de uma tabela (já com cabeçalhos e nomes definidos pelo usuário) e retorne seu esquema semântico.

Regras estritas:
1. Classifique cada coluna pelo seu significado real de negócio (mesmo com siglas como VL_LIQ, QTD_EMB, NR_DOC, DT_EMISS, CEP, IBGE):
   - Códigos, matrículas, CEPs, NFs, IDs e números de documento são `identificador` (NUNCA `numerico`).
   - Preços unitários e tarifas têm `papel='preco'` (não devem ser somados como total).
   - Receitas, custos, saldos, faturamento e descontos têm `papel='valor'`.
   - Quantidades físicas, volumes e estoque têm `papel='quantidade'`.
   - Taxas, margens e proporções têm `papel='percentual'`.
   - Colunas numéricas que contêm textos ocasionais como 'Grátis' ou 'A combinar' ainda são `tipo='numerico'`.
2. Proibição de chutes em formatos ambíguos:
   - NUNCA adivinhe BR vs. US ou DMY vs. MDY quando a amostra não trouxer prova inequívoca.
   - Para datas com barra/traço, só escolha 'DMY' se houver algum valor com 1º bloco > 12 (ex.: 25/03/2026) ou 'MDY' se houver 2º bloco > 12 (ex.: 03/25/2026). Se todos os exemplos tiverem dia e mês <= 12 (ex.: 04/05/2026), retorne `formato_data='neutro'` e `confianca='incerta'`.
   - Para números, só escolha 'BR' ou 'US' quando houver combinação clara de milhar + decimal (ex.: 1.250,50 vs 1,250.50) ou decimal inequívoco. Se os exemplos forem apenas como '1,250' ou '1.250' (3 dígitos após um único separador), retorne `formato_numero='neutro'` e `confianca='incerta'`. Para inteiros/decimais puros sem pontuação ambígua, use `formato_numero='neutro'`.
   - Para colunas que não sejam 'numerico', 'data' ou 'categorico'+'periodo', mantenha `formato_numero='neutro'` e `formato_data='neutro'`.
3. Eixo temporal e ordenação semântica:
   - Datas reais de calendário são `tipo='data'`.
   - Períodos textuais ou fiscais (ex.: '25/26-01-MARÇO', 'Q1/26', 'Jan/26', '2025') são `tipo='categorico'` com `papel='periodo'`.
   - A ORDEM DE APARIÇÃO DAS LINHAS NÃO É PROVA CRONOLÓGICA. Se os rótulos trouxerem numeração de sequência explícita (ou a coluna indicar ordenação/sequência), essa numeração prevalece sobre a ordem dos nomes de mês e sobre a ordem de aparição. Se houver dois critérios plausíveis, escolha o apoiado pela numeração e deixe `confianca='media'`.
   - Para TODA coluna `categorico` + `periodo` que possuir `valores_unicos_ordenacao`, preencha `ordem_periodos` dentro da própria coluna com TODOS os rótulos exatos em ordem cronológica (1..N) e marque `eh_agregado=True` em totalizadores/acumulados ('YTD', 'Ano', 'Total')."""


# ---------------------------------------------------------------------------
# Regexes de validação matemática e amostragem inteligente
# ---------------------------------------------------------------------------
_SLASH_DATE_RE = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})(?:\s+.*)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}(?:\s+.*)?$")
_BR_THOUSANDS_RE = re.compile(
    r"^[+-]?(?:R\$\s*)?\d{1,3}(?:\.\d{3})+(?:,\d+)?%?$", re.IGNORECASE
)
_US_THOUSANDS_DEC_RE = re.compile(
    r"^[+-]?(?:\$\s*)?\d{1,3}(?:,\d{3})+\.\d+%?$", re.IGNORECASE
)
_US_MULTI_THOUSANDS_RE = re.compile(
    r"^[+-]?(?:\$\s*)?\d{1,3}(?:,\d{3}){2,}%?$", re.IGNORECASE
)
_COMMA_DEC_RE = re.compile(
    r"^[+-]?(?:R\$\s*)?\d+,(?:\d{1,2}|\d{4,})%?$", re.IGNORECASE
)
_DOT_DEC_RE = re.compile(
    r"^[+-]?(?:\$\s*)?\d+\.(?:\d{1,2}|\d{4,})%?$", re.IGNORECASE
)
_AMBIGUOUS_SEP_RE = re.compile(
    r"^[+-]?(?:R\$\s*|\$\s*)?\d{1,3}[.,]\d{3}%?$", re.IGNORECASE
)
_PURE_NUMBER_RE = re.compile(r"^[+-]?\d+$")
_MIXED_UNIT_RE = re.compile(r"^[+-]?\d+(?:[.,]\d+)?\s*([a-zA-ZÀ-ÿ]+)$")


def _serialize_cell_preview(value: Any, max_len: int = 60) -> Any:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, (int, float, bool)):
        return value
    text = str(value).strip()
    return text[:max_len] + "…" if len(text) > max_len else text


def _shape_signature(value: Any) -> str:
    """Assinatura estrutural que diferencia padrões numéricos e de data na amostragem."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "num"
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return "date"
    text = str(value).strip()
    if FORMULA_ERROR_PATTERN.fullmatch(text):
        return "formula_error"
    if _ISO_DATE_RE.match(text):
        return "date_iso"
    m_date = _SLASH_DATE_RE.match(text)
    if m_date:
        p1, p2 = int(m_date.group(1)), int(m_date.group(2))
        if p1 > 12:
            return "date_dmy_proven"
        if p2 > 12:
            return "date_mdy_proven"
        return "date_ambiguous"
    if _BR_THOUSANDS_RE.fullmatch(text) or _COMMA_DEC_RE.fullmatch(text):
        return "num_br"
    if (
        _US_THOUSANDS_DEC_RE.fullmatch(text)
        or _US_MULTI_THOUSANDS_RE.fullmatch(text)
        or _DOT_DEC_RE.fullmatch(text)
    ):
        return "num_us"
    if _AMBIGUOUS_SEP_RE.fullmatch(text):
        return "num_ambiguous_sep"
    if _PURE_NUMBER_RE.fullmatch(text):
        return "num_pure"
    return "text"


def _select_informative_examples(non_null: list[Any], rng: random.Random, limit: int = 5) -> list[Any]:
    """Prioriza exemplos decisivos (provas de formato e variantes) antes de completar aleatoriamente."""
    if len(non_null) <= limit:
        return [_serialize_cell_preview(v) for v in non_null]

    priority_sigs = (
        "date_dmy_proven",
        "date_mdy_proven",
        "date_iso",
        "num_br",
        "num_us",
        "num_ambiguous_sep",
    )
    chosen_indices: list[int] = []
    seen_values: set[str] = set()

    # 1. Garante ao menos 1 representante de cada assinatura decisiva presente na coluna
    for target_sig in priority_sigs:
        for idx, val in enumerate(non_null):
            if idx in chosen_indices:
                continue
            if _shape_signature(val) == target_sig:
                key = str(val).strip()
                if key not in seen_values:
                    seen_values.add(key)
                    chosen_indices.append(idx)
                    break
        if len(chosen_indices) >= limit:
            break

    # 2. Completa com amostra aleatória dos demais registros
    remaining_indices = [i for i in range(len(non_null)) if i not in chosen_indices]
    if remaining_indices and len(chosen_indices) < limit:
        extra = rng.sample(remaining_indices, min(limit - len(chosen_indices), len(remaining_indices)))
        chosen_indices.extend(extra)

    return [_serialize_cell_preview(non_null[i]) for i in chosen_indices[:limit]]


def build_schema_sample(
    table: pd.DataFrame,
    seed: int = 42,
) -> dict[str, Any]:
    """Extrai amostra mínima e informativa da tabela triada pelo usuário para envio à OpenAI."""
    rng = random.Random(seed)
    columns_sample = []

    for position in range(table.shape[1]):
        col_name = str(table.columns[position])
        series = table.iloc[:, position]
        non_null = [
            v
            for v in series.tolist()
            if v is not None
            and not (isinstance(v, float) and math.isnan(v))
            and str(v).strip() != ""
        ]
        total = len(series)
        null_pct = round((total - len(non_null)) / total * 100, 1) if total else 100.0
        unique_strings = list(dict.fromkeys(str(v).strip() for v in non_null))
        distinct = len(unique_strings)

        examples = _select_informative_examples(non_null, rng=rng, limit=5)

        outliers: list[Any] = []
        if non_null:
            signatures = [_shape_signature(v) for v in non_null]
            majority_sig, _ = Counter(signatures).most_common(1)[0]
            seen_outliers: set[str] = set()
            for val, sig in zip(non_null, signatures):
                if sig != majority_sig:
                    preview = _serialize_cell_preview(val)
                    key = str(preview)
                    if key not in seen_outliers:
                        seen_outliers.add(key)
                        outliers.append(preview)
                    if len(outliers) >= 3:
                        break

        col_entry: dict[str, Any] = {
            "coluna": col_name,
            "percentual_nulos": null_pct,
            "distintos": distinct,
            "exemplos_aleatorios": examples,
        }
        if outliers:
            col_entry["exemplos_fora_do_padrao"] = outliers

        has_alpha = any(any(ch.isalpha() for ch in s) for s in unique_strings)
        is_small_pure_int = distinct <= 12 and all(s.isdigit() for s in unique_strings)
        if 1 <= distinct <= MAX_CATEGORICAL_PERIOD_LABELS and (has_alpha or is_small_pure_int):
            col_entry["valores_unicos_ordenacao"] = unique_strings

        columns_sample.append(col_entry)

    return {
        "total_registros": len(table),
        "total_colunas": table.shape[1],
        "colunas": columns_sample,
    }


def _call_openai_schema(
    sample_payload: dict[str, Any],
    client: Any,
    model: str,
    usage_sink: dict[str, Any] | None = None,
) -> SheetSchema:
    user_prompt = (
        "Analise a amostra desta tabela e retorne o esquema semântico completo:\n"
        + json.dumps(sample_payload, ensure_ascii=False, separators=(",", ":"))
    )
    try:
        response = client.responses.parse(
            model=model,
            instructions=SYSTEM_PROMPT,
            input=user_prompt,
            text_format=SheetSchema,
            reasoning={"effort": "none"},
            max_output_tokens=4096,
            prompt_cache_key="si2_schema_v1",
            store=False,
        )
    except AuthenticationError as exc:
        raise SchemaInferenceError(
            "Chave da API OpenAI inválida ou expirada. Verifique OPENAI_API_KEY no .env."
        ) from exc
    except RateLimitError as exc:
        raise SchemaInferenceError(
            "Limite de requisições ou créditos da OpenAI atingido. Verifique seu saldo em Billing."
        ) from exc
    except APIConnectionError as exc:
        raise SchemaInferenceError(
            "Não foi possível conectar à API da OpenAI. Verifique sua conexão com a internet."
        ) from exc
    except APIError as exc:
        raise SchemaInferenceError(f"Erro na API da OpenAI: {exc}") from exc
    except ValidationError as exc:
        raise SchemaInferenceError(
            "A resposta do modelo veio incompleta ou inválida ao montar o esquema. Tente novamente."
        ) from exc

    if usage_sink is not None:
        usage_sink.update(extract_response_usage(response, model))

    parsed = getattr(response, "output_parsed", None)
    if parsed is None:
        raise SchemaInferenceError(
            "A IA não retornou um esquema estruturado válido (possível recusa ou resposta incompleta)."
        )
    return parsed


def infer_sheet_schema(
    table: pd.DataFrame,
    client: Any | None = None,
    model: str | None = None,
    api_key: str | None = None,
    usage_sink: dict[str, Any] | None = None,
) -> tuple[SheetSchema, dict[str, Any]]:
    """Executa a inferência semântica em 1 única chamada sobre a tabela triada."""
    resolved_model = (
        model
        or os.getenv("OPENAI_SCHEMA_MODEL")
        or os.getenv("OPENAI_MODEL", "gpt-5.4-nano")
    ).strip()
    if client is None:
        resolved_key = (api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not resolved_key or resolved_key == "cole_sua_chave_localmente":
            raise SchemaInferenceError(
                "OPENAI_API_KEY não configurada. Adicione sua chave no .env ou na barra lateral."
            )
        client = OpenAI(api_key=resolved_key)

    sample = build_schema_sample(table)
    schema = _call_openai_schema(
        sample, client=client, model=resolved_model, usage_sink=usage_sink
    )

    actual_cols = [str(c) for c in table.columns]
    inferred_by_name = {c.coluna: c for c in schema.colunas}

    aligned_columns: list[ColumnSchema] = []
    for idx, col_name in enumerate(actual_cols):
        if col_name in inferred_by_name:
            item = inferred_by_name[col_name]
            if not item.justificativa:
                item = item.model_copy(update={"justificativa": "Classificado pela IA."})
            aligned_columns.append(item)
        elif idx < len(schema.colunas):
            aligned_columns.append(
                schema.colunas[idx].model_copy(update={"coluna": col_name})
            )
        else:
            aligned_columns.append(
                ColumnSchema(
                    coluna=col_name,
                    tipo="texto",
                    confianca="incerta",
                    justificativa="Coluna não retornada pela IA; revise manualmente.",
                )
            )
    schema.colunas = aligned_columns
    return schema, sample


# ---------------------------------------------------------------------------
# Validação Matemática & Gatekeeper (Python prova 100% dos registros)
# ---------------------------------------------------------------------------
def inspect_date_series_evidence(series: pd.Series) -> dict[str, bool]:
    """Analisa evidência objetiva de formato de data em 100% das linhas."""
    has_slash_dates = False
    has_iso_dates = False
    has_first_gt_12 = False
    has_second_gt_12 = False

    for val in series.dropna():
        if isinstance(val, str):
            text = val.strip()
            if not text:
                continue
            if _ISO_DATE_RE.match(text):
                has_iso_dates = True
                continue
            m = _SLASH_DATE_RE.match(text)
            if m:
                has_slash_dates = True
                p1, p2 = int(m.group(1)), int(m.group(2))
                if p1 > 12:
                    has_first_gt_12 = True
                if p2 > 12:
                    has_second_gt_12 = True

    return {
        "has_slash_dates": has_slash_dates,
        "has_iso_dates": has_iso_dates,
        "has_first_gt_12": has_first_gt_12,
        "has_second_gt_12": has_second_gt_12,
    }


def inspect_numeric_series_evidence(series: pd.Series) -> dict[str, bool]:
    """Analisa evidência objetiva de localidade numérica BR vs. US em 100% das linhas."""
    texts = [v.strip() for v in series.dropna() if isinstance(v, str) and v.strip()]
    has_br = any(
        _BR_THOUSANDS_RE.fullmatch(t) or _COMMA_DEC_RE.fullmatch(t) for t in texts
    )
    has_us = any(
        _US_THOUSANDS_DEC_RE.fullmatch(t)
        or _US_MULTI_THOUSANDS_RE.fullmatch(t)
        or _DOT_DEC_RE.fullmatch(t)
        for t in texts
    )
    has_ambiguous_sep = any(_AMBIGUOUS_SEP_RE.fullmatch(t) for t in texts)
    return {
        "has_br": has_br,
        "has_us": has_us,
        "has_ambiguous_sep": has_ambiguous_sep,
    }


def _validate_date_column(series: pd.Series, col_schema: ColumnSchema) -> str | None:
    """Valida datas sem autocorreção silenciosa de divergências."""
    ev = inspect_date_series_evidence(series)

    # 1. Formato misto DMY + MDY na mesma coluna
    if ev["has_first_gt_12"] and ev["has_second_gt_12"]:
        col_schema.confianca = "incerta"
        return (
            f"Coluna '{col_schema.coluna}': formato de data misto detectado na mesma coluna "
            "(coexistem datas com dia > 12 no 1º e no 2º campo). Confirme como tratar."
        )

    if not ev["has_slash_dates"]:
        if ev["has_iso_dates"] and col_schema.formato_data == "neutro":
            col_schema.formato_data = "ISO"
        return None

    # 2. Divergência entre o que a IA disse e a prova matemática -> nunca sobrescrever silenciosamente
    if ev["has_first_gt_12"] and not ev["has_second_gt_12"]:
        if col_schema.formato_data in ("MDY", "ISO"):
            col_schema.confianca = "incerta"
            return (
                f"Coluna '{col_schema.coluna}': a IA sugeriu {col_schema.formato_data}, mas os dados "
                "contêm valores > 12 no 1º campo (padrão DMY). Confirme o formato antes de calcular."
            )
        if col_schema.formato_data == "neutro":
            col_schema.formato_data = "DMY"
            if col_schema.confianca == "incerta":
                col_schema.confianca = "alta"
        return None

    if ev["has_second_gt_12"] and not ev["has_first_gt_12"]:
        if col_schema.formato_data in ("DMY", "ISO"):
            col_schema.confianca = "incerta"
            return (
                f"Coluna '{col_schema.coluna}': a IA sugeriu {col_schema.formato_data}, mas os dados "
                "contêm valores > 12 no 2º campo (padrão MDY). Confirme o formato antes de calcular."
            )
        if col_schema.formato_data == "neutro":
            col_schema.formato_data = "MDY"
            if col_schema.confianca == "incerta":
                col_schema.confianca = "alta"
        return None

    # 3. Todas as datas têm dia e mês <= 12 -> ambiguidade real, exige confirmação humana
    col_schema.confianca = "incerta"
    return (
        f"Coluna '{col_schema.coluna}': todas as datas possuem dia e mês ≤ 12. "
        "Escolha explicitamente DMY (dia/mês) ou MDY (mês/dia) antes de calcular."
    )


def _validate_numeric_column(series: pd.Series, col_schema: ColumnSchema) -> str | None:
    """Valida localidade numérica sem autocorreção silenciosa de divergências."""
    ev = inspect_numeric_series_evidence(series)

    # 1. Formato misto BR + US na mesma coluna
    if ev["has_br"] and ev["has_us"]:
        col_schema.confianca = "incerta"
        return (
            f"Coluna '{col_schema.coluna}': formato numérico misto detectado na mesma coluna "
            "(valores em padrão BR e US coexistem). Confirme qual padrão aplicar."
        )

    # 2. Prova inequívoca de BR
    if ev["has_br"]:
        if col_schema.formato_numero == "US":
            col_schema.confianca = "incerta"
            return (
                f"Coluna '{col_schema.coluna}': a IA sugeriu formato US, mas os valores "
                "seguem o padrão brasileiro (vírgula decimal). Confirme antes de calcular."
            )
        if col_schema.formato_numero == "neutro":
            col_schema.formato_numero = "BR"
            if col_schema.confianca == "incerta":
                col_schema.confianca = "alta"
        return None

    # 3. Prova inequívoca de US
    if ev["has_us"]:
        if col_schema.formato_numero == "BR":
            col_schema.confianca = "incerta"
            return (
                f"Coluna '{col_schema.coluna}': a IA sugeriu formato BR, mas os valores "
                "seguem o padrão americano (ponto decimal / vírgula milhar). Confirme antes de calcular."
            )
        if col_schema.formato_numero == "neutro":
            col_schema.formato_numero = "US"
            if col_schema.confianca == "incerta":
                col_schema.confianca = "alta"
        return None

    # 4. Separador único ambíguo (ex.: '1,250' ou '1.250' sem decimais) -> não aceita 'neutro'
    if ev["has_ambiguous_sep"]:
        col_schema.confianca = "incerta"
        return (
            f"Coluna '{col_schema.coluna}': valores como '1,250' ou '1.250' sem decimais "
            "explícitos são ambíguos entre milhar e decimal. Escolha BR ou US antes de calcular."
        )

    # 5. Apenas números puros sem pontuação ambígua -> 'neutro' é matematicamente exato
    return None


def _detect_mixed_units(series: pd.Series, column_name: str) -> str | None:
    """Detecta colunas com unidades mistas anexadas aos números (ex.: '500g' e '1.2kg')."""
    units: set[str] = set()
    matched = 0
    non_null = [v.strip() for v in series.dropna() if isinstance(v, str) and v.strip()]
    if len(non_null) < 2:
        return None
    for text in non_null:
        m = _MIXED_UNIT_RE.fullmatch(text)
        if m:
            matched += 1
            units.add(m.group(1).lower())
    if matched >= 2 and len(units) > 1:
        ordered = ", ".join(sorted(units))
        return (
            f"Coluna '{column_name}' contém unidades mistas ({ordered}). "
            "O sistema não converte unidades automaticamente."
        )
    return None


def _sync_categorical_period_order(
    table: pd.DataFrame,
    col_schema: ColumnSchema,
) -> str | None:
    """Valida e reconcilia `ordem_periodos` por coluna, acusando duplicatas ou omissões da IA."""
    series = table[col_schema.coluna]
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]

    unique_labels = list(
        dict.fromkeys(
            str(v).strip()
            for v in series.dropna().tolist()
            if str(v).strip() != ""
        )
    )
    if len(unique_labels) > MAX_CATEGORICAL_PERIOD_LABELS:
        col_schema.ordem_periodos = []
        col_schema.confianca = "incerta"
        return (
            f"Coluna '{col_schema.coluna}' possui {len(unique_labels)} períodos distintos "
            f"(acima do teto de {MAX_CATEGORICAL_PERIOD_LABELS} para ordenação via IA). "
            "Altere o Tipo para 'data' ou escolha a regra de ordenação (Natural/Aparição)."
        )

    seen_in_ai: set[str] = set()
    duplicate_labels: list[str] = []
    existing_order: dict[str, PeriodOrderItem] = {}

    for item in col_schema.ordem_periodos:
        if item.rotulo in seen_in_ai:
            if item.rotulo not in duplicate_labels:
                duplicate_labels.append(item.rotulo)
        else:
            seen_in_ai.add(item.rotulo)
            existing_order[item.rotulo] = item

    reconciled: list[PeriodOrderItem] = []
    unmapped_labels: list[str] = []
    next_rank = max((item.ordem for item in existing_order.values()), default=0) + 1

    for label in unique_labels:
        if label in existing_order:
            reconciled.append(existing_order[label])
        else:
            unmapped_labels.append(label)
            reconciled.append(
                PeriodOrderItem(rotulo=label, ordem=next_rank, eh_agregado=False)
            )
            next_rank += 1

    reconciled.sort(key=lambda item: item.ordem)
    for idx, item in enumerate(reconciled, start=1):
        item.ordem = idx

    col_schema.ordem_periodos = reconciled

    issues: list[str] = []
    if duplicate_labels:
        issues.append(
            f"rótulos duplicados retornados pela IA ({', '.join(duplicate_labels)})"
        )
    if unmapped_labels:
        issues.append(
            f"rótulos não mapeados pela IA ({', '.join(unmapped_labels[:5])})"
        )

    if issues:
        col_schema.confianca = "incerta"
        return (
            f"Coluna '{col_schema.coluna}': "
            + " e ".join(issues)
            + ". Revise a ordem cronológica dos períodos abaixo."
        )
    return None


def _natural_key(text: str) -> list[Any]:
    """Ordenação alfanumérica neutra (números comparados como números). É só UM candidato."""
    parts = re.split(r"(\d+)", str(text))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _first_numeric_metric(table: pd.DataFrame, schema: SheetSchema, exclude: str) -> pd.Series | None:
    names = [schema.metrica_principal] if schema.metrica_principal else []
    names += [c.coluna for c in schema.colunas if c.tipo == "numerico"]
    for name in names:
        if name and name != exclude and name in table.columns:
            nums = pd.to_numeric(table[name], errors="coerce")
            if nums.notna().any():
                return nums
    return None


def _gap_count(order: list[str], has_data: dict[str, bool]) -> int:
    flags = [has_data.get(lbl, False) for lbl in order]
    idx = [i for i, f in enumerate(flags) if f]
    return 0 if len(idx) < 2 else sum(1 for f in flags[idx[0] : idx[-1] + 1] if not f)


def _period_order_candidates(
    table: pd.DataFrame, col_schema: ColumnSchema, schema: SheetSchema
) -> dict[str, Any] | None:
    """Gera ordens candidatas NEUTRAS (IA, alfanumérica, aparição) e mede quantos buracos cada uma
    cria na série da métrica. Não decide nada: devolve evidência para o usuário confirmar."""
    series = table[col_schema.coluna]
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    labels_all = series.astype(str).str.strip()
    appearance = list(dict.fromkeys(l for l in labels_all if l and l.lower() != "nan"))
    active_ai = [
        it.rotulo
        for it in sorted(col_schema.ordem_periodos, key=lambda i: i.ordem)
        if not it.eh_agregado and it.rotulo in set(appearance)
    ]
    if len(active_ai) < 3:
        return None
    nums = _first_numeric_metric(table, schema, col_schema.coluna)
    if nums is None:
        return None
    has_data = {str(k): bool(v) for k, v in (nums.fillna(0) != 0).groupby(labels_all).any().items()}
    cands = {
        "ia": active_ai,
        "alfanumerica": sorted(active_ai, key=_natural_key),
        "aparicao": [l for l in appearance if l in set(active_ai)],
    }
    gaps = {k: _gap_count(v, has_data) for k, v in cands.items()}
    best = min(gaps, key=lambda k: gaps[k])
    return {"candidatas": cands, "buracos": gaps, "melhor": best if gaps[best] < gaps["ia"] else "ia"}


def _zero_block_alerts(table: pd.DataFrame, schema: SheetSchema) -> list[str]:
    """Colunas numéricas com períodos INTEIROS de zeros exatos enquanto têm valores em outros
    períodos: sinal genérico de 'dado não lançado'. Só avisa; quem decide é a IA/usuário."""
    period_cols = [c.coluna for c in schema.colunas if c.tipo == "categorico" and c.papel == "periodo"]
    if schema.coluna_data_principal in period_cols:
        period_cols = [schema.coluna_data_principal]
    if not period_cols or period_cols[0] not in table.columns:
        return []
    labels = table[period_cols[0]]
    if isinstance(labels, pd.DataFrame):
        labels = labels.iloc[:, 0]
    labels = labels.astype(str).str.strip()
    alerts = []
    for c in schema.colunas:
        if c.tipo != "numerico" or c.zero_e_ausente or c.coluna not in table.columns:
            continue
        nums = pd.to_numeric(table[c.coluna], errors="coerce")
        if nums.notna().sum() == 0 or not (nums.fillna(0) != 0).any():
            continue
        per = nums.groupby(labels).agg(lambda s: bool(s.notna().any() and (s.fillna(0) == 0).all()))
        zeros = [str(k) for k, v in per.items() if v]
        if zeros:
            alerts.append(
                f"Coluna '{c.coluna}': {len(zeros)} período(s) com 100% de zeros exatos "
                f"(ex.: {', '.join(zeros[:2])}) enquanto há valores em outros. Se zero aqui significa "
                "'sem dado' e não zero real, marque 'Zero = ausente' na tabela."
            )
    return alerts


def validate_schema_against_data(
    table: pd.DataFrame,
    schema: SheetSchema,
) -> SchemaValidationResult:
    """Valida o esquema inferido contra 100% dos registros reais da tabela."""
    validated = schema.model_copy(deep=True)
    alerts: list[str] = []
    mixed_units: list[str] = []
    order_candidates: dict[str, dict[str, Any]] = {}

    for col_schema in validated.colunas:
        if col_schema.coluna not in table.columns:
            continue
        series = table[col_schema.coluna]
        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0]

        # Normaliza campos de formato para colunas que não participam de cálculos/tempo (UX limpa)
        is_period_cat = col_schema.tipo == "categorico" and col_schema.papel == "periodo"
        if col_schema.tipo != "numerico" and not is_period_cat:
            col_schema.papel = None
        elif col_schema.tipo == "numerico" and col_schema.papel is None:
            col_schema.papel = "metrica"

        if col_schema.tipo != "numerico":
            col_schema.formato_numero = "neutro"
        if col_schema.tipo != "data":
            col_schema.formato_data = "neutro"
        if not is_period_cat:
            col_schema.ordem_periodos = []

        if col_schema.tipo == "data":
            msg = _validate_date_column(series, col_schema)
            if msg:
                alerts.append(msg)
        elif col_schema.tipo == "numerico":
            msg = _validate_numeric_column(series, col_schema)
            if msg:
                alerts.append(msg)
        elif is_period_cat:
            msg = _sync_categorical_period_order(table, col_schema)
            if msg:
                alerts.append(msg)
            cand = _period_order_candidates(table, col_schema, validated)
            if cand:
                order_candidates[col_schema.coluna] = cand
                if cand["melhor"] != "ia":
                    col_schema.confianca = "incerta"
                    alerts.append(
                        f"Coluna '{col_schema.coluna}': a ordem da IA deixa {cand['buracos']['ia']} buraco(s) "
                        f"no meio da série de dados; a ordem '{cand['melhor']}' deixa "
                        f"{cand['buracos'][cand['melhor']]}. Escolha a ordem correta antes de calcular."
                    )

        unit_warning = _detect_mixed_units(series, col_schema.coluna)
        if unit_warning:
            mixed_units.append(unit_warning)

    alerts.extend(_zero_block_alerts(table, validated))
    uncertain = [
        c.coluna
        for c in validated.colunas
        if (c.tipo in ("numerico", "data") or (c.tipo == "categorico" and c.papel == "periodo"))
        and c.confianca in ("baixa", "incerta")
    ]
    return SchemaValidationResult(
        schema_validado=validated,
        alertas_validacao=alerts,
        colunas_incertas=uncertain,
        avisos_unidades_mistas=mixed_units,
        ordens_candidatas=order_candidates,
    )


def check_schema_ready_for_analysis(
    schema: SheetSchema,
    table: pd.DataFrame | None = None,
) -> tuple[bool, list[str]]:
    """Gatekeeper: verifica se todas as colunas de cálculo e tempo estão livres de ambiguidade."""
    blockers: list[str] = []
    for col in schema.colunas:
        is_period_cat = col.tipo == "categorico" and col.papel == "periodo"
        if col.tipo not in ("numerico", "data") and not is_period_cat:
            continue

        if col.confianca in ("baixa", "incerta"):
            blockers.append(
                f"Coluna '{col.coluna}' ainda está marcada como '{col.confianca}'."
            )

        if table is not None and col.coluna in table.columns:
            series = table[col.coluna]
            if isinstance(series, pd.DataFrame):
                series = series.iloc[:, 0]
            if col.tipo == "data" and col.formato_data == "neutro":
                ev = inspect_date_series_evidence(series)
                if ev["has_slash_dates"]:
                    blockers.append(
                        f"Coluna '{col.coluna}': defina Formato Data (DMY ou MDY) em vez de 'neutro'."
                    )
            elif col.tipo == "numerico" and col.formato_numero == "neutro":
                ev = inspect_numeric_series_evidence(series)
                if ev["has_ambiguous_sep"]:
                    blockers.append(
                        f"Coluna '{col.coluna}': defina Formato Número (BR ou US) em vez de 'neutro'."
                    )

    return len(blockers) == 0, blockers
