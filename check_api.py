"""Valida a chave da OpenAI e estima o custo operacional (store=False)."""
from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

INPUT_PRICE_PER_M = 0.75
OUTPUT_PRICE_PER_M = 4.50


def main() -> int:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-5.4-mini").strip()

    if not api_key or api_key == "cole_sua_chave_localmente":
        print("ERRO: defina OPENAI_API_KEY no arquivo .env antes de executar.")
        return 1

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model=model,
        input="Responda apenas com a palavra: OK",
        store=False,
    )
    usage = getattr(response, "usage", None)
    in_tokens = getattr(usage, "input_tokens", 0) or 0
    out_tokens = getattr(usage, "output_tokens", 0) or 0
    cost = (in_tokens / 1_000_000) * INPUT_PRICE_PER_M + (
        out_tokens / 1_000_000
    ) * OUTPUT_PRICE_PER_M

    print(f"Conexão validada com sucesso! Modelo: {model}")
    print(f"Resposta: {getattr(response, 'output_text', '').strip()}")
    print(f"Tokens usados: {in_tokens} entrada / {out_tokens} saída (~US$ {cost:.6f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
