"""Optional baseline: ask Claude to extract the same fields from the same text.

Not used by the API or the tests. It needs the ``llm`` extra and Anthropic
credentials (``ant auth login`` or ANTHROPIC_API_KEY). Cost is computed from the
token usage the API reports, using the prices in PRICES_PER_MTOK.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from pydantic import BaseModel, Field

from doculens.schema import InvoiceFields

DEFAULT_MODEL = "claude-opus-5-5"

# USD per million tokens (input, output), first party API list prices, December 2026.
PRICES_PER_MTOK = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

SYSTEM = (
    "You extract fields from the text of Mexican CFDI invoices. The text may come from OCR and contain "
    "character errors. Return only values that appear in the text, corrected for obvious OCR confusions "
    "(O and 0, I and 1, S and 5). rfc_emisor is the issuer (emisor, proveedor), rfc_receptor the customer "
    "(receptor, cliente). uuid is the folio fiscal. fecha is the issue date (emision or expedicion, not the "
    "certification or timbrado date) as YYYY-MM-DD. Amounts use a dot as decimal separator and no thousands "
    "separator. Use null for anything you cannot find."
)


class LlmConcepto(BaseModel):
    descripcion: str
    cantidad: str | None = None
    valor_unitario: str | None = None
    importe: str | None = None


class LlmInvoice(BaseModel):
    rfc_emisor: str | None = None
    rfc_receptor: str | None = None
    uuid: str | None = None
    fecha: str | None = Field(default=None, description="YYYY-MM-DD")
    subtotal: str | None = None
    iva: str | None = None
    total: str | None = None
    conceptos: list[LlmConcepto] = Field(default_factory=list)


@dataclass
class LlmResult:
    fields: InvoiceFields | None
    latency_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    stop_reason: str | None
    served_by: str | None


def extract_with_claude(text: str, model: str = DEFAULT_MODEL, effort: str = "low", client=None) -> LlmResult:
    if client is None:
        import anthropic

        client = anthropic.Anthropic()
    t0 = time.perf_counter()
    response = client.beta.messages.parse(
        model=model,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": f"<invoice_text>\n{text}\n</invoice_text>"}],
        output_format=LlmInvoice,
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    latency = time.perf_counter() - t0
    usage = response.usage
    price_in, price_out = PRICES_PER_MTOK.get(response.model, PRICES_PER_MTOK.get(model, (0.0, 0.0)))
    cost = usage.input_tokens * price_in / 1e6 + usage.output_tokens * price_out / 1e6
    fields = None
    if response.stop_reason != "refusal" and response.parsed_output is not None:
        fields = InvoiceFields.model_validate(response.parsed_output.model_dump())
    return LlmResult(fields, latency, usage.input_tokens, usage.output_tokens, cost, response.stop_reason,
                     response.model)
