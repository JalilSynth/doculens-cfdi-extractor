"""Output schema of the extractor."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Concepto(BaseModel):
    descripcion: str
    cantidad: str | None = None
    valor_unitario: str | None = None
    importe: str | None = None


class Validation(BaseModel):
    rfc_emisor_format: bool | None = None
    rfc_emisor_check_digit: bool | None = None
    rfc_receptor_format: bool | None = None
    rfc_receptor_check_digit: bool | None = None
    uuid_format: bool | None = None
    iva_is_16_percent: bool | None = None
    total_equals_subtotal_plus_iva: bool | None = None
    conceptos_sum_equals_subtotal: bool | None = None


class InvoiceFields(BaseModel):
    rfc_emisor: str | None = None
    rfc_receptor: str | None = None
    uuid: str | None = None
    fecha: str | None = Field(default=None, description="Issue date, ISO 8601 (YYYY-MM-DD)")
    subtotal: str | None = None
    iva: str | None = None
    total: str | None = None
    conceptos: list[Concepto] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    fields: InvoiceFields
    validation: Validation
    field_sources: dict[str, str] = Field(default_factory=dict)
    source: str = Field(description="digital, scanned or mixed")
    method: str
    ocr_mean_confidence: float | None = None
    preprocessing: dict = Field(default_factory=dict)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
