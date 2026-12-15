"""Synthetic CFDI 4.0 style invoices rendered as PDF.

Every invoice is fake: company names come from Faker, RFCs are built with a
valid structure and check digit but random letters, and the folio fiscal is
a random UUID4. No real taxpayer data is used.

Five layouts are provided. Layouts A to D are used for training; layout E
uses different wording, a different date format and puts the receptor before
the emisor, and is kept out of training to measure generalization.
"""

from __future__ import annotations

import base64
import json
import random
import string
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from faker import Faker
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from doculens.rfc import check_digit

LAYOUTS = ["A", "B", "C", "D", "E"]
TRAIN_LAYOUTS = ["A", "B", "C", "D"]

DESCRIPTIONS = [
    "Servicio de consultoria en analisis de datos",
    "Licencia anual de software de contabilidad",
    "Mantenimiento preventivo de aire acondicionado",
    "Papel bond tamano carta caja con 10 paquetes",
    "Toner para impresora laser negro",
    "Desarrollo de tablero de indicadores",
    "Renta de oficina mes corriente",
    "Servicio de limpieza de oficinas",
    "Capacitacion en Python para analistas",
    "Disco de estado solido 1 TB",
    "Monitor LED de 27 pulgadas",
    "Teclado inalambrico con mouse",
    "Hospedaje de servidor en la nube",
    "Auditoria de seguridad informatica",
    "Diseno de identidad corporativa",
    "Servicio de mensajeria y paqueteria",
    "Cafe molido de altura bolsa 1 kg",
    "Silla ergonomica de oficina",
    "Cable UTP categoria 6 bobina 305 m",
    "Soporte tecnico mensual",
    "Honorarios por asesoria fiscal",
    "Mantenimiento correctivo de vehiculo utilitario",
    "Garrafon de agua purificada 20 litros",
    "Impresion de folletos a color",
    "Suscripcion a plataforma de analitica",
    "Instalacion de red inalambrica",
    "Refaccion para bomba centrifuga",
    "Servicio de traduccion tecnica",
    "Campana de publicidad digital",
    "Lampara LED de techo 40 W",
    "Escritorio de melamina 1.20 m",
    "Arrendamiento de equipo de computo",
    "Etiquetas termicas rollo de 1000 piezas",
    "Servicio de fumigacion de bodega",
    "Uniformes de trabajo con logotipo",
    "Bateria de respaldo UPS 1500 VA",
]

UNITS = [("E48", "Servicio"), ("H87", "Pieza"), ("KGM", "Kilogramo"), ("MTR", "Metro"), ("ACT", "Actividad")]
REGIMENES = ["601 General de Ley Personas Morales", "612 Personas Fisicas con Actividades Empresariales",
             "626 Regimen Simplificado de Confianza"]
USOS = ["G03 Gastos en general", "G01 Adquisicion de mercancias", "I04 Equipo de computo y accesorios"]
FORMAS = ["03 Transferencia electronica de fondos", "01 Efectivo", "04 Tarjeta de credito", "99 Por definir"]
METODOS = ["PUE Pago en una sola exhibicion", "PPD Pago en parcialidades o diferido"]
MONTH_NAMES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
               "octubre", "noviembre", "diciembre"]

CENT = Decimal("0.01")


@dataclass
class Concepto:
    descripcion: str
    cantidad: Decimal
    valor_unitario: Decimal
    importe: Decimal
    clave: str
    unidad: str


@dataclass
class Invoice:
    doc_id: str
    layout: str
    rfc_emisor: str
    nombre_emisor: str
    rfc_receptor: str
    nombre_receptor: str
    uuid: str
    fecha: datetime
    fecha_timbrado: datetime
    serie_folio: str
    subtotal: Decimal
    iva: Decimal
    total: Decimal
    conceptos: list[Concepto] = field(default_factory=list)
    cp: str = ""
    regimen: str = ""
    uso: str = ""
    forma: str = ""
    metodo: str = ""
    cert_sat: str = ""
    cert_emisor: str = ""

    def labels(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "layout": self.layout,
            "rfc_emisor": self.rfc_emisor,
            "rfc_receptor": self.rfc_receptor,
            "uuid": self.uuid,
            "fecha": self.fecha.date().isoformat(),
            "subtotal": str(self.subtotal),
            "iva": str(self.iva),
            "total": str(self.total),
            "conceptos": [
                {
                    "descripcion": c.descripcion,
                    "cantidad": str(c.cantidad),
                    "valor_unitario": str(c.valor_unitario),
                    "importe": str(c.importe),
                }
                for c in self.conceptos
            ],
        }


def _fake_rfc(rng: random.Random, moral: bool) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    name = "".join(rng.choice(letters) for _ in range(3 if moral else 4))
    start = datetime(1965, 1, 1)
    born = start + timedelta(days=rng.randint(0, 365 * 55))
    homo = "".join(rng.choice(string.ascii_uppercase.replace("O", "") + "123456789") for _ in range(2))
    base = name + born.strftime("%y%m%d") + homo
    return base + check_digit(base)


def _money(x: Decimal) -> str:
    return f"{x:,.2f}"


def make_invoice(rng: random.Random, fake: Faker, doc_id: str, layout: str) -> Invoice:
    receptor_kind = rng.random()
    if receptor_kind < 0.1:
        rfc_receptor, nombre_receptor = "XAXX010101000", "PUBLICO EN GENERAL"
    elif receptor_kind < 0.55:
        rfc_receptor, nombre_receptor = _fake_rfc(rng, moral=False), fake.name().upper()
    else:
        rfc_receptor, nombre_receptor = _fake_rfc(rng, moral=True), fake.company().upper()
    emisor_moral = rng.random() < 0.8
    rfc_emisor = _fake_rfc(rng, moral=emisor_moral)
    nombre_emisor = fake.company().upper() if emisor_moral else fake.name().upper()

    fecha = datetime(2025, 1, 1) + timedelta(seconds=rng.randint(0, 700 * 86400))
    timbrado = fecha + timedelta(days=rng.choice([0, 0, 0, 1, 2]), minutes=rng.randint(1, 600))

    conceptos = []
    for desc in rng.sample(DESCRIPTIONS, rng.randint(1, 5)):
        qty = Decimal(rng.choice([1, 1, 1, 2, 3, 4, 5, 10, 12, 20, 25]))
        unit_price = Decimal(rng.choice([rng.uniform(15, 900), rng.uniform(900, 35000)])).quantize(CENT)
        importe = (qty * unit_price).quantize(CENT, rounding=ROUND_HALF_UP)
        clave = str(rng.randint(10000000, 99999999))
        unidad = rng.choice(UNITS)
        conceptos.append(Concepto(desc, qty, unit_price, importe, clave, f"{unidad[0]} {unidad[1]}"))
    subtotal = sum((c.importe for c in conceptos), Decimal("0.00"))
    iva = (subtotal * Decimal("0.16")).quantize(CENT, rounding=ROUND_HALF_UP)
    total = subtotal + iva

    return Invoice(
        doc_id=doc_id,
        layout=layout,
        rfc_emisor=rfc_emisor,
        nombre_emisor=nombre_emisor,
        rfc_receptor=rfc_receptor,
        nombre_receptor=nombre_receptor,
        uuid=str(uuid.UUID(int=rng.getrandbits(128), version=4)).upper(),
        fecha=fecha,
        fecha_timbrado=timbrado,
        serie_folio=f"{rng.choice(['A', 'F', 'FAC', 'B'])}-{rng.randint(100, 99999)}",
        subtotal=subtotal,
        iva=iva,
        total=total,
        conceptos=conceptos,
        cp=f"{rng.randint(1000, 99999):05d}",
        regimen=rng.choice(REGIMENES),
        uso=rng.choice(USOS),
        forma=rng.choice(FORMAS),
        metodo=rng.choice(METODOS),
        cert_sat="".join(rng.choice("0123456789") for _ in range(20)),
        cert_emisor="".join(rng.choice("0123456789") for _ in range(20)),
    )


def _seal(rng: random.Random, n: int = 180) -> str:
    return base64.b64encode(rng.randbytes(n)).decode()


def _words_amount(total: Decimal) -> str:
    pesos = int(total)
    cents = int((total - pesos) * 100)
    return f"( {_num_words(pesos).upper()} PESOS {cents:02d}/100 M.N. )"


_UNITS_W = ["", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once", "doce",
            "trece", "catorce", "quince", "dieciseis", "diecisiete", "dieciocho", "diecinueve", "veinte"]
_TENS_W = ["", "", "veinti", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"]
_HUND_W = ["", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos", "setecientos",
           "ochocientos", "novecientos"]


def _num_words(n: int) -> str:
    if n == 0:
        return "cero"
    if n < 21:
        return _UNITS_W[n]
    if n < 30:
        return "veinti" + _UNITS_W[n - 20]
    if n < 100:
        t, u = divmod(n, 10)
        return _TENS_W[t] + ("" if u == 0 else " y " + _UNITS_W[u])
    if n == 100:
        return "cien"
    if n < 1000:
        h, r = divmod(n, 100)
        return _HUND_W[h] + ("" if r == 0 else " " + _num_words(r))
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        head = "mil" if th == 1 else _num_words(th) + " mil"
        return head + ("" if r == 0 else " " + _num_words(r))
    mi, r = divmod(n, 1_000_000)
    head = "un millon" if mi == 1 else _num_words(mi) + " millones"
    return head + ("" if r == 0 else " " + _num_words(r))


class _Pdf:
    def __init__(self, path: Path):
        self.c = canvas.Canvas(str(path), pagesize=letter)
        self.w, self.h = letter

    def text(self, x, y, s, size=9, font="Helvetica", color=colors.black, right=False):
        self.c.setFont(font, size)
        self.c.setFillColor(color)
        if right:
            self.c.drawRightString(x, y, s)
        else:
            self.c.drawString(x, y, s)

    def wrap(self, x, y, s, width_chars, size=6, leading=7, font="Courier"):
        for i in range(0, len(s), width_chars):
            self.text(x, y, s[i:i + width_chars], size=size, font=font)
            y -= leading
        return y

    def line(self, x1, y1, x2, y2, width=0.5, color=colors.black):
        self.c.setStrokeColor(color)
        self.c.setLineWidth(width)
        self.c.line(x1, y1, x2, y2)

    def rect(self, x, y, w, h, fill=None, stroke=colors.black):
        self.c.setStrokeColor(stroke)
        if fill is not None:
            self.c.setFillColor(fill)
        self.c.rect(x, y, w, h, fill=1 if fill is not None else 0, stroke=1)

    def save(self):
        self.c.showPage()
        self.c.save()


def _fmt_date(inv: Invoice, style: str) -> str:
    f = inv.fecha
    if style == "iso":
        return f.strftime("%Y-%m-%dT%H:%M:%S")
    if style == "dmy":
        return f.strftime("%d/%m/%Y %H:%M")
    return f"{f.day} de {MONTH_NAMES[f.month - 1]} de {f.year}"


def _footer(p: _Pdf, inv: Invoice, rng: random.Random, y: float) -> None:
    p.text(40, y, "Sello digital del CFDI:", size=7, font="Helvetica-Bold")
    y = p.wrap(40, y - 9, _seal(rng), 120)
    p.text(40, y - 2, "Sello digital del SAT:", size=7, font="Helvetica-Bold")
    y = p.wrap(40, y - 11, _seal(rng), 120)
    cadena = f"||1.1|{inv.uuid}|{inv.fecha_timbrado.strftime('%Y-%m-%dT%H:%M:%S')}|{_fake_rfc(rng, True)}|{_seal(rng, 40)}|{inv.cert_sat}||"
    p.text(40, y - 2, "Cadena original del complemento de certificacion digital del SAT:", size=7, font="Helvetica-Bold")
    y = p.wrap(40, y - 11, cadena, 120)
    p.text(40, max(y - 6, 20), "Este documento es una representacion impresa de un CFDI", size=7)


def _concept_table(p: _Pdf, inv: Invoice, y: float, header_fill, money_prefix="$", text_color=colors.black) -> float:
    p.rect(40, y - 4, p.w - 80, 14, fill=header_fill, stroke=header_fill)
    hdr = [(44, "Clave"), (100, "Cant."), (135, "Unidad"), (200, "Descripcion")]
    for x, s in hdr:
        p.text(x, y, s, size=8, font="Helvetica-Bold", color=text_color)
    p.text(470, y, "Valor unitario", size=8, font="Helvetica-Bold", color=text_color, right=True)
    p.text(p.w - 44, y, "Importe", size=8, font="Helvetica-Bold", color=text_color, right=True)
    y -= 18
    for c in inv.conceptos:
        p.text(44, y, c.clave, size=8)
        p.text(100, y, f"{c.cantidad}", size=8)
        p.text(135, y, c.unidad.split()[0], size=8)
        p.text(200, y, c.descripcion, size=8)
        p.text(470, y, f"{money_prefix}{_money(c.valor_unitario)}", size=8, right=True)
        p.text(p.w - 44, y, f"{money_prefix}{_money(c.importe)}", size=8, right=True)
        y -= 14
    p.line(40, y + 6, p.w - 40, y + 6)
    return y


def render(inv: Invoice, path: Path, rng: random.Random) -> None:
    {"A": _layout_a, "B": _layout_b, "C": _layout_c, "D": _layout_d, "E": _layout_e}[inv.layout](inv, path, rng)


def _layout_a(inv: Invoice, path: Path, rng: random.Random) -> None:
    p = _Pdf(path)
    top = p.h - 50
    p.text(40, top, inv.nombre_emisor, size=13, font="Helvetica-Bold")
    p.text(40, top - 16, f"RFC: {inv.rfc_emisor}", size=10)
    p.text(40, top - 30, f"Regimen fiscal: {inv.regimen}", size=8)
    p.text(40, top - 42, f"Lugar de expedicion: {inv.cp}", size=8)
    p.rect(330, top - 70, p.w - 370, 82)
    p.text(338, top, "FACTURA", size=12, font="Helvetica-Bold")
    p.text(338, top - 14, f"Serie y folio: {inv.serie_folio}", size=8)
    p.text(338, top - 26, "Folio fiscal:", size=8, font="Helvetica-Bold")
    p.text(338, top - 37, inv.uuid, size=8)
    p.text(338, top - 49, f"Fecha de emision: {_fmt_date(inv, 'iso')}", size=8)
    p.text(338, top - 61, f"No. de certificado: {inv.cert_emisor}", size=7)
    y = top - 100
    p.text(40, y, "RECEPTOR", size=9, font="Helvetica-Bold")
    p.text(40, y - 13, inv.nombre_receptor, size=9)
    p.text(40, y - 25, f"RFC: {inv.rfc_receptor}", size=9)
    p.text(40, y - 37, f"Uso CFDI: {inv.uso}", size=8)
    y = _concept_table(p, inv, y - 64, colors.HexColor("#DDDDDD"))
    y -= 10
    for label, val in (("Subtotal", inv.subtotal), ("IVA 16%", inv.iva), ("Total", inv.total)):
        p.text(450, y, f"{label}:", size=9, font="Helvetica-Bold")
        p.text(p.w - 44, y, f"${_money(val)}", size=9, right=True)
        y -= 13
    p.text(40, y, _words_amount(inv.total), size=7)
    p.text(40, y - 12, f"Forma de pago: {inv.forma}   Metodo de pago: {inv.metodo}", size=7)
    p.text(40, y - 24, f"No. de certificado SAT: {inv.cert_sat}   "
                       f"Fecha de certificacion: {inv.fecha_timbrado.strftime('%Y-%m-%dT%H:%M:%S')}", size=7)
    _footer(p, inv, rng, y - 44)
    p.save()


def _layout_b(inv: Invoice, path: Path, rng: random.Random) -> None:
    p = _Pdf(path)
    top = p.h - 45
    p.c.setFont("Helvetica-Bold", 11)
    p.c.setFillColor(colors.black)
    p.c.drawCentredString(p.w / 2, top, "COMPROBANTE FISCAL DIGITAL POR INTERNET")
    p.text(40, top - 18, f"Folio: {inv.serie_folio}", size=8)
    p.text(40, top - 30, f"Folio fiscal (UUID): {inv.uuid}", size=8)
    p.text(40, top - 42, f"Fecha: {_fmt_date(inv, 'dmy')}", size=8)
    p.text(330, top - 18, f"Fecha y hora de certificacion: {inv.fecha_timbrado.strftime('%d/%m/%Y %H:%M')}", size=7)
    p.text(330, top - 30, f"Certificado SAT: {inv.cert_sat}", size=7)
    y = top - 70
    p.rect(40, y - 52, 255, 64)
    p.rect(310, y - 52, p.w - 350, 64)
    p.text(46, y, "EMISOR", size=8, font="Helvetica-Bold")
    p.text(46, y - 12, inv.nombre_emisor[:44], size=8)
    p.text(46, y - 24, f"R.F.C. {inv.rfc_emisor}", size=8)
    p.text(46, y - 36, inv.regimen[:50], size=7)
    p.text(316, y, "RECEPTOR", size=8, font="Helvetica-Bold")
    p.text(316, y - 12, inv.nombre_receptor[:44], size=8)
    p.text(316, y - 24, f"R.F.C. {inv.rfc_receptor}", size=8)
    p.text(316, y - 36, f"Uso del CFDI: {inv.uso}", size=7)
    y = _concept_table(p, inv, y - 80, colors.HexColor("#CCE0F5"))
    y -= 14
    p.text(40, y, f"Sub-total: ${_money(inv.subtotal)}", size=9, font="Helvetica-Bold")
    p.text(230, y, f"Impuestos trasladados IVA: ${_money(inv.iva)}", size=9, font="Helvetica-Bold")
    p.text(p.w - 44, y, f"Total: ${_money(inv.total)}", size=10, font="Helvetica-Bold", right=True)
    p.text(40, y - 14, f"Importe con letra: {_words_amount(inv.total)}", size=7)
    p.text(40, y - 26, f"{inv.metodo} | {inv.forma} | Moneda: MXN", size=7)
    _footer(p, inv, rng, y - 46)
    p.save()


def _layout_c(inv: Invoice, path: Path, rng: random.Random) -> None:
    p = _Pdf(path)
    y = p.h - 50
    p.text(40, y, f"{inv.nombre_emisor}", size=11, font="Helvetica-Bold")
    y -= 16
    rows = [
        ("RFC del emisor", inv.rfc_emisor),
        ("Regimen", inv.regimen),
        ("Codigo postal", inv.cp),
        ("Serie", inv.serie_folio),
        ("UUID", inv.uuid),
        ("Fecha emision", _fmt_date(inv, "iso")),
        ("Fecha timbrado", inv.fecha_timbrado.strftime("%Y-%m-%dT%H:%M:%S")),
        ("Cliente", inv.nombre_receptor),
        ("RFC del receptor", inv.rfc_receptor),
        ("Uso CFDI", inv.uso),
    ]
    for k, v in rows:
        p.text(40, y, f"{k}:", size=8, font="Helvetica-Bold")
        p.text(150, y, v, size=8)
        y -= 12
    y = _concept_table(p, inv, y - 14, colors.HexColor("#EEEEEE"))
    y -= 12
    for label, val in (("SUBTOTAL", inv.subtotal), ("IVA TRASLADADO 16%", inv.iva), ("TOTAL", inv.total)):
        p.text(380, y, label, size=9, font="Helvetica-Bold")
        p.text(p.w - 44, y, f"${_money(val)}", size=9, right=True)
        y -= 13
    p.text(40, y - 4, f"{inv.forma}  {inv.metodo}", size=7)
    _footer(p, inv, rng, y - 24)
    p.save()


def _layout_d(inv: Invoice, path: Path, rng: random.Random) -> None:
    p = _Pdf(path)
    band = colors.HexColor(rng.choice(["#1F3A5F", "#3B1F5F", "#1F5F4A", "#5F3A1F"]))
    p.rect(0, p.h - 90, p.w, 90, fill=band, stroke=band)
    p.text(40, p.h - 40, inv.nombre_emisor[:40], size=14, font="Helvetica-Bold", color=colors.white)
    p.text(40, p.h - 58, f"RFC EMISOR {inv.rfc_emisor}", size=9, color=colors.white)
    p.text(p.w - 40, p.h - 40, "FACTURA ELECTRONICA", size=11, font="Helvetica-Bold", color=colors.white, right=True)
    p.text(p.w - 40, p.h - 58, f"No. {inv.serie_folio}", size=9, color=colors.white, right=True)
    y = p.h - 115
    p.text(40, y, "FOLIO FISCAL", size=7, font="Helvetica-Bold")
    p.text(40, y - 11, inv.uuid, size=9)
    p.text(330, y, "FECHA DE EXPEDICION", size=7, font="Helvetica-Bold")
    p.text(330, y - 11, _fmt_date(inv, rng.choice(["iso", "dmy"])), size=9)
    y -= 34
    p.text(40, y, "FACTURAR A", size=7, font="Helvetica-Bold")
    p.text(40, y - 11, inv.nombre_receptor[:48], size=9)
    p.text(40, y - 23, f"RFC RECEPTOR {inv.rfc_receptor}", size=9)
    p.text(330, y, "USO CFDI", size=7, font="Helvetica-Bold")
    p.text(330, y - 11, inv.uso, size=8)
    y = _concept_table(p, inv, y - 52, band, money_prefix="MXN ", text_color=colors.white)
    y -= 12
    for label, val in (("SUBTOTAL", inv.subtotal), ("IVA (16%)", inv.iva), ("TOTAL MXN", inv.total)):
        p.text(400, y, label, size=9, font="Helvetica-Bold")
        p.text(p.w - 44, y, f"MXN {_money(val)}", size=9, right=True)
        y -= 13
    p.text(40, y, _words_amount(inv.total), size=7)
    _footer(p, inv, rng, y - 22)
    p.save()


def _layout_e(inv: Invoice, path: Path, rng: random.Random) -> None:
    p = _Pdf(path)
    y = p.h - 48
    p.text(p.w - 40, y, f"Fecha: {_fmt_date(inv, 'long')}", size=9, right=True)
    p.text(40, y, "CFDI de Ingreso", size=12, font="Helvetica-Bold")
    y -= 24
    p.text(40, y, "Datos del cliente", size=9, font="Helvetica-Bold")
    p.text(40, y - 12, f"Razon social: {inv.nombre_receptor}", size=8)
    p.text(40, y - 24, f"Clave RFC: {inv.rfc_receptor}", size=8)
    y -= 46
    p.text(40, y, "Datos del proveedor", size=9, font="Helvetica-Bold")
    p.text(40, y - 12, f"Razon social: {inv.nombre_emisor}", size=8)
    p.text(40, y - 24, f"Clave RFC: {inv.rfc_emisor}", size=8)
    p.text(40, y - 36, f"Regimen: {inv.regimen}", size=8)
    y -= 58
    p.text(40, y, f"Folio Fiscal (UUID) {inv.uuid}", size=8)
    p.text(40, y - 12, f"Folio interno {inv.serie_folio}    Timbrado el {inv.fecha_timbrado.strftime('%d/%m/%Y')}", size=8)
    y = _concept_table(p, inv, y - 40, colors.HexColor("#F2E6D0"))
    y -= 12
    for label, val in (("Importe neto", inv.subtotal), ("I.V.A. Trasladado", inv.iva), ("Gran total", inv.total)):
        p.text(390, y, label, size=9)
        p.text(p.w - 44, y, f"$ {_money(val)}", size=9, right=True)
        y -= 13
    _footer(p, inv, rng, y - 16)
    p.save()


def generate(out_dir: Path, n: int, seed: int, layouts: list[str], prefix: str) -> list[dict]:
    """Render n invoices cycling through layouts and write labels.jsonl."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    fake = Faker("es_MX")
    fake.seed_instance(seed)
    labels = []
    for i in range(n):
        layout = layouts[i % len(layouts)]
        inv = make_invoice(rng, fake, f"{prefix}{i:04d}", layout)
        render(inv, out_dir / f"{inv.doc_id}.pdf", rng)
        labels.append(inv.labels())
    with open(out_dir / "labels.jsonl", "w", encoding="utf-8") as fh:
        for row in labels:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return labels


def to_jsonable(inv: Invoice) -> dict:
    return json.loads(json.dumps(asdict(inv), default=str))
