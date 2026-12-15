# contexto.md — DocuLens (doculens-cfdi-extractor)

Archivo de contexto del proyecto (regla de Amo: todo proyecto lleva uno en la raíz).

## Qué es
Pipeline en Python que recibe facturas CFDI en PDF (digitales y escaneadas) y devuelve JSON
validado: RFC emisor y receptor, folio fiscal (UUID), fecha, subtotal, IVA, total y conceptos.
Proyecto de portafolio para un puesto (data scientist / ML de documentos). Repo:
JalilSynth/doculens-cfdi-extractor. En la PC de Amo: D:\PROYECTO_doculens.

## Estado (15 dic 2026): versión 0.1 completa
- Stack: Python 3.11, PyMuPDF, OpenCV, Tesseract 5 (spa), spaCy con NER propio sobre
  es_core_news_md, regex con validación fiscal, FastAPI, Docker, pytest (38 pruebas).
- Datos 100 % sintéticos (generador propio con 5 diseños; el diseño E nunca se usa para entrenar)
  y simulador de escaneo. Sin datos de terceros. 40 facturas de evaluación, digital y escaneada.
- Métricas reales (results/metrics.json):
  - Digital: macro F1 1.000 (ojo: las regex se escribieron viendo todos los diseños).
  - Escaneado: macro F1 0.903 híbrido; regex 0.886; NER solo 0.790. UUID es lo más débil (0.58).
  - Preprocesamiento OpenCV: CER 0.330 → 0.101 y F1 0.731 → 0.903. Binarizar (Otsu o adaptativa)
    y reescalar empeoran a Tesseract 5, por eso quedan apagados por defecto.
  - NER solo en el diseño no visto (E): 0.62 digital, 0.45 escaneado. El híbrido sí generaliza (0.92).
  - Latencia: 24 ms por factura digital, 1.75 s por página escaneada (mediana, 4 vCPU).
- Extensión con Claude: código listo (src/doculens/llm.py, scripts/compare_llm.py) pero NO corrida
  por el presupuesto de $0. No hay métricas de LLM; no inventarlas.

## Arquitectura (src/doculens)
detect (digital o escaneado) · preprocess (invertir franjas oscuras, mediana, aplanar luz,
enderezar, binarizar opcional) · ocr · clean · patterns · rfc (dígito verificador y reparación) ·
extract (regex, resolución y validación aritmética) · ner · pipeline · api · llm · evaluate.
synth/: generador de facturas y simulador de escaneo. scripts/: dataset, caché de OCR, ajuste en dev,
entrenamiento, evaluación, comparación con Claude.

## Pendientes
- Etiquetar a mano 30 a 50 facturas reales de Amo (sin datos de terceros) y medir ahí.
- Correr la comparación con Claude si algún día hay créditos.
- Soportar IVA 8 % fronterizo, retenciones, IEPS y facturas de varias páginas.
- Publicar el caso de estudio en mrjalil.com (borrador en docs/caso_de_estudio.md).

## Reglas
- Reportar solo métricas medidas. Sin guiones en los comentarios del código.
- Commits como JalilSynth, sin trailers Co-Authored-By; Claude no es contributor.
- README en inglés; contexto.md y caso de estudio en español.
