# DocuLens: leer facturas CFDI escaneadas sin teclear nada

*Caso de estudio · Jalil Muñoz Robles · diciembre 2026*

## El problema
Cualquier área de cuentas por pagar en México recibe facturas en PDF: unas traen texto
seleccionable y otras son fotos o escaneos. Alguien tiene que copiar a mano el RFC del emisor y del
receptor, el folio fiscal, la fecha, los montos y los conceptos. Es lento y propenso a errores, y un
solo carácter mal copiado en un RFC o en el UUID rompe la conciliación con el SAT.

## Lo que construí
DocuLens es un servicio que recibe el PDF y devuelve un JSON con esos campos, cada uno con su fuente
y con validaciones fiscales:

1. Detecta si el PDF tiene capa de texto o si es una imagen.
2. Si es imagen, la limpia con OpenCV: invierte franjas oscuras, quita ruido, aplana sombras y la endereza.
3. Lee el texto con Tesseract 5 en español.
4. Busca los campos con dos métodos a la vez: un modelo NER de spaCy entrenado por mí y reglas con
   expresiones regulares tolerantes a errores de OCR.
5. Valida y corrige: el RFC se repara con su dígito verificador y los montos deben cumplir
   IVA = 16 % del subtotal y total = subtotal + IVA. Si falta un monto, se deduce de los otros dos.
6. Lo expone con FastAPI, una página de demo y una imagen Docker.

## Resultados medidos
Sobre 40 facturas sintéticas de prueba, cada una en versión digital y escaneada:

- **Facturas digitales:** F1 promedio de 1.00 en todos los campos.
- **Facturas escaneadas:** F1 promedio de 0.90. Fecha, subtotal, IVA y total en 1.00; RFC emisor
  0.91; conceptos 0.90; el folio fiscal es el campo más difícil (0.58) porque no tiene dígito
  verificador.
- **El preprocesamiento importa:** bajó el error de caracteres del OCR de 33 % a 10 % y subió el F1
  de 0.73 a 0.90.
- **Velocidad:** 24 ms por factura digital y 1.75 s por página escaneada en una máquina de 4 núcleos sin GPU.

## Lo que aprendí
- **Binarizar la imagen empeoró el OCR.** Es el consejo clásico, pero Tesseract 5 ya binariza por
  dentro y pierde detalle si le das blanco y negro puro. Lo medí en un set aparte antes de decidir.
- **Las reglas de negocio valen tanto como el modelo.** La aritmética del IVA y el dígito
  verificador del RFC corrigen errores que ningún modelo detecta solo.
- **Un NER entrenado con pocos formatos no generaliza.** En un diseño de factura que nunca vio, el
  NER solo cayó a 0.45 de F1; combinado con reglas y validación se mantuvo en 0.92.

## Honestidad sobre los datos
Las facturas son sintéticas (nombres de Faker, RFC y UUID inventados) para no usar datos de terceros.
Las métricas son reales, pero sobre datos más limpios que el mundo real. El siguiente paso es
etiquetar a mano facturas reales propias y medir ahí.

**Código:** github.com/JalilSynth/doculens-cfdi-extractor
