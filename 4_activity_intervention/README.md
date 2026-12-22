# Activity interventions — notebooks consolidadas

Esta revisión conserva las simulaciones y los datos procesados existentes. Las
figuras de evidencia principal y las de validación se distinguen en
`cell.metadata.figure_plan` y con etiquetas estables de celda. La clasificación
es la selección de trabajo para redactar el informe, no una obligación de incluir
cada figura marcada como candidata.

## Orden

| Notebook | Contenido |
|---|---|
| 00 | Inventario, validación, definición de alfa y beta, balance de población. |
| 01 | Ejemplos pareados y extinción temprana; reactivaciones como suplemento. |
| 02 | Fracción elongada, tasas por exposición, flujos y contrastes pareados. |
| 03 | Respuesta mecánica inmediata, oposición, contactos y solicitudes. |
| 04 | Orden, tamaño de componentes, velocidades efectivas, coherencia y recambio. |
| 05 | Desestabilización mecánica; integra la antigua 05b, con grupos fijos al tiempo inicial y ajuste por B inicial y contacto. |
| 06 | Estructura relativa, eficiencia de desplazamiento y contrastes ajustados. |
| 07 | Continuaciones hasta tiempo 500 (incluido el control 0.96 desde tiempo cero). |
| 08 | Continuidad de componentes, recambio de miembros y ejemplos visuales. |

La 05b ya no es una notebook independiente. Se conservan los análisis por
tamaño instantáneo y las asociaciones retardadas como diagnósticos, no como
prueba de una cascada mecánica. No se elimina ningún resultado previo de valor
diagnóstico. Algunas figuras se reagrupan en lugar de repetir paneles.

## Datos esperados

Dentro de `activity_intervention/processed/`:

- `job_450387/`: piloto, visualizaciones y reactivaciones opcionales (01).
- `combined_450387_450464/`: 230 ramas de 46 estados iniciales, con
  `mechanical_collective/` y `destabilization_transport/` para 03–06.
- `long_job_450465/`: primera reducción de las continuaciones.
- `long_microscopic_job_450636/`: reducción microscópica de las 56 ramas
  completas desde 0 hasta 500.
- `cluster_lineage_job_*/`: una carpeta exitosa de linajes de las 56 ramas,
  que incluya `_SUCCESS.json` y `visual/`.

Se pueden seleccionar otros directorios mediante ACTIVITY_DATA (02–07),
ACTIVITY_VISUAL_DATA (01), ACTIVITY_LONG_MICRO (07) y ACTIVITY_LINEAGE_DATA (08).
La 00 utiliza ACTIVITY_DATA para la campaña combinada.

No es necesario volver a ejecutar scripts de CCAD si estas carpetas ya están
disponibles. Los archivos procesados no vienen incluidos en este paquete, y el
paquete no cambia los scripts de procesamiento.

## Reproducibilidad y figuras

Ejecutar las notebooks en orden con el kernel habitual, reiniciando y ejecutando
todas las celdas de cada una antes de guardarla. Las ramas de comparación
no constituyen muestras de células independientes: cada contraste usa estados
parentales como unidad estadística. La campaña larga es un subconjunto de
parents originales, no una repetición independiente adicional.

En 04 se mantiene la corrección del orden polar/nemático en los tiempos enteros
a partir del archivo snapshots.csv validado independientemente. No se
reconstruye orden subunitario a partir de la reducción original errónea.
La 07 mantiene todas las comprobaciones entre el pase macroscópico y la
reducción microscópica independiente; los observables de transporte de tiempos
largos tienen una cadencia más gruesa.

El metadato `figure_plan` enumera figuras por el orden de las imágenes que
produce la celda (no por el índice de todos los outputs, pues también hay tablas
e impresiones). `report` indica evidencia principal, `diagnostic` controles o
resultados de apoyo, y `report-candidate` o variantes con selección de panel
indican decisiones que se resolverán al redactar el informe.

**Los scripts de exportación y el TeX anteriores no se actualizan en esta
revisión.** No ejecutar el exportador anterior sobre estas notebooks: usa
índices de celda/salida que ya no corresponden. La exportación definitiva se
preparará junto con el nuevo informe.

Las celdas modificadas se comprobaron sintácticamente y las nuevas agrupaciones
de 03, 05, 06 y 08 se ejecutaron y renderizaron con datos sintéticos. La
validación completa sobre datos reales se debe hacer en el entorno local que
contiene los CSV, NPZ y manifiestos.
