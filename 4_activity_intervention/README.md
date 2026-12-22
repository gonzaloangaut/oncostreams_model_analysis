# Activity interventions

Intervenciones controladas a partir de estados parentales compartidos, con
cinco ramas que permiten variar separadamente la autopropulsión y el umbral
mecánico de contracción. Se comparan 46 estados iniciales a densidades 0.94 y
0.98 durante 100 unidades de tiempo; un subconjunto de ramas se prolonga hasta
500. Se incluyen también los controles largos a densidad 0.96.

[Informe (PDF)](latex/activity_intervention.pdf) ·
[Fuente LaTeX](latex/activity_intervention.tex)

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

Dentro de `4_activity_intervention/processed/`:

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
disponibles. Los datos procesados no se incluyen en Git. Si hay que reconstruir
la campaña combinada, `scripts/combine_activity_data.py` y
`scripts/combine_microscopic_data.py` combinan las reducciones ya existentes.
Los scripts de reducción mecánica y de transporte requieren además el módulo
`process_activity_pilot.py` de la campaña original; hay que recuperarlo de sus scripts originales, ya que
no está versionado actualmente en el repositorio.
Las rutas de los scripts SLURM a `~/activity_intervention/` apuntan al entorno
de CCAD y no a la carpeta numerada del análisis local.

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

El metadato `figure_plan` distingue evidencia principal y diagnósticos, y
las etiquetas `act_*` identifican las celdas seleccionadas. El exportador y
el informe ya corresponden a las notebooks consolidadas. Desde la raíz del
repositorio:

```bash
python 4_activity_intervention/scripts/export_activity_figures.py
```

La exportación lee los PNG de las notebooks ejecutadas y no requiere volver
a ejecutar las simulaciones. Si faltan outputs, hay que ejecutar las celdas
correspondientes con los datos adecuados antes de exportar. Para compilar el
informe, usar `latex/activity_intervention.tex` con las figuras exportadas
en `figures/`.

Las comparaciones distinguen población elongada, organización estructural,
transporte efectivo y recambio de miembros. En particular, `half_motion`
reduce la velocidad activa manteniendo el umbral de contracción de
referencia: no equivale a reducir simultáneamente ambas escalas. Las
conclusiones se refieren a las intervenciones estudiadas; no constituyen un
barrido completo de los parámetros de actividad.
