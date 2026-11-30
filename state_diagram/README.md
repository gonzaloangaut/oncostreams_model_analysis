# Diagrama de estados — Oncostreams

Análisis consolidado de las campañas **V1 + V2 + V3**: 88 combinaciones de densidad e interacción, 64 realizaciones por punto (**5632**), con **N = 1000**, paso de integración **Δt = 0.01** y tiempo final **T = 2000**. El objetivo es caracterizar regímenes de elongación, organización colectiva y extinción morfológica. **No se afirma haber demostrado una transición de fase.**

## Estructura definitiva

```text
state_diagram/
  00_data_validation.ipynb      # cobertura, integridad y protocolos
  01_temporal_analysis.ipynb    # series temporales, mediana e IQR
  02_state_diagram.ipynb        # mapas, heterogeneidad y cortes
  03_spatial_atlas.ipynb        # atlas de 88 puntos y destinos diferentes
  04_activity_and_extinction.ipynb # actividad condicionada y extinción
  05_extinction_mechanism.ipynb # balance morfológico y casos de extinción
  src/state_diagram.py          # definiciones compartidas
  scripts/import_legacy.py     # migración histórica reproducible
  scripts/build_combined.py    # unión y validación de Parquet
  scripts/check_reactivations.py # auditoría opcional puntual
  figures/                      # TODOS los PNG generados: sí van a Git
  latex/state_diagram.tex      # síntesis científica en español
  notes/RESULTS_AND_NEXT_STEPS.md
  notes/FINAL_REVIEW.md
  processed/                    # Parquet, OVITO, datos derivados: fuera de Git
```

Los seis notebooks son la presentación definitiva de los resultados; las exploraciones por campaña y los estudios hexáticos detallados permanecen en el historial/archivo anterior, no como notebooks principales de esta carpeta.

## Datos y ejecución

Datos procesados en `processed/campaigns/v1`, `v2` y `v3`, agrupados en las cinco familias `order_parameters`, `motion`, `clusters`, `deformation` y `overlap`. Para reconstruir el conjunto combinado, desde esta carpeta:

```bash
python scripts/build_combined.py
```

El script exige las tres campañas para las cinco familias y valida **88 puntos, 5632 realizaciones** y los conteos esperados antes de escribir los cinco Parquet de `processed/combined/`. Si hay que recuperar datos de la carpeta histórica, `python scripts/import_legacy.py --old ../state_diagram_legacy` permite importar archivos existentes sin modificarlos. Ajustar la ruta `--old` a la ubicación real del respaldo.

Ejecutar en orden `00`–`05` desde Jupyter con el directorio de análisis accesible. Los notebooks generan figuras **PNG a 300 dpi** en `figures/` y tablas derivadas en `processed/derived/`. Los notebooks mantienen poco contenido incrustado para facilitar los diffs en Git; las imágenes finales se preservan como archivos versionados.

**Importante:** el `.gitignore` excluye `processed/`, cachés de Python y archivos auxiliares de LaTeX, pero **no excluye `figures/*.png`**. Todas las figuras generadas por las seis notebooks se incluyen en Git. No hace falta seleccionar solamente un subconjunto. El informe compilado `latex/state_diagram.pdf` también puede versionarse.

## Definiciones y límites

- `f_E = N_E/N`, `P_2 = f_E P`, `Q_2 = f_E Q`; los subíndices `2` denotan la normalización por todas las células.
- Cluster polar de elongadas: `phenotype=elongated`, `alignment=polar`, `range_factor=1`.
- `S_1/N_E` y `P_2/f_E` se calculan **por snapshot**, solo si `N_E > 0`, y después se promedian. No se reemplazan por el cociente de dos promedios.
- Ventana tardía de mapas: **1500 ≤ t ≤ 2000**. Es una ventana descriptiva, no garantía de estacionariedad.
- `A(T)` es la fracción de realizaciones con `N_E(T) > 0`, no una probabilidad de supervivencia estacionaria ni una demostración de fase activa.
- No hay ruido aditivo angular o traslacional, pero existen condiciones iniciales y decisiones de deformación estocásticas.
- Un snapshot con `f_E = 0` no implica absorción estricta. El script `scripts/check_reactivations.py` documenta reactivaciones muestreadas y casos de actividad entre snapshots.

## Informe LaTeX

El archivo `latex/state_diagram.tex` sigue la estructura del informe anterior y resume los resultados de los **88 puntos** y las prioridades de investigación. Usa directamente las figuras generadas por las notebooks, con rutas relativas `../figures/`.

```bash
cd latex
pdflatex -interaction=nonstopmode -halt-on-error state_diagram.tex
pdflatex -interaction=nonstopmode -halt-on-error state_diagram.tex
```

Consultar `latex/README.md` para la lista de figuras requeridas. El documento distingue hechos observados, hipótesis de atrapamiento efectivo y preguntas abiertas sobre una posible transición activa–absorbente.

## Cierre de campañas y próximo estudio

**V1–V3:** caracterización exploratoria completa para `N=1000` y `T=2000`. Próximo foco: `\widetilde\kappa=2.50`, aproximadamente `0.94 ≤ ρ ≤ 1.00`, con simulaciones más largas, estudio piloto de tamaños finitos y continuaciones desde checkpoints comunes para separar efectos de estructura mecánica y azar. Considerar ruido angular y traslacional por separado en una etapa posterior.

**Pregunta rectora:** ¿qué mecanismos permiten mantener la población elongada y las estructuras colectivas, y qué lleva a algunas realizaciones al atrapamiento morfológico?
