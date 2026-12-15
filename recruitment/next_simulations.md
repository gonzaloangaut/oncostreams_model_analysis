# Próximas simulaciones: intervención sobre la actividad

Propuesta de diseño, no campaña ejecutable. Mantener el código y los datos
originales sin modificar. La primera pregunta es si el término activo de
traslación sostiene la generación de nuevas oportunidades, separándolo del
umbral que determina cuándo se solicita una contracción. Los valores de
intervención y tamaños del piloto son propuestas, no parámetros ya acordados.

## 1. Separación de los dos papeles de v0

En unidades del modelo, para cada célula i:

    dr_i/dt = alpha_i v_i^ref e_i + u_i
    u_i = mu_i sum_j F_ij
    request_i = (not_round_i) and (beta_i v_i^ref + e_i dot u_i <= 0)
    v_i^ref = cell_speed_max * (AR_i - 1) / (AR_max - 1)

No cambiar `cell_speed_max`, las fuerzas, el torque, las movilidades, la
geometría de las deformaciones ni su seguridad. alpha=beta=1 recupera el
modelo original. beta multiplica una velocidad de referencia, no la velocidad
activa intervenida. beta=1 mantiene la regla original a igual geometría;
no impide que la tasa de contracción cambie por la dinámica posterior.
alpha=0 no congela posiciones: persisten u_i, torques y saltos de deformación.

Para la oposición mecánica usar B_ref = -u_parallel/v_i^ref en elongadas;
el umbral pasa a ser B_ref >= beta_i. No normalizar por alpha_i*v_i^ref, que
puede ser cero. Con beta=0 la regla explícita solicita contracción si u_parallel
<=0; no es equivalente al tratamiento de velocidad nula en el código viejo.
No usar beta=0 en el primer piloto.

Código inspeccionado: `gonzaloangaut/oncostreams`,
`tumorsphere/core/interaction_batch_numba.py`, función
`_vectorized_compiled_noise_postprocess`. Allí la misma `intrinsic_velocity`
interviene en el desplazamiento y en la proyección/flag de contracción. La
proyección usa la dirección del cuerpo para velocidades no nulas y se anula
cuando la velocidad intrínseca es cero. La intervención debe desacoplar esos
cálculos. La rama numba y la de referencia numpy deben implementarse de forma
coherente o rechazar explícitamente la intervención en el backend no soportado.
No cambiar la ruta aritmética ni el consumo de RNG cuando alpha=beta=1.

La evaluación mecánica del paso k solicita una contracción en el barrido k+1.
Al cargar un checkpoint conservar el flag pendiente original; identificarlo
como preintervención si no se dispone de su evaluación de fuerzas. No
recalcularlo a partir del estado posterior. Las nuevas elongadas conservan su
regla de deformación y comienzan a moverse según la intervención del paso.

## 2. Intervención global: primer piloto

En cada brazo partir del mismo checkpoint de t=2000, RNG restaurado, N=1000,
dt=0.01, kappa=2.5, parámetros restantes originales. Aplicar a todas las
elongadas actuales y futuras de esa rama. Mantener directorios de salida
separados por rho, parent seed, alpha, beta, duración y versión de código.

| Brazo | alpha | beta | Propósito |
|---|---:|---:|---|
| control | 1 | 1 | Reproducción del modelo |
| half_motion | 0.5 | 1 | Menor traslación activa, umbral fijo |
| no_motion | 0 | 1 | Suprimir solo la traslación activa |
| half_threshold | 1 | 0.5 | Umbral de contracción menor, traslación intacta |
| coupled_half | 0.5 | 0.5 | Reducir conjuntamente ambos papeles |

Los brazos con valores 0.5 y 1 forman un factorial 2x2. El brazo alpha=0
es un contraste extremo adicional, no una condición fisiológica.

Piloto técnico: rho=0.94 y 0.98, dos padres activos por densidad seleccionados
antes de mirar las respuestas a la intervención (actividad inicial distinta),
10 unidades = 1000 pasos, cinco brazos = 20 ramas. Registrar el manifest de
selección y las condiciones iniciales. Verificar 1-2 pasos a mano en el
backend numba; después usar el piloto completo. Si el costo es razonable,
24 padres originales x 5 brazos x 100 unidades; reproducir rho=0.96 también.
Se puede reutilizar la rama control existente solamente si la comparación de
código, estados y RNG demuestra equivalencia. No considerar brazos hermanos
como realizaciones independientes. Si se amplía la cohorte, usar nuevos
padres del diagrama seleccionados de forma explícita antes de la respuesta.

Mediciones principales, por padre y ventanas no solapadas:

- f_E(t), P_N(t), P_E(t), fracción de elongadas en componentes S>=6 y S>20;
- exposición R y E, tasa R->E y tasa E->R, solicitudes por exposición E,
  aceptación dada solicitud;
- distribución de B_ref, P(B_ref>=0.9), P(B_ref>=beta), velocidad mecánica
  longitudinal, desplazamiento real y organización;
- para ventanas geométricas, muestra uniforme de llamadas fallidas y todos
  los éxitos, pesos de inclusión y mismo criterio q de recruitment;
- cambios pareados control/intervención por padre, por ejemplo diferencia
  de tasas sobre [0,10], [10,50] y [50,100], cuando haya seguimiento.

Un efecto global sobre R->E puede ser indirecto (a través de f_E y la
organización). No ajustar la comparación causal primaria por variables
posteriores a la intervención: son mediadores. Reportar separadamente
flujos por población, exposiciones y oportunidades; los denominadores
R/E son también afectados por la intervención. Extinción no es un caso
perdido; exposiciones cero implican tasa condicional indefinida.

## 3. Intervención focal: test directo de reclutamiento direccional

Después del piloto global, ramificar antes de un nacimiento registrado del
control, elegido sin condicionar en la supervivencia o el éxito posterior.
Reproducir desde el checkpoint hasta el frame inmediatamente anterior al
barrido del nacimiento. Guardar ese estado y RNG. Para una focal elegida,
aplicar alpha_i=0 o 0.5 en su primer paso de movimiento tras la elongación,
con beta_i=1; el resto tiene alpha=beta=1. La deformación focal debe ser
idéntica en ambos brazos (verificar ID, sweep rank, centro y orientación),
igual que el resto del barrido anterior al primer movimiento intervenido.
Si no es reproducible, descartar técnicamente y no sustituir según el
resultado físico. El pulso termina en la primera contracción de esa focal
o a las 10 unidades; no afectar episodios futuros del mismo ID. Seguir el
entorno durante las 10 unidades completas aun si se contrae la focal.

Cohorte primaria: redondas al final del barrido de nacimiento común,
a menos de 4r0 en la geometría pre-focal, clasificadas en sectores por la
orientación inicial. Las activaciones posteriores en ese mismo barrido
ocurren antes de la intervención y se reportan aparte. Cohorte y sectores
idénticos en ambas ramas. Como en notebook 05, usar primer nacimiento
posterior de cada vecina; no recontar reactivaciones.

Resultados primarios, con denominador fijo de vecinas inicialmente a riesgo:

- fracción que experimenta una primera elongación detrás (y delante/lados)
  a 1, 2, 5 y 10 unidades;
- fracción que se elonga y nace alineada con la dirección focal inicial
  (cos >= cos(pi/4)); esta cantidad incorpora que pueda haber menos eventos;
- fracción todavía redonda con q>0, más fracción ya activada (por separado);
- coseno medio condicionado a que haya nacimiento, como resultado secundario;
- supervivencia focal y desplazamiento real, sin excluir las focales muertas
  de la comparación primaria.

El ruido/promociones angulares pueden consumir RNG en diferente orden una
vez que las ramas divergen; restaurar el mismo estado no garantiza las
mismas propuestas para cada celda después de la divergencia. Es un diseño
pareado por configuración/parent, no un control de toda la historia
estocástica. No congelar artificialmente el entorno en el test dinámico.

Empezar con pocos eventos (p. ej. 2 padres por densidad, 4 focales por padre,
control y alpha=0). Aumentar luego por padres y eventos estratificados por
composición local, evitando tratar focales del mismo padre como réplicas.
Si apagar solo la focal no modifica el reclutamiento, también es posible
redundancia de otras elongadas, no necesariamente ausencia de un mecanismo
activo colectivo.

## 4. Validación de implementación y archivos

Antes de enviar jobs de producción:

1. Probar alpha=beta=1 con y sin nuevos diagnósticos: equivalencia bit a bit
   del control en la misma versión/entorno, eventos, banderas, checkpoint y
   RNG. Probar restauración en mitad del pulso y su finalización.
2. A fuerzas y geometría fijas, variar alpha: solo cambia el término activo
   de desplazamiento. Variar beta: no cambia ese desplazamiento instantáneo,
   sí la bandera prevista. Probar round, alpha=0 y casos justo en el umbral.
3. Registrar en metadata alpha, beta, alcance (global/focal), IDs, paso de
   inicio/fin, padre, checkpoint y hash, seed, dt, código, wheel y backend.
   No sobrescribir checkpoints originales. Registrar el umbral de velocidad
   de referencia y la velocidad activa real como variables distintas.
4. La columna existente `intrinsic_speed` y los validadores del formato
   mecánico presuponen que velocidad de desplazamiento y umbral son iguales.
   Definir un esquema versionado o un stream adicional que conserve ambas
   magnitudes y beta; adaptar validación de las banderas, incluyendo alpha=0.
   No reutilizar sin cambios las notebooks de B y request de recruitment.
5. Conservar eventos exactos y conteos. Guardar snapshots y mecánica de
   alta frecuencia en el piloto; en ramas globales largas usar agregados
   online y snapshots menos frecuentes para evitar multiplicar todo el
   volumen de recruitment. No degradar los datos necesarios para geometría
   exacta (frames, eventos y orden del barrido) en ramas focales. Estimar
   walltime y tamaño real a partir del piloto. Usar output por rama, manifest
   de éxito atómico y pruebas de reanudación.

Los scripts Slurm originales de recruitment y la ruta efectiva de cada
checkpoint están en Serafín; no están en el árbol revisado del repo de
análisis ni en el árbol revisado del simulador. Antes de escribir un submit
real, recuperar el runner, job y submit exactos usados en job_449903, las
versiones de wheel y los flags. No lanzar una campaña con rutas supuestas.

## 5. Extensiones observacionales

No priorizar simplemente multiplicar la duración de los 24 padres. Ampliar
el número de padres independientes para confirmar asociaciones raras; usar
continuaciones de 300-500 unidades en un subconjunto si necesitamos mejorar
seguimiento de episodios, incorporación o persistencia. Para estimar
extinción a gran escala, usar los diagnósticos ligeros de long_time_dynamics.
La campaña microscópica corta mide mantenimiento, no formación desde un
estado inicial redondo. La formación desde cero y una intervención sobre
organización son experimentos posteriores y distintos.
