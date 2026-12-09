# Simulación Monte-Carlo Paralela de Epidemia (Modelo SIR en Grilla 2D)

Simulación espacial de un brote epidémico sobre una grilla 2D de **1000 × 1000 celdas (1,000,000 de personas)** durante **365 días**, comparando una implementación secuencial y una paralela con partición en bloques, *ghost-cells* y reducción paralela.

## Estructura del proyecto
- `sequential/sir_seq.py`: Simulación secuencial y validación en grilla pequeña.
- `parallel/sir_par.py`: Simulación paralela por bloques con *ghost-cells* y reducción de métricas globales.
- `viz/plot_scaling.py`: Experimentos de *strong scaling*, exportación a `results/scaling.csv` y gráfica `results/speedup.png`.
- `viz/animate_comparison.py`: Animación *side-by-side* (`results/comparison.gif` / `.mp4`) comparando secuencial vs. paralelo.
- `results/`: Resultados experimentales (`scaling.csv`, `speedup.png`, `comparison.gif`).
- `report.pdf`: Informe técnico (máx. 4 páginas).

## Ejecución
1. Validar versión secuencial en grilla pequeña:
   `python sequential/sir_seq.py --validate`
2. Ejecutar experimento de *strong scaling* (ajustado a los núcleos disponibles en el equipo):
   `python viz/plot_scaling.py --height 1000 --width 1000 --days 365 --repeats 3`
3. Generar animación comparativa *side-by-side*:
   `python viz/animate_comparison.py --out results/comparison.gif`

## Entorno experimental
- CPU / Núcleos disponibles: [completar, ej. 4 núcleos lógicos]
- Parámetros base: `1000x1000`, `365` días, `beta=0.12`, `p_rec=0.07`, `p_death=0.01`, `initial_infected=50`, `seed=42`.
