# Clasificador de Documentos de Seguros

Proyecto para experimentar con clasificación de documentos de seguros en español
utilizando un estimador zero-shot (NLI), calibración con predicción conforme y
escalado a LLM en casos ambiguos.

## Estructura

- `data/` — Documentos sintéticos estilo OCR y `metadata.jsonl` con el índice.
- `scripts/` — Herramientas CLI para generar datos (`generate_synthetic_insurance_docs.py`)
  y ejecutar el pipeline (`run_classification.py`).
- `src/clasificador/` — Módulos reutilizables (`data`, `zero_shot`, `conformal`,
  `policy`, `reporting`).
- `tests/` — Carpeta reservada para futuras pruebas automatizadas.

## Generar datos sintéticos

```bash
python scripts/generate_synthetic_insurance_docs.py --docs-per-category 120
```

El script crea documentos en `data/raw/<categoria>/` e indexa los resultados en
`data/metadata.jsonl`. Los textos emulan salidas reales de OCR (tablas, listas,
ruido tipográfico, cronologías, etc.).

## Ejecutar el pipeline end-to-end

```bash
python scripts/run_classification.py --docs-per-category 80 --alpha 0.1
```

El comando carga el dataset sintético, entrena el estimador zero-shot, calibra el
umbral conforme, procesa el conjunto de test y ejecuta comprobaciones con
etiquetas erróneas. Para habilitar el uso real de LLM define `OPENAI_API_KEY`
(en un `.env` o en el entorno). Si no hay clave disponible, se aplica un
fallback basado en reglas léxicas.
