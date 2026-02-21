#!/usr/bin/env python3
"""Pipeline end-to-end para clasificación de documentos de seguros."""
from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REQUIRED_MODULES = {
    "numpy": "numpy",
    "sklearn": "scikit-learn",
    "transformers": "transformers",
    "dotenv": "python-dotenv",
    "torch": "torch",
}


def _check_runtime_dependencies() -> None:
    missing: List[str] = []
    for module_name, package_name in REQUIRED_MODULES.items():
        if importlib.util.find_spec(module_name) is None:
            missing.append(package_name)
    if missing:
        unique = sorted(set(missing))
        suggestion = "pip install " + " ".join(unique)
        raise SystemExit(
            "Dependencias faltantes: {}. Ejecuta `{}` antes de volver a lanzar el script.".format(
                ", ".join(unique), suggestion
            )
        )


_check_runtime_dependencies()

import numpy as np  # noqa: E402
import logging
from logging.handlers import RotatingFileHandler
import json
from dataclasses import asdict

from src.clasificador.conformal import (  # noqa: E402
    build_prediction_set,
    calibrate_conformal_threshold,
    compute_coverage,
    save_calibration_artifacts,
)
from src.clasificador.data import (  # noqa: E402
    DatasetSplit,
    DocumentRecord,
    load_synthetic_dataset,
    split_dataset,
)
from src.clasificador.policy import (  # noqa: E402
    ClassificationResult,
    DecisionPolicy,
    process_batch,
)
from src.clasificador.reporting import coverage_metrics, summarize_results  # noqa: E402
from src.clasificador.zero_shot import HFZeroShotEstimator  # noqa: E402

CATEGORY_LABELS: Dict[str, str] = {
    "factura_taller": "factura de taller",
    "informe_pericial": "informe pericial",
    "parte_accidente": "parte de accidente",
    "poliza_auto": "póliza de seguro",
    "atestado_policial": "atestado policial",
    "comunicacion_siniestro": "comunicación de siniestro",
    "informe_medico": "informe médico",
    "recibo_pago": "recibo de pago",
    "presupuesto_reparacion": "presupuesto de reparación",
    "carta_reclamacion": "carta de reclamación",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clasificador de documentos con conformal + LLM")
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/metadata.jsonl"),
        help="Ruta al archivo metadata.jsonl generado",
    )
    parser.add_argument(
        "--docs-per-category",
        type=int,
        default=80,
        help="Número máximo de documentos por categoría",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.1,
        help="Nivel de riesgo para la predicción conforme",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla aleatoria para muestreo y splits",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=-1,
        help="Dispositivo para el modelo HF (CPU=-1, GPU>=0)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="joeddav/xlm-roberta-large-xnli",
        help="Modelo zero-shot de Hugging Face",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/last_run"),
        help="Directorio donde se guardarán los informes y artefactos",
    )
    parser.add_argument(
        "--disable-llm",
        action="store_true",
        help="Deshabilitar llamadas a LLM externas (útil en entornos offline)",
    )
    parser.add_argument(
        "--save-report",
        action="store_true",
        help="Guardar el informe y métricas en el directorio de salida",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        help="Nivel de logging (DEBUG, INFO, WARNING, ERROR)",
    )
    return parser.parse_args()


def make_metadata_payload(records: List[DocumentRecord]) -> List[Dict[str, str]]:
    payload = []
    for record in records:
        payload.append(
            {
                "path": str(record.path),
                "category": record.category,
                "label": record.label,
            }
        )
    return payload


def run_wrong_label_checks(
    estimator: HFZeroShotEstimator,
    records: List[DocumentRecord],
    classes: List[str],
    policy: DecisionPolicy,
    samples: int = 3,
    seed: int = 42,
) -> List[tuple[Dict[str, str], ClassificationResult]]:
    rng = random.Random(seed)
    picks = rng.sample(records, k=min(samples, len(records)))
    docs = [record.text for record in picks]
    metadata = []
    for record in picks:
        wrong_label = rng.choice([label for label in classes if label != record.label])
        metadata.append(
            {
                "provided_label": wrong_label,
                "ground_truth": record.label,
                "path": str(record.path),
            }
        )
    results = process_batch(estimator, docs, classes, policy, metadata=metadata)
    return list(zip(metadata, results))


def print_document_preview(index: int, record: DocumentRecord) -> None:
    preview = record.text.replace("\n", " ")[:120]
    print(f"Doc {index}: {record.label} | Ruta: {record.path}")
    print(f"   Preview: {preview}...")


def main() -> None:
    args = parse_args()
    classes = list(CATEGORY_LABELS.values())

    print("1) Cargando dataset sintético")
    try:
        texts, y_true, metadata = load_synthetic_dataset(
            args.metadata,
            CATEGORY_LABELS,
            per_category=args.docs_per_category,
            seed=args.seed,
        )
    except FileNotFoundError as exc:
        raise SystemExit(
            f"No se encontró {args.metadata}. Genera los datos primero con "
            "`python scripts/generate_synthetic_insurance_docs.py`."
        ) from exc

    if not texts:
        raise SystemExit(
            "El dataset está vacío. Asegúrate de haber generado documentos sintéticos antes de ejecutar el clasificador."
        )

    print(f"   Documentos totales: {len(texts)}")

    try:
        dataset_split: DatasetSplit = split_dataset(texts, y_true, metadata, seed=args.seed)
    except ValueError as exc:
        raise SystemExit(
            "No se pudo realizar el split estratificado. Verifica que cada categoría tenga suficientes documentos."
        ) from exc

    print(
        f"   Calibración: {len(dataset_split.X_cal)} | Test: {len(dataset_split.X_test)}"
    )

    print("\n2) Entrenando estimador zero-shot")
    estimator = HFZeroShotEstimator(
        model_name=args.model_name,
        candidate_labels=classes,
        device=args.device,
    ).fit(dataset_split.X_cal, dataset_split.y_cal)

    cal_probs = estimator.predict_proba(dataset_split.X_cal)
    try:
        conformal_cutoff, q_hat, _ = calibrate_conformal_threshold(
            cal_probs,
            dataset_split.y_cal,
            alpha=args.alpha,
        )
    except ValueError as exc:
        raise SystemExit(
            "No se pudo calibrar el umbral conforme (quizá la muestra de calibración es demasiado pequeña)."
        ) from exc

    cal_coverage = compute_coverage(
        cal_probs,
        dataset_split.y_cal,
        conformal_cutoff,
        classes,
    )
    mean_set_size = np.mean(
        [
            len(build_prediction_set(row, classes, conformal_cutoff))
            for row in cal_probs
        ]
    )

    print(
        f"Umbral conforme: {conformal_cutoff:.3f} | q_hat: {q_hat:.3f}"
    )
    print(
        f"Cobertura calibración: {cal_coverage:.1%} | Tamaño medio set: {mean_set_size:.2f}"
    )

    policy = DecisionPolicy(alpha=args.alpha, conformal_cutoff=conformal_cutoff)
    print("   Política activa:")
    for key, value in policy.describe().items():
        formatted = f"{value:.3f}" if isinstance(value, float) else value
        print(f"      - {key}: {formatted}")

    print("\n3) Evaluando lote de test")
    meta_payload = make_metadata_payload(dataset_split.meta_test)
    results = process_batch(
        estimator,
        dataset_split.X_test,
        classes,
        policy,
        metadata=meta_payload,
    )

    report = summarize_results(results)
    coverage_info = coverage_metrics(results, classes, dataset_split.y_test)

    print("\nResumen global")
    print(f"Documentos procesados: {len(results)}")
    print(
        f"Auto (NLI): {report.counts['auto']} | Auto con LLM: {report.counts['auto_with_llm']} | "
        f"Manual: {report.counts['manual_review']}"
    )
    print(f"Tasa automatización: {report.automation_rate:.1%}")
    print(f"Uso del LLM: {report.llm_rate:.1%}")
    print(f"Confianza media (casos con clase): {report.avg_confidence:.1%}")
    print(
        f"Cobertura conformal test: {coverage_info['coverage']:.1%} | "
        f"Tamaño medio conjunto: {coverage_info['avg_set_size']:.2f}"
    )

    print("\n4) Pruebas con etiquetas proporcionadas erróneas")
    wrong_checks = run_wrong_label_checks(
        estimator,
        dataset_split.meta_test,
        classes,
        policy,
        seed=args.seed,
    )
    for meta, result in wrong_checks:
        predicted = result.final_label or "sin clasificar"
        status = "OK" if predicted == meta["ground_truth"] else "KO"
        print(
            f"Documento {meta['path']}: etiqueta dada='{meta['provided_label']}' -> "
            f"predicción='{predicted}' ({status})"
        )

    print("\n5) Muestras de documentos de test")
    for idx, record in enumerate(dataset_split.meta_test[:3], start=1):
        print_document_preview(idx, record)


if __name__ == "__main__":
    main()
