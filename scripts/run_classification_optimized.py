#!/usr/bin/env python3
"""Optimized pipeline end-to-end para clasificación de documentos de seguros."""
from __future__ import annotations

import argparse
import importlib.util
import random
import sys
import time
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

# Use optimized conformal prediction
from src.clasificador.conformal_optimized import (  # noqa: E402
    OptimizedConformalPredictor,
    build_prediction_set,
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
    parser = argparse.ArgumentParser(description="Clasificador optimizado de documentos con conformal + LLM")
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
        default=Path("runs/optimized_run"),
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
    parser.add_argument(
        "--conformal-method",
        type=str,
        default="adaptive_aps",
        choices=["standard", "aps", "adaptive_aps", "regularized_aps"],
        help="Método de predicción conforme (standard=básico, aps=Adaptive Prediction Sets, adaptive_aps=APS con calibración, regularized_aps=APS regularizado)",
    )
    parser.add_argument(
        "--use-class-specific",
        action="store_true",
        help="Usar umbrales específicos por clase",
    )
    parser.add_argument(
        "--adaptive-threshold",
        action="store_true",
        help="Usar umbral adaptativo basado en incertidumbre",
    )
    parser.add_argument(
        "--high-confidence",
        type=float,
        default=0.6,
        help="Umbral de alta confianza para clasificación automática NLI (default: 0.6)",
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

    print("CLASIFICADOR OPTIMIZADO DE DOCUMENTOS")
    print("-" * 40)
    print(f"Método conformal: {args.conformal_method.upper()}")
    if args.use_class_specific:
        print("Calibración específica por clase activada")
    if args.adaptive_threshold:
        print("Umbral adaptativo activado")
    print()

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

    print(f"Documentos totales: {len(texts)}")

    try:
        dataset_split: DatasetSplit = split_dataset(texts, y_true, metadata, seed=args.seed)
    except ValueError as exc:
        raise SystemExit(
            "No se pudo realizar el split estratificado. Verifica que cada categoría tenga suficientes documentos."
        ) from exc

    print(
        f"Calibración: {len(dataset_split.X_cal)} | Test: {len(dataset_split.X_test)}"
    )

    print("\n2) Entrenando estimador zero-shot con calibración mejorada")
    estimator = HFZeroShotEstimator(
        model_name=args.model_name,
        candidate_labels=classes,
        device=args.device,
        calibration_method="ensemble",  # Use enhanced calibration
        confidence_boost_factor=2.5,
        use_ensemble_scoring=True,
    ).fit(dataset_split.X_cal, dataset_split.y_cal)
    
    # Calibrate the NLI probabilities using the enhanced system
    print("Calibrando probabilidades NLI...")
    estimator.calibrate(dataset_split.X_cal, dataset_split.y_cal)

    print("\n3) Calibrando predictor conformal optimizado")
    start_time = time.perf_counter()
    
    # Create optimized conformal predictor
    conformal_predictor = OptimizedConformalPredictor(
        alpha=args.alpha,
        method=args.conformal_method,
        use_class_specific=args.use_class_specific
    )
    
    # Get calibration probabilities
    cal_probs = estimator.predict_proba(dataset_split.X_cal)
    
    try:
        calibration = conformal_predictor.calibrate(
            cal_probs,
            dataset_split.y_cal,
            classes,
        )
        conformal_cutoff = calibration.cutoff
        q_hat = calibration.q_hat
    except ValueError as exc:
        raise SystemExit(
            "No se pudo calibrar el umbral conforme (quizá la muestra de calibración es demasiado pequeña)."
        ) from exc

    calibration_time = time.perf_counter() - start_time

    # Compute calibration coverage with optimized method
    cal_coverage = conformal_predictor.compute_coverage_vectorized(
        cal_probs, dataset_split.y_cal, classes
    )
    
    # Get prediction sets for set size analysis
    cal_pred_sets, cal_set_sizes = conformal_predictor.build_prediction_sets_vectorized(
        cal_probs, classes, use_adaptive_threshold=args.adaptive_threshold
    )
    mean_set_size = np.mean(cal_set_sizes)

    print(f"Calibración completada en {calibration_time*1000:.2f} ms")
    print(f"Umbral conforme: {conformal_cutoff:.3f} | q_hat: {q_hat:.3f}")
    print(f"Cobertura calibración: {cal_coverage:.1%} | Tamaño medio set: {mean_set_size:.2f}")
    
    if args.use_class_specific and calibration.class_specific_cutoffs:
        print("\n Umbrales específicos por clase:")
        for class_name, cutoff in calibration.class_specific_cutoffs.items():
            print(f"   {class_name}: {cutoff:.3f}")

    policy = DecisionPolicy(
        alpha=args.alpha,
        conformal_cutoff=conformal_cutoff,
        high_confidence=args.high_confidence
    )
    print("\n Política activa:")
    for key, value in policy.describe().items():
        formatted = f"{value:.3f}" if isinstance(value, float) else value
        print(f"      - {key}: {formatted}")

    print("\n4) Evaluando lote de test con predictor optimizado")
    start_time = time.perf_counter()
    
    # Get test probabilities
    test_probs = estimator.predict_proba(dataset_split.X_test)
    
    # Build prediction sets with optimized method
    test_pred_sets, test_set_sizes = conformal_predictor.build_prediction_sets_vectorized(
        test_probs, classes, use_adaptive_threshold=args.adaptive_threshold
    )
    
    eval_time = time.perf_counter() - start_time

    # Process batch for decision policy (existing pipeline compatibility)
    meta_payload = make_metadata_payload(dataset_split.meta_test)
    results = process_batch(
        estimator,
        dataset_split.X_test,
        classes,
        policy,
        metadata=meta_payload,
    )

    # Enhanced coverage analysis with optimized method
    coverage_detailed = conformal_predictor.compute_coverage_vectorized(
        test_probs, dataset_split.y_test, classes, return_details=True
    )

    print(f"⚡ Evaluación completada en {eval_time*1000:.2f} ms")

    report = summarize_results(results)
    coverage_info = coverage_metrics(results, classes, dataset_split.y_test)

    print("\n Resumen global")
    print(f"Documentos procesados: {len(results)}")
    print(
        f"Auto (NLI): {report.counts['auto']} | Auto con LLM: {report.counts['auto_with_llm']} | "
        f"Manual: {report.counts['manual_review']}"
    )
    print(f"Tasa automatización: {report.automation_rate:.1%}")
    print(f"Uso del LLM: {report.llm_rate:.1%}")
    print(f"Confianza media (casos con clase): {report.avg_confidence:.1%}")
    
    print(f"\n Métricas de cobertura optimizadas:")
    print(f"Cobertura conformal: {coverage_detailed['overall_coverage']:.1%} (±{coverage_detailed['coverage_std']:.3f})")
    print(f"Tamaño medio conjunto: {coverage_detailed['avg_set_size']:.2f} (±{coverage_detailed['set_size_std']:.3f})")
    
    if 'class_coverage' in coverage_detailed:
        print("\n Cobertura por clase:")
        for class_name, cov in coverage_detailed['class_coverage'].items():
            if not np.isnan(cov):
                print(f"   {class_name}: {cov:.1%}")

    print("\n5) Pruebas con etiquetas proporcionadas erróneas")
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
            f"{status} Documento {Path(meta['path']).name}: etiqueta dada='{meta['provided_label']}' -> "
            f"predicción='{predicted}'"
        )

    print("\n6) Muestras de documentos de test")
    for idx, record in enumerate(dataset_split.meta_test[:3], start=1):
        print_document_preview(idx, record)

    # Save optimized calibration artifacts if requested
    if args.save_report:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save optimized calibration
        calibration_path = args.output_dir / "calibration_optimized.json"
        conformal_predictor.save_calibration(calibration_path)
        
        # Save detailed results
        results_path = args.output_dir / "results_optimized.json"
        results_data = {
            "config": {
                "conformal_method": args.conformal_method,
                "use_class_specific": args.use_class_specific,
                "adaptive_threshold": args.adaptive_threshold,
                "alpha": args.alpha,
                "docs_per_category": args.docs_per_category,
            },
            "performance": {
                "calibration_time_ms": calibration_time * 1000,
                "evaluation_time_ms": eval_time * 1000,
            },
            "coverage_metrics": {
                "overall_coverage": float(coverage_detailed['overall_coverage']),
                "avg_set_size": float(coverage_detailed['avg_set_size']),
                "coverage_std": float(coverage_detailed['coverage_std']),
                "set_size_std": float(coverage_detailed['set_size_std']),
                "class_coverage": {k: float(v) if not np.isnan(v) else None 
                                 for k, v in coverage_detailed['class_coverage'].items()},
            },
            "automation_metrics": {
                "automation_rate": float(report.automation_rate),
                "llm_rate": float(report.llm_rate),
                "avg_confidence": float(report.avg_confidence),
                "counts": dict(report.counts),
            }
        }
        
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, ensure_ascii=False, indent=2)
        
        print(f"\n Resultados guardados en {args.output_dir}")
        print(f"   - Calibración: {calibration_path}")
        print(f"   - Métricas: {results_path}")

    print(f"\n Clasificación completa con {args.conformal_method.upper()}")


if __name__ == "__main__":
    main()