"""Utilidades de resumen y reporting para el pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np

from .policy import ClassificationResult


@dataclass
class PipelineReport:
    automation_rate: float
    llm_rate: float
    avg_confidence: float
    counts: Dict[str, int]


def summarize_results(results: Sequence[ClassificationResult]) -> PipelineReport:
    total = len(results) or 1
    counts = {
        "auto": sum(1 for r in results if r.decision == "auto"),
        "auto_with_llm": sum(1 for r in results if r.decision == "auto_with_llm"),
        "manual_review": sum(1 for r in results if r.decision == "manual_review"),
    }
    confidences = [r.final_confidence for r in results if r.final_label]
    avg_conf = float(np.mean(confidences)) if confidences else 0.0
    automation_rate = (counts["auto"] + counts["auto_with_llm"]) / total
    llm_rate = counts["auto_with_llm"] / total
    return PipelineReport(
        automation_rate=automation_rate,
        llm_rate=llm_rate,
        avg_confidence=avg_conf,
        counts=counts,
    )


def coverage_metrics(
    results: Sequence[ClassificationResult],
    labels: Sequence[str],
    y_true: Sequence[int],
) -> Dict[str, float]:
    hits = []
    set_sizes = []
    for idx, result in enumerate(results):
        target_label = labels[y_true[idx]]
        hits.append(target_label in result.prediction_set)
        set_sizes.append(len(result.prediction_set))
    return {
        "coverage": float(np.mean(hits)) if hits else float("nan"),
        "avg_set_size": float(np.mean(set_sizes)) if set_sizes else float("nan"),
    }
