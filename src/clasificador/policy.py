"""Política de decisión combinando NLI, conformal prediction y LLM."""
from __future__ import annotations

import json
import os
import logging
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from dotenv import load_dotenv

from .llm import LLMClient
from .utils import (
    normalize_text,
    contains_whole_word,
    truncate_text,
    extract_important_sentences,
    topk_from_probs,
    safe_dump,
)

load_dotenv()

_LOG = logging.getLogger(__name__)

# Module-level LLM client (will be a no-op if provider/key missing)
_LLMC = LLMClient()


@dataclass
class DecisionPolicy:
    alpha: float
    conformal_cutoff: float
    high_confidence: float = 0.8
    min_prob_for_llm: float = 0.35
    max_set_for_llm: int = 3
    min_prob_for_manual: float = 0.25
    enable_llm: bool = True

    def describe(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClassificationResult:
    probabilities: Dict[str, float]
    prediction_set: List[str]
    nli_top_label: str
    nli_top_prob: float
    decision: str
    final_label: Optional[str]
    final_confidence: float
    method: str
    justification: str
    timestamp: str
    metadata: Optional[Dict[str, Any]] = None
    elements_clave: Optional[List[str]] = None
    llm_details: Optional[Dict[str, Any]] = None


def _format_prompt(text: str, candidate_labels: Sequence[str], confidence_scores: Dict[str, float]) -> tuple[str, str]:
    """Build a system + user prompt for the LLM. We include model scores and a few
    important sentences extracted from the document to help the model on long texts.
    """
    system_prompt = (
        "Eres un experto en clasificación de documentos de seguros.\n"
        "Analiza el documento proporcionado y clasifícalo en una de las categorías disponibles.\n"
        "Responde SOLO con un JSON válido con la estructura exacta solicitada."
    )

    user_lines = [
        "Analiza el siguiente documento y clasifícalo en una de estas categorías:",
        ", ".join(candidate_labels),
        "",
        "Puntuaciones generadas por el modelo inicial:",
        safe_dump(confidence_scores),
        "",
        "Oraciones importantes extraídas del documento:",
        "\n".join(extract_important_sentences(text, n=3)),
        "",
        "Documento (fragmento, truncado si es largo):",
        f"{truncate_text(text, max_chars=3000)}{'...' if len(text) > 3000 else ''}",
        "",
        "Responde con un JSON que contenga EXACTAMENTE estos campos:",
        "{",
        '    "categoria_predicha": "una de las categorias disponibles",',
        '    "confianza": numero del 0 al 100,',
        '    "justificacion": "breve explicacion de tu decision",',
        '    "elementos_clave": ["lista", "de", "elementos", "importantes"]',
        "}",
    ]
    user_prompt = "\n".join(user_lines)
    return system_prompt, user_prompt


def _call_llm(text: str, candidate_labels: Sequence[str], confidence_scores: Dict[str, float]) -> Optional[Dict[str, Any]]:
    """Call the configured LLM via LLMClient and return a parsed JSON dict or None."""
    if not _LLMC or _LLMC._client is None:
        _LOG.debug("LLM client not available; skipping LLM call.")
        return None

    system_prompt, user_prompt = _format_prompt(text, candidate_labels, confidence_scores)
    try:
        parsed = _LLMC.generate(system_prompt, user_prompt)
    except Exception as exc:  # pragma: no cover - defensive: provider/network errors
        _LOG.exception("Error calling LLM: %s", exc)
        return None

    if parsed is None:
        _LOG.debug("LLM returned no parseable JSON.")
        return None

    # Validate predicted category
    predicted = parsed.get("categoria_predicha")
    if predicted is None or predicted not in candidate_labels:
        _LOG.warning("LLM returned invalid or unknown category: %s", predicted)
        return None

    parsed.setdefault("source", "openai" if _LLMC.provider == "openai" else _LLMC.provider)
    return parsed


def fallback_classification(
    text: str,
    candidate_labels: Sequence[str],
    confidence_scores: Dict[str, float],
) -> Dict[str, Any]:
    """Rule-based fallback classification with robust normalization and whole-word matching."""
    text_norm = normalize_text(text)
    rules = {
        "factura de taller": {
            "keywords": [
                "factura",
                "importe",
                "iva",
                "total",
                "euros",
                "eur",
                "pago",
                "transferencia",
                "taller",
                "reparacion",
                "mano de obra",
            ],
            "confidence": 88,
        },
        "informe pericial": {
            "keywords": [
                "informe pericial",
                "perito",
                "valoracion",
                "danos",
                "inspeccion",
                "conclusiones",
                "colegiado",
            ],
            "confidence": 90,
        },
        "parte de accidente": {
            "keywords": [
                "declaracion amistosa",
                "accidente",
                "vehiculo a",
                "vehiculo b",
                "conductor",
                "colision",
                "circunstancias",
            ],
            "confidence": 85,
        },
        "póliza de seguro": {
            "keywords": [
                "poliza",
                "asegurado",
                "coberturas",
                "prima",
                "vigencia",
                "tomador",
                "modalidad",
            ],
            "confidence": 87,
        },
        "atestado policial": {
            "keywords": [
                "atestado",
                "guardia civil",
                "agentes",
                "diligencias",
                "instructor",
                "puesto",
            ],
            "confidence": 92,
        },
    }

    scores: Dict[str, Any] = {}
    for category, rule in rules.items():
        if category not in candidate_labels:
            continue
        matched_keywords = [kw for kw in rule["keywords"] if contains_whole_word(text_norm, kw)]
        if matched_keywords:
            scores[category] = (len(matched_keywords), rule["confidence"], matched_keywords)

    if scores:
        # Prefer categories with more matched keywords; tie-breaker uses confidence
        best_category, (hit_count, confidence, matched_keywords) = max(
            scores.items(), key=lambda item: (item[1][0], item[1][1])
        )
        return {
            "categoria_predicha": best_category,
            "confianza": confidence,
            "justificacion": f"Clasificación basada en {hit_count} palabras clave",
            "elementos_clave": matched_keywords[:4],
            "source": "fallback_rules",
        }

    # Fall back to the top prediction from the zero-shot model
    best_initial = max(confidence_scores.items(), key=lambda item: item[1])
    return {
        "categoria_predicha": best_initial[0],
        "confianza": int(best_initial[1] * 100),
        "justificacion": "Clasificación por modelo zero-shot ante falta de indicadores",
        "elementos_clave": ["analisis basado en modelo zero-shot"],
        "source": "fallback_zero_shot",
    }


def decide_with_policy(
    probs: np.ndarray,
    classes: Sequence[str],
    text: str,
    policy: DecisionPolicy,
    metadata: Optional[Dict[str, Any]] = None,
) -> ClassificationResult:
    confidence_scores = {classes[idx]: float(prob) for idx, prob in enumerate(probs)}
    sorted_scores = sorted(confidence_scores.items(), key=lambda item: item[1], reverse=True)
    top_label, top_prob = sorted_scores[0]

    prediction_set = [label for label, score in confidence_scores.items() if score >= policy.conformal_cutoff]
    if not prediction_set:
        prediction_set = [top_label]

    timestamp = datetime.now().isoformat()
    result_kwargs: Dict[str, Any] = {
        "probabilities": confidence_scores,
        "prediction_set": prediction_set,
        "nli_top_label": top_label,
        "nli_top_prob": top_prob,
        "timestamp": timestamp,
        "metadata": metadata,
    }

    # Auto decision when model is very confident and the prediction set is a singleton
    if len(prediction_set) == 1 and top_prob >= policy.high_confidence:
        return ClassificationResult(
            decision="auto",
            final_label=top_label,
            final_confidence=top_prob,
            method="modelo_zero_shot",
            justification=f"Alta confianza del modelo inicial ({top_prob:.1%})",
            **result_kwargs,
        )

    # Consider asking an LLM if enabled in the policy
    if policy.enable_llm and top_prob >= policy.min_prob_for_llm and len(prediction_set) <= policy.max_set_for_llm:
        try:
            llm_resp = _call_llm(text, classes, confidence_scores)
        except Exception as exc:  # pragma: no cover - manejo defensivo
            _LOG.exception("Error en llamada a LLM: %s", exc)
            llm_resp = None

        if llm_resp is None:
            llm_resp = fallback_classification(text, classes, confidence_scores)

        raw_conf = llm_resp.get("confianza", 0)
        # Accept either 0-1 floats or 0-100 ints
        if isinstance(raw_conf, float) and raw_conf <= 1.0:
            confidence = float(raw_conf)
        else:
            try:
                confidence = float(raw_conf) / 100.0
            except Exception:
                confidence = 0.0

        return ClassificationResult(
            decision="auto_with_llm",
            final_label=llm_resp.get("categoria_predicha"),
            final_confidence=confidence,
            method="llm_real" if llm_resp.get("source") == "openai" else "llm_fallback",
            justification=f"LLM: {llm_resp.get('justificacion', '')}",
            elements_clave=llm_resp.get("elementos_clave"),
            llm_details=llm_resp,
            **result_kwargs,
        )

    # Default to manual review when ambiguous or low-confidence
    return ClassificationResult(
        decision="manual_review",
        final_label=None,
        final_confidence=top_prob,
        method="revision_manual",
        justification=(
            f"Caso ambiguo: {len(prediction_set)} clases candidatas, "
            f"confianza máxima {top_prob:.1%}"
        ),
        **result_kwargs,
    )


def process_batch(
    estimator,
    documents: Sequence[str],
    classes: Sequence[str],
    policy: DecisionPolicy,
    metadata: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[ClassificationResult]:
    probabilities = estimator.predict_proba(documents)
    results: List[ClassificationResult] = []
    for idx, (doc, probs_row) in enumerate(zip(documents, probabilities)):
        meta = metadata[idx] if metadata and idx < len(metadata) else None
        result = decide_with_policy(probs_row, classes, doc, policy, metadata=meta)
        results.append(result)
    return results
