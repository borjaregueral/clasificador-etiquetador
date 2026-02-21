"""Generate realistic insurance reports from free text."""

from __future__ import annotations

import re
import json
import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple
from pathlib import Path

import numpy as np

from . import conformal as conformal_utils


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _extract_claim_id(text: str) -> Optional[str]:
    patterns = [
        r"\bS?I?N[-–—]?\d{4}[-–—]?\d+\b",
        r"\bexpediente\s*[:\-]?\s*(S?I?N[-–—]?\d{4}[-–—]?\d+)\b",
    ]
    for p in patterns:
        m = re.search(p, text, re.I)
        if m:
            return m.group(0) if m.groups() == () else m.group(1)
    return None


def _extract_insurer(text: str) -> Optional[str]:
    m = re.search(r"A\s+la\s+atenci[oó]n\s+de\s+([^\n\r]+)", text, re.I)
    if m:
        return _normalize(m.group(1))
    for line in text.splitlines():
        if "atenc" in line.lower():
            parts = line.split("de", 1)
            if len(parts) > 1:
                return _normalize(parts[1])
    return None


def _extract_motive(text: str) -> Optional[str]:
    for line in text.splitlines():
        if re.search(r"motiv", line, re.I):
            if ":" in line:
                return _normalize(line.split(":", 1)[1])
            return _normalize(line)
    return None


def _extract_arguments(text: str) -> List[str]:
    out: List[str] = []
    for line in text.splitlines():
        if re.match(r"^\s*[-–•]\s*", line):
            out.append(_normalize(re.sub(r"^\s*[-–•]\s*", "", line)))
    if not out:
        for line in text.splitlines():
            if re.search(r"factur|perit|reapertur|indemn", line, re.I):
                s = _normalize(line)
                if s not in out:
                    out.append(s)
    return out


def _extract_signature(text: str) -> Optional[str]:
    m = re.search(r"Firma\s*[:\-]\s*(.+)", text, re.I)
    if m:
        return _normalize(m.group(1))
    m2 = re.search(r"F[i1]rma\s*[:\-]\s*(.+)", text, re.I)
    if m2:
        return _normalize(m2.group(1))
    return None


def _heuristic_predict(text: str, classes: Sequence[str]) -> Tuple[str, float]:
    low = text.lower()
    scores = {c: 0.0 for c in classes}
    if "reclam" in low or "defensor" in low:
        scores[classes[0]] += 2.0
    if ("recibo" in low or "pago" in low) and len(classes) > 1:
        scores[classes[1]] += 1.5
    if "indemniz" in low:
        scores[classes[0]] += 1.0
    arr = np.array([scores[c] for c in classes], dtype=float)
    if arr.sum() == 0:
        arr = np.ones(len(classes))
    probs = arr / arr.sum()
    idx = int(np.argmax(probs))
    return classes[idx], float(probs[idx])


def _make_prediction_object(probs_row: np.ndarray, classes: Sequence[str], cutoff: Optional[float]) -> Dict[str, Any]:
    probs_list = [float(x) for x in probs_row.tolist()]
    ranked = sorted(zip(classes, probs_list), key=lambda x: x[1], reverse=True)
    top_label, top_score = ranked[0]
    pred_set = (
        conformal_utils.build_prediction_set(probs_row, classes, float(cutoff))
        if cutoff is not None
        else [l for l, p in ranked if p >= 0.1]
    )
    snapshot = conformal_utils.summarize_prediction_sets(probs_row.reshape(1, -1), classes, cutoff if cutoff is not None else 0.0)[0]
    return {
        "top_label": top_label,
        "top_score": top_score,
        "scores": [{"label": l, "probability": p} for l, p in ranked],
        "prediction_set": pred_set,
        "probability_snapshot": snapshot,
    }


def generate_report(
    text: str,
    filename: Optional[str] = None,
    classes: Optional[Sequence[str]] = None,
    probs: Optional[np.ndarray] = None,
    cutoff: Optional[float] = None,
    q_hat: Optional[float] = None,
    nonconformity: Optional[np.ndarray] = None,
    length: str = "long",
    random_state: Optional[int] = None,
) -> Dict[str, Any]:
    """Produce a structured report dictionary from free-text insurance documents.

    The function uses light heuristics to extract structured fields (claim id,
    insurer, motive, evidence, signature) and builds a model-prediction
    snapshot. If `probs` and `classes` are provided, they are used verbatim;
    otherwise a heuristic probability distribution is synthesized.

    The result contains both machine-readable fields and a short natural-language
    summary suitable for faster review. Conformal artifacts (q_hat, nonconformity)
    may be included in the `conformal` section if supplied.
    """
    classes = list(classes) if classes is not None else ["claim_letter", "payment_receipt", "other"]
    rng = np.random.RandomState(seed=random_state)

    claim_id = _extract_claim_id(text)
    insurer = _extract_insurer(text)
    motive = _extract_motive(text)
    arguments = _extract_arguments(text)
    signature = _extract_signature(text)

    # Generated / OCR timestamp extraction (optional)
    gen_m = re.search(r"GENERATED\s*[:\-]\s*([0-9T :\-]+)", text, re.I)
    generated_date = _normalize(gen_m.group(1)) if gen_m else None

    policyholder = signature

    # Build or validate probabilities
    if probs is None:
        top_label, top_conf = _heuristic_predict(text, classes)
        base_top = float(min(max(top_conf, 0.4) + rng.rand() * 0.2, 0.95))
        remaining = 1.0 - base_top
        per_other = remaining / max(1, (len(classes) - 1))
        probs_arr = np.array([base_top if c == top_label else per_other for c in classes], dtype=float)
    else:
        probs_arr = np.asarray(probs, dtype=float).ravel()
        if probs_arr.shape[0] != len(classes):
            raise ValueError("probs length does not match number of classes")

    model_confidence = float(np.max(probs_arr))
    prediction = _make_prediction_object(probs_arr, classes, cutoff)

    # Simple risk heuristics
    low = text.lower()
    if "deneg" in low:
        risk_score = float(min(0.95, 0.7 + rng.rand() * 0.2))
    elif "retras" in low or "pago" in low:
        risk_score = float(min(0.85, 0.5 + rng.rand() * 0.3))
    else:
        risk_score = float(min(0.6, 0.3 + rng.rand() * 0.3))

    timeline: List[Dict[str, Optional[str]]] = []
    if generated_date:
        timeline.append({"when": generated_date, "what": "Document timestamp"})
    if claim_id:
        timeline.append({"when": None, "what": f"Reference: {claim_id}"})

    rec_short = [
        "Open file and verify identity and coverage",
        "Validate invoices and perit reports",
        "Schedule an adjuster inspection if necessary",
    ]

    rec_long = [
        "1) Intake: confirm coverage and record any policy endorsements.",
        "2) Evidence validation: reconcile invoices with accounting and request missing documents.",
        "3) Technical review: commission an independent adjuster if claimant's perit claims higher damages.",
        "4) Offer strategy: assess whether reopening the claim reduces litigation risk.",
    ]

    report: Dict[str, Any] = {
        "report_version": "1.0",
        "source_filename": filename,
        "extracted": {
            "claim_id": claim_id,
            "insurer": insurer,
            "policyholder": policyholder,
            "generated_date": generated_date,
            "motive": motive,
            "signature": signature,
        },
        "evidence": arguments,
        "timeline": timeline,
        "recommended_actions": rec_short if length == "short" else rec_long,
        "risk_score": float(risk_score),
        "model": {
            "classes": list(classes),
            "probabilities": [float(x) for x in probs_arr.tolist()],
            "model_confidence": model_confidence,
            "prediction": prediction,
        },
        "conformal": {
            "q_hat": float(q_hat) if q_hat is not None else None,
            "nonconformity": [float(x) for x in nonconformity.tolist()] if nonconformity is not None else None,
            "cutoff_used": float(cutoff) if cutoff is not None else None,
        },
        "metadata": {"generated_at": datetime.datetime.utcnow().isoformat() + "Z", "language": "es"},
    }

    summary_parts: List[str] = []
    if insurer:
        summary_parts.append(f"Claim submitted to {insurer}.")
    if motive:
        summary_parts.append(f"Main reason: {motive}.")
    summary_parts.append(f"Predicted: {prediction['top_label']} ({prediction['top_score']:.2f}).")
    summary_parts.append(f"Risk score: {report['risk_score']:.2f}.")
    report["summary"] = " ".join(summary_parts)

    return report


def format_markdown(report: Dict[str, Any], length: str = "long", include_raw: bool = False, raw_text: Optional[str] = None) -> str:
    lines: List[str] = []
    ex = report.get("extracted", {})

    lines.append(f"# Informe — {ex.get('claim_id') or 'sin id'}")
    lines.append("")
    lines.append(f"**Aseguradora:** {ex.get('insurer') or 'Desconocida'}  ")
    lines.append(f"**Asegurado:** {ex.get('policyholder') or 'Desconocido'}  ")
    lines.append("")
    lines.append("## Resumen ejecutivo")
    lines.append("")
    lines.append(report.get("summary", ""))
    lines.append("")
    lines.append("## Hechos")
    lines.append(ex.get("motive") or "No motivo identificado.")
    lines.append("")
    lines.append("## Evidencias")
    if report.get("evidence"):
        for e in report["evidence"]:
            lines.append(f"- {e}")
    else:
        lines.append("- No structured evidence found.")
    lines.append("")
    lines.append("## Predicción y confianza")
    mdl = report.get("model", {})
    pred = mdl.get("prediction", {})
    lines.append(f"- Top label: **{pred.get('top_label')}** (score {pred.get('top_score', 0):.2f})")
    lines.append(f"- Prediction set: {pred.get('prediction_set')}")
    lines.append("")
    if report.get("conformal", {}).get("q_hat") is not None:
        lines.append("### Diagnosticos conformales")
        lines.append(f"- q_hat: {report['conformal']['q_hat']}")
    lines.append("")
    lines.append("## Recomendaciones")
    for r in report.get("recommended_actions", []):
        lines.append(f"- {r}")
    lines.append("")
    lines.append("## Cronología")
    for t in report.get("timeline", []):
        lines.append(f"- {t.get('when') or 'fecha desconocida'}: {t.get('what')}")
    lines.append("")
    lines.append("## Metadatos")
    lines.append(f"- Risk score: {report.get('risk_score'):.2f}")
    lines.append(f"- Model confidence: {report.get('model', {}).get('model_confidence'):.2f}")

    if include_raw and raw_text:
        lines.append("")
        lines.append("## Texto original")
        lines.append("```")
        lines.append(raw_text.strip())
        lines.append("```")

    return "\n".join(lines)


def save_report(report: Dict[str, Any], output_dir: str | Path, basename: Optional[str] = None, md: bool = True, raw_text: Optional[str] = None) -> Tuple[Path, Optional[Path]]:
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    base = basename or report.get("extracted", {}).get("claim_id") or f"report_{datetime.datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
    json_path = outdir / f"{base}.json"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    md_path = None
    if md:
        md_text = format_markdown(report, length="long" if len(report.get("recommended_actions", [])) > 3 else "short", include_raw=bool(raw_text), raw_text=raw_text)
        md_path = outdir / f"{base}.md"
        with open(md_path, "w", encoding="utf-8") as fh:
            fh.write(md_text)

    return json_path, md_path