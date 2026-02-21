from __future__ import annotations

import sys
from pathlib import Path
import pytest

# Ensure src is importable
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clasificador.report_generator import generate_report, format_markdown


def load_sample(name: str = "data/raw/carta_reclamacion/carta_reclamacion_0000.txt") -> str:
    p = Path(name)
    assert p.exists(), f"Sample file not found: {p}"
    return p.read_text(encoding="utf-8", errors="ignore")


def test_generate_report_structure():
    text = load_sample()
    report = generate_report(text, filename="sample.txt", length="long", random_state=0)
    assert isinstance(report, dict)
    for key in ("extracted", "model", "summary", "risk_score", "recommended_actions", "metadata"):
        assert key in report
    assert isinstance(report["model"].get("classes"), list)
    assert isinstance(report["model"].get("probabilities"), list)
    probs = report["model"]["probabilities"]
    assert all(isinstance(x, float) for x in probs)
    assert 0.0 <= report["risk_score"] <= 1.0


def test_format_markdown_includes_sections_and_raw():
    text = load_sample()
    report = generate_report(text, filename="sample.txt", length="short", random_state=1)
    md = format_markdown(report, length="short", include_raw=True, raw_text=text)
    assert isinstance(md, str)
    assert "# Informe" in md
    assert "## Resumen ejecutivo" in md
    assert "## Texto original" in md
    assert "```" in md