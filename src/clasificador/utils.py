"""Utilities for text normalization and simple helpers."""
from __future__ import annotations

import re
import unicodedata
from typing import List, Sequence, Tuple, Dict, Optional

import numpy as np


def normalize_text(text: str) -> str:
    """Lowercase, remove accents/diacritics and collapse whitespace."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def contains_whole_word(text: str, keyword: str) -> bool:
    """Return True if keyword appears as a whole word in text (case-insensitive)."""
    if not keyword:
        return False
    pattern = rf"\b{re.escape(normalize_text(keyword))}\b"
    return re.search(pattern, normalize_text(text)) is not None


def truncate_text(text: str, max_chars: int = 2000) -> str:
    """Truncate to max_chars, trying to keep sentence boundaries."""
    if text is None:
        return ""
    if len(text) <= max_chars:
        return text
    snippet = text[:max_chars]
    # Attempt to cut at the last sentence end
    m = re.search(r"([.!?])(?=[\s$])", snippet[::-1])
    if m:
        # if found, return up to that punctuation (compute correct index)
        rev_idx = m.start()
        cut_idx = max(0, max_chars - rev_idx)
        return text[:cut_idx].rstrip()
    return snippet.rstrip()


def split_sentences(text: str) -> List[str]:
    """Naive sentence splitter."""
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def extract_important_sentences(text: str, n: int = 3, keywords: Optional[Sequence[str]] = None) -> List[str]:
    """Return the top-n most 'important' sentences using simple heuristics."""
    sentences = split_sentences(text)
    if not sentences:
        return []
    if keywords is None:
        keywords = [
            "factura",
            "importe",
            "poliza",
            "atestado",
            "perito",
            "declaracion",
            "accidente",
            "reclamacion",
            "recibo",
        ]

    keywords_norm = [normalize_text(k) for k in keywords]

    scored_sentences = []
    for sent in sentences:
        s_norm = normalize_text(sent)
        keyword_hits = sum(1 for k in keywords_norm if k in s_norm)
        length_score = min(len(s_norm), 500)
        score = keyword_hits * 10 + length_score // 50
        scored_sentences.append((score, sent))

    scored_sentences.sort(key=lambda x: x[0], reverse=True)
    top = [s for _, s in scored_sentences[:n]]
    return top


def topk_from_probs(probs: Sequence[float], classes: Sequence[str], k: int = 3) -> List[Tuple[str, float]]:
    """Return top-k class,score pairs."""
    arr = np.array(probs)
    if arr.size == 0:
        return []
    idx = np.argsort(arr)[-k:][::-1]
    return [(classes[i], float(arr[i])) for i in idx]


def safe_dump(obj) -> str:
    """Safe JSON dump helper (keeps ascii=False)."""
    import json

    return json.dumps(obj, ensure_ascii=False, indent=2)