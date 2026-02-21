from src.clasificador.utils import (
    normalize_text,
    contains_whole_word,
    truncate_text,
    extract_important_sentences,
    topk_from_probs,
)
import numpy as np


def test_normalize_text():
    assert normalize_text("Áé Í  Test\n") == "ae i test"


def test_contains_whole_word():
    assert contains_whole_word("Este documento contiene factura.", "factura")
    assert not contains_whole_word("facturacion es distinto", "factura")


def test_truncate_text():
    long_text = "Sentence. " * 1000
    truncated = truncate_text(long_text, max_chars=200)
    assert len(truncated) <= 200


def test_extract_important_sentences_and_topk():
    txt = "Primera frase. Factura con importe 100 euros. Otra frase con perito y conclusiones."
    top = extract_important_sentences(txt, n=2, keywords=["factura", "perito"])
    assert isinstance(top, list)
    assert len(top) <= 2
    probs = [0.1, 0.7, 0.2]
    classes = ["a", "b", "c"]
    topk = topk_from_probs(probs, classes, k=2)
    assert topk[0][0] == "b"