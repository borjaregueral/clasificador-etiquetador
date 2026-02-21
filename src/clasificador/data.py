"""Gestión de datos y utilidades de carga para el clasificador."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from sklearn.model_selection import train_test_split


@dataclass
class DocumentRecord:
    text: str
    category: str
    label: str
    path: Path


@dataclass
class DatasetSplit:
    X_cal: List[str]
    X_test: List[str]
    y_cal: np.ndarray
    y_test: np.ndarray
    meta_cal: List[DocumentRecord]
    meta_test: List[DocumentRecord]


def load_synthetic_dataset(
    metadata_path: Path,
    category_labels: Dict[str, str],
    per_category: int,
    seed: int = 42,
) -> tuple[List[str], np.ndarray, List[DocumentRecord]]:
    if not metadata_path.exists():
        raise FileNotFoundError(f"No se encuentra el fichero de metadata: {metadata_path}")

    project_root = metadata_path.parent.parent
    buckets: Dict[str, List[Path]] = {cat: [] for cat in category_labels}

    with metadata_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            category = record.get("category")
            file_path = record.get("file_path")
            if category not in buckets or file_path is None:
                continue
            buckets[category].append(project_root / Path(file_path))

    rng = random.Random(seed)
    texts: List[str] = []
    labels_idx: List[int] = []
    metadata: List[DocumentRecord] = []

    category_to_index = {category: idx for idx, category in enumerate(category_labels)}

    for category, files in buckets.items():
        if not files:
            continue
        rng.shuffle(files)
        selected = files if per_category <= 0 else files[:per_category]
        for doc_path in selected:
            text = doc_path.read_text(encoding="utf-8")
            texts.append(text)
            labels_idx.append(category_to_index[category])
            metadata.append(
                DocumentRecord(
                    text=text,
                    category=category,
                    label=category_labels[category],
                    path=doc_path,
                )
            )

    return texts, np.array(labels_idx, dtype=int), metadata


def split_dataset(
    texts: Sequence[str],
    labels: np.ndarray,
    metadata: Sequence[DocumentRecord],
    test_size: float = 0.4,
    seed: int = 42,
) -> DatasetSplit:
    (
        X_cal,
        X_test,
        y_cal,
        y_test,
        meta_cal,
        meta_test,
    ) = train_test_split(
        list(texts),
        np.array(labels),
        list(metadata),
        test_size=test_size,
        random_state=seed,
        stratify=labels,
    )

    return DatasetSplit(
        X_cal=X_cal,
        X_test=X_test,
        y_cal=y_cal,
        y_test=y_test,
        meta_cal=meta_cal,
        meta_test=meta_test,
    )
