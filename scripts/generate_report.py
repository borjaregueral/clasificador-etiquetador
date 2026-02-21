#!/usr/bin/env python3
"""CLI to generate insurance reports from raw documents using the report generator.

Example:
  python scripts/generate_report.py -i data/raw/carta_reclamacion -o outputs/reports -n 5 --md --include-raw --seed 42
  Add --calibrate-dir calibration/ to compute conformal q_hat from calibration data (calibration.json or calibration.npz).
"""
from __future__ import annotations

import argparse
import sys
import logging
from pathlib import Path
from typing import Iterable, Tuple, Optional

import json
import numpy as np

# Ensure project src package is importable: add repository root and src/ to sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SRC_DIR = ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Try imports with package name, fallback to src.*
try:
    from clasificador.report_generator import generate_report, save_report  # type: ignore
    from clasificador.conformal import calibrate_conformal_threshold  # type: ignore
except Exception:
    from src.clasificador.report_generator import generate_report, save_report  # type: ignore
    from src.clasificador.conformal import calibrate_conformal_threshold  # type: ignore


def iter_input_files(path: Path, pattern: str = "*.txt") -> Iterable[Path]:
    if path.is_file():
        yield path
    elif path.is_dir():
        for p in sorted(path.rglob(pattern)):
            if p.is_file():
                yield p
    else:
        raise FileNotFoundError(f"Input path not found: {path}")


def sanitize_basename(p: Path) -> str:
    name = p.stem
    return "".join(c for c in name if c.isalnum() or c in ("_", "-")).lower()


def load_calibration_from_dir(path: Path, logger: Optional[logging.Logger] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Load calibration data (probs, true_labels) from a directory or file.

    Supported formats:
      - calibration.json  -> {"probs": [[...], ...], "true_labels": [0,1,...]}
      - any .json in dir with the same structure
      - calibration.npz (.npz) containing arrays "probs" and "true_labels"
    Returns (probs, true_labels)
    """
    if logger is None:
        logger = logging.getLogger("generate_report")

    p = Path(path)
    candidates = []
    if p.is_file():
        candidates = [p]
    elif p.is_dir():
        # common filenames first
        for name in ("calibration.json", "calibration.npz", "calibration.npz"):
            cand = p / name
            if cand.exists():
                candidates.append(cand)
        if not candidates:
            candidates.extend(sorted(p.rglob("*.json")))
            candidates.extend(sorted(p.rglob("*.npz")))
    else:
        raise FileNotFoundError(f"Calibration path not found: {path}")

    for f in candidates:
        try:
            if f.suffix.lower() == ".json":
                obj = json.loads(f.read_text(encoding="utf-8"))
                if "probs" in obj and "true_labels" in obj:
                    probs = np.asarray(obj["probs"], dtype=float)
                    true_labels = np.asarray(obj["true_labels"], dtype=int)
                    if probs.ndim != 2 or true_labels.ndim != 1:
                        logger.warning("Calibration file %s has unexpected shapes (probs=%s true_labels=%s)", f, probs.shape, true_labels.shape)
                        continue
                    return probs, true_labels
            elif f.suffix.lower() == ".npz":
                data = np.load(f, allow_pickle=False)
                if "probs" in data and "true_labels" in data:
                    return data["probs"], data["true_labels"]
        except Exception as e:
            logger.warning("Failed to load calibration file %s: %s", f, e)
    raise ValueError(f"No valid calibration file found in {path}; expected calibration.json or calibration.npz with 'probs' and 'true_labels'.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate structured insurance reports from raw text files.")
    parser.add_argument("--input", "-i", required=True, help="Input file or directory containing raw text files.")
    parser.add_argument("--pattern", "-p", default="*.txt", help="Glob pattern for files when input is a directory (default: *.txt).")
    parser.add_argument("--output", "-o", default="outputs/reports", help="Directory to write generated reports.")
    parser.add_argument("--limit", "-n", type=int, default=0, help="Max number of files to process (0 = all).")
    parser.add_argument("--length", choices=("short", "long"), default="long", help="Report length.")
    parser.add_argument("--md", action="store_true", help="Also produce Markdown output.")
    parser.add_argument("--include-raw", action="store_true", help="Include original text in the Markdown output.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic outputs.")
    # Conformal calibration options
    parser.add_argument("--calibrate-dir", type=str, default=None, help="Directory or file with calibration data (calibration.json or calibration.npz).")
    parser.add_argument("--alpha", type=float, default=0.1, help="Alpha level for conformal calibration (default 0.1).")
    parser.add_argument("--randomize", action="store_true", help="Randomize within ties when calibrating conformal threshold.")
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logger = logging.getLogger("generate_report")

    # Optional calibration
    q_hat = None
    nonconformity = None
    cutoff = None
    if args.calibrate_dir:
        try:
            probs, true_labels = load_calibration_from_dir(Path(args.calibrate_dir), logger=logger)
            logger.info("Loaded calibration data: probs shape %s, true_labels shape %s", probs.shape, true_labels.shape)
            cutoff, q_hat, nonconformity = calibrate_conformal_threshold(probs, true_labels, alpha=args.alpha, randomize=args.randomize, random_state=args.seed)
            logger.info("Calibration computed: q_hat=%.6g cutoff=%.6g", q_hat, cutoff)
        except Exception as e:
            logger.error("Failed to compute calibration from %s: %s", args.calibrate_dir, e)
            logger.error("Continuing without conformal artifacts.")

    processed = 0
    for p in iter_input_files(in_path, pattern=args.pattern):
        if args.limit and processed >= args.limit:
            break
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            logger.error("Failed to read %s: %s", p, e)
            continue

        try:
            report = generate_report(
                text,
                filename=str(p.name),
                length=args.length,
                random_state=(args.seed + processed),
                q_hat=q_hat,
                nonconformity=nonconformity,
                cutoff=cutoff,
            )
            basename = sanitize_basename(p)
            json_path, md_path = save_report(
                report, out_dir, basename=basename, md=args.md, raw_text=text if args.include_raw else None
            )

            logger.info("Wrote %s%s", json_path, f", {md_path}" if md_path else "")
            processed += 1
        except Exception as e:
            logger.exception("Failed to generate report for %s: %s", p, e)

    logger.info("Processed %d files. Output directory: %s", processed, out_dir)


if __name__ == "__main__":
    main()