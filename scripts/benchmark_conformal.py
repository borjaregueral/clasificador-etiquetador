#!/usr/bin/env python3
"""Benchmark script to compare original vs optimized conformal prediction."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Any
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.model_selection import train_test_split

# Import both implementations
from src.clasificador.conformal import (
    calibrate_conformal_threshold as original_calibrate,
    compute_coverage as original_coverage,
    build_prediction_set as original_build_set,
)

from src.clasificador.conformal_optimized import (
    OptimizedConformalPredictor,
    calibrate_conformal_threshold as optimized_calibrate,
    compute_coverage as optimized_coverage,
    build_prediction_set as optimized_build_set,
)

from src.clasificador.data import load_synthetic_dataset
from src.clasificador.zero_shot import HFZeroShotEstimator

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


def generate_synthetic_probabilities(n_samples: int, n_classes: int, seed: int = 42) -> np.ndarray:
    """Generate synthetic probability distributions for testing."""
    rng = np.random.RandomState(seed)
    
    # Generate some realistic-looking probabilities
    # Start with uniform noise then add structure
    probs = rng.exponential(0.3, (n_samples, n_classes))
    
    # Add some structure - make one class typically more likely
    dominant_class = rng.randint(0, n_classes, n_samples)
    for i in range(n_samples):
        probs[i, dominant_class[i]] += rng.uniform(0.5, 2.0)
    
    # Normalize to probabilities
    probs = probs / probs.sum(axis=1, keepdims=True)
    
    return probs


def benchmark_calibration(probs: np.ndarray, labels: np.ndarray, alpha: float = 0.1, n_runs: int = 10):
    """Benchmark calibration performance."""
    print("=" * 60)
    print("CALIBRATION BENCHMARK")
    print("=" * 60)
    
    results = {}
    
    # Original implementation
    original_times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        cutoff_orig, q_hat_orig, nonconf_orig = original_calibrate(probs, labels, alpha)
        end = time.perf_counter()
        original_times.append(end - start)
    
    results['original'] = {
        'mean_time': np.mean(original_times),
        'std_time': np.std(original_times),
        'cutoff': cutoff_orig,
        'q_hat': q_hat_orig,
    }
    
    # Optimized implementation (standard method for fair comparison)
    predictor_std = OptimizedConformalPredictor(alpha=alpha, method="standard")
    classes = [f"class_{i}" for i in range(probs.shape[1])]
    
    optimized_times_std = []
    for _ in range(n_runs):
        start = time.perf_counter()
        calibration_std = predictor_std.calibrate(probs, labels, classes)
        end = time.perf_counter()
        optimized_times_std.append(end - start)
    
    results['optimized_standard'] = {
        'mean_time': np.mean(optimized_times_std),
        'std_time': np.std(optimized_times_std),
        'cutoff': calibration_std.cutoff,
        'q_hat': calibration_std.q_hat,
    }
    
    # Optimized implementation with APS
    predictor_aps = OptimizedConformalPredictor(alpha=alpha, method="aps")
    
    optimized_times_aps = []
    for _ in range(n_runs):
        start = time.perf_counter()
        calibration_aps = predictor_aps.calibrate(probs, labels, classes)
        end = time.perf_counter()
        optimized_times_aps.append(end - start)
    
    results['optimized_aps'] = {
        'mean_time': np.mean(optimized_times_aps),
        'std_time': np.std(optimized_times_aps),
        'cutoff': calibration_aps.cutoff,
        'q_hat': calibration_aps.q_hat,
    }
    
    # Print results
    print(f"Dataset: {len(probs)} samples, {probs.shape[1]} classes")
    print(f"Runs per method: {n_runs}")
    print()
    
    for method, stats in results.items():
        speedup = results['original']['mean_time'] / stats['mean_time']
        print(f"{method.upper()}:")
        print(f"  Time: {stats['mean_time']*1000:.2f}±{stats['std_time']*1000:.2f} ms")
        print(f"  Speedup: {speedup:.2f}x")
        print(f"  Cutoff: {stats['cutoff']:.4f}")
        print(f"  Q-hat: {stats['q_hat']:.4f}")
        print()
    
    return results


def benchmark_coverage(probs: np.ndarray, labels: np.ndarray, cutoff: float, classes: List[str], n_runs: int = 10):
    """Benchmark coverage computation performance."""
    print("=" * 60)
    print("COVERAGE BENCHMARK")
    print("=" * 60)
    
    results = {}
    
    # Original implementation
    original_times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        coverage_orig = original_coverage(probs, labels, cutoff, classes)
        end = time.perf_counter()
        original_times.append(end - start)
    
    results['original'] = {
        'mean_time': np.mean(original_times),
        'std_time': np.std(original_times),
        'coverage': coverage_orig,
    }
    
    # Optimized implementation  
    predictor = OptimizedConformalPredictor()
    predictor.calibration = OptimizedConformalPredictor(method="standard").calibrate(probs[:50], labels[:50], classes).calibration
    predictor.calibration.cutoff = cutoff  # Use same cutoff for fair comparison
    
    optimized_times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        coverage_opt = predictor.compute_coverage_vectorized(probs, labels, classes)
        end = time.perf_counter()
        optimized_times.append(end - start)
    
    results['optimized'] = {
        'mean_time': np.mean(optimized_times),
        'std_time': np.std(optimized_times),
        'coverage': coverage_opt,
    }
    
    # Print results
    print(f"Dataset: {len(probs)} samples, {len(classes)} classes")
    print(f"Runs per method: {n_runs}")
    print()
    
    for method, stats in results.items():
        speedup = results['original']['mean_time'] / stats['mean_time']
        print(f"{method.upper()}:")
        print(f"  Time: {stats['mean_time']*1000:.2f}±{stats['std_time']*1000:.2f} ms") 
        print(f"  Speedup: {speedup:.2f}x")
        print(f"  Coverage: {stats['coverage']:.4f}")
        print()
    
    return results


def benchmark_prediction_sets(probs: np.ndarray, cutoff: float, classes: List[str], n_runs: int = 10):
    """Benchmark prediction set construction."""
    print("=" * 60)
    print("PREDICTION SET BENCHMARK")
    print("=" * 60)
    
    results = {}
    
    # Original implementation
    original_times = []
    all_sets_orig = []
    for _ in range(n_runs):
        start = time.perf_counter()
        sets_orig = [original_build_set(row, classes, cutoff) for row in probs]
        end = time.perf_counter()
        original_times.append(end - start)
        if len(all_sets_orig) == 0:  # Store first run results
            all_sets_orig = sets_orig
    
    avg_size_orig = np.mean([len(s) for s in all_sets_orig])
    
    results['original'] = {
        'mean_time': np.mean(original_times),
        'std_time': np.std(original_times),
        'avg_set_size': avg_size_orig,
    }
    
    # Optimized implementation
    predictor = OptimizedConformalPredictor()
    predictor.calibration = OptimizedConformalPredictor().calibrate(probs[:50], np.arange(50) % len(classes), classes).calibration
    predictor.calibration.cutoff = cutoff
    
    optimized_times = []
    all_sets_opt = []
    for _ in range(n_runs):
        start = time.perf_counter()
        sets_opt, sizes_opt = predictor.build_prediction_sets_vectorized(probs, classes)
        end = time.perf_counter()
        optimized_times.append(end - start)
        if len(all_sets_opt) == 0:
            all_sets_opt = sets_opt
    
    avg_size_opt = np.mean([len(s) for s in all_sets_opt])
    
    results['optimized'] = {
        'mean_time': np.mean(optimized_times),
        'std_time': np.std(optimized_times),
        'avg_set_size': avg_size_opt,
    }
    
    # Print results
    print(f"Dataset: {len(probs)} samples, {len(classes)} classes")
    print(f"Runs per method: {n_runs}")
    print()
    
    for method, stats in results.items():
        speedup = results['original']['mean_time'] / stats['mean_time']
        print(f"{method.upper()}:")
        print(f"  Time: {stats['mean_time']*1000:.2f}±{stats['std_time']*1000:.2f} ms")
        print(f"  Speedup: {speedup:.2f}x") 
        print(f"  Avg set size: {stats['avg_set_size']:.2f}")
        print()
    
    return results


def test_correctness(probs: np.ndarray, labels: np.ndarray, classes: List[str], alpha: float = 0.1):
    """Test correctness of implementations."""
    print("=" * 60)
    print("CORRECTNESS TEST")
    print("=" * 60)
    
    # Test calibration
    cutoff_orig, q_hat_orig, _ = original_calibrate(probs, labels, alpha)
    
    predictor = OptimizedConformalPredictor(alpha=alpha, method="standard")
    calibration_opt = predictor.calibrate(probs, labels, classes)
    
    print(f"Calibration comparison (alpha={alpha}):")
    print(f"  Original - Cutoff: {cutoff_orig:.6f}, Q-hat: {q_hat_orig:.6f}")
    print(f"  Optimized - Cutoff: {calibration_opt.cutoff:.6f}, Q-hat: {calibration_opt.q_hat:.6f}")
    print(f"  Cutoff diff: {abs(cutoff_orig - calibration_opt.cutoff):.8f}")
    print(f"  Q-hat diff: {abs(q_hat_orig - calibration_opt.q_hat):.8f}")
    
    # Test coverage
    coverage_orig = original_coverage(probs, labels, cutoff_orig, classes)
    coverage_opt = predictor.compute_coverage_vectorized(probs, labels, classes)
    
    print(f"\nCoverage comparison:")
    print(f"  Original: {coverage_orig:.6f}")
    print(f"  Optimized: {coverage_opt:.6f}")
    print(f"  Diff: {abs(coverage_orig - coverage_opt):.8f}")
    
    print(f"\nTarget coverage (1-alpha): {1-alpha:.3f}")
    print(f"Both implementations should achieve approximately this coverage.")
    print()


def main():
    parser = argparse.ArgumentParser(description="Benchmark conformal prediction implementations")
    parser.add_argument("--n-samples", type=int, default=1000, help="Number of samples for synthetic test")
    parser.add_argument("--n-classes", type=int, default=10, help="Number of classes")
    parser.add_argument("--n-runs", type=int, default=10, help="Number of benchmark runs")
    parser.add_argument("--alpha", type=float, default=0.1, help="Conformal alpha parameter")
    parser.add_argument("--use-real-data", action="store_true", help="Use real insurance dataset")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output-file", type=Path, help="Save results to JSON file")
    
    args = parser.parse_args()
    
    print("🧪 CONFORMAL PREDICTION BENCHMARK")
    print("==" * 30)
    
    if args.use_real_data:
        print("Loading real insurance dataset...")
        try:
            metadata_path = Path("data/metadata.jsonl")
            texts, y_true, metadata = load_synthetic_dataset(
                metadata_path, 
                CATEGORY_LABELS,
                per_category=20,  # Use small subset for benchmarking
                seed=args.seed
            )
            
            classes = list(CATEGORY_LABELS.values())
            
            # Get probabilities from zero-shot model
            print("Computing probabilities with zero-shot model...")
            estimator = HFZeroShotEstimator(
                candidate_labels=classes,
                device=-1,  # CPU only for consistency
                batch_size=4
            ).fit(texts[:50], y_true[:50])
            
            probs = estimator.predict_proba(texts)
            labels = y_true
            
            print(f"Real dataset: {len(texts)} documents, {len(classes)} classes")
            
        except Exception as e:
            print(f"Error loading real data: {e}")
            print("Falling back to synthetic data...")
            args.use_real_data = False
    
    if not args.use_real_data:
        print("Generating synthetic data...")
        probs = generate_synthetic_probabilities(args.n_samples, args.n_classes, args.seed)
        labels = np.random.RandomState(args.seed).randint(0, args.n_classes, args.n_samples)
        classes = [f"class_{i}" for i in range(args.n_classes)]
        
        print(f"Synthetic dataset: {args.n_samples} samples, {args.n_classes} classes")
    
    print()
    
    # Split data for calibration and testing
    cal_probs, test_probs, cal_labels, test_labels = train_test_split(
        probs, labels, test_size=0.5, random_state=args.seed, stratify=labels
    )
    
    # Run benchmarks
    all_results = {}
    
    # Correctness test
    test_correctness(cal_probs, cal_labels, classes, args.alpha)
    
    # Calibration benchmark
    calib_results = benchmark_calibration(cal_probs, cal_labels, args.alpha, args.n_runs)
    all_results['calibration'] = calib_results
    
    # Get cutoff for other benchmarks
    cutoff = calib_results['original']['cutoff']
    
    # Coverage benchmark
    coverage_results = benchmark_coverage(test_probs, test_labels, cutoff, classes, args.n_runs)
    all_results['coverage'] = coverage_results
    
    # Prediction set benchmark  
    pred_set_results = benchmark_prediction_sets(test_probs, cutoff, classes, args.n_runs)
    all_results['prediction_sets'] = pred_set_results
    
    # Overall summary
    print("=" * 60)
    print("OVERALL SUMMARY")
    print("=" * 60)
    
    overall_speedups = []
    for benchmark_name, benchmark_results in all_results.items():
        if 'original' in benchmark_results and 'optimized' in benchmark_results:
            speedup = benchmark_results['original']['mean_time'] / benchmark_results['optimized']['mean_time']
        elif 'original' in benchmark_results and 'optimized_standard' in benchmark_results:
            speedup = benchmark_results['original']['mean_time'] / benchmark_results['optimized_standard']['mean_time']
        else:
            continue
        overall_speedups.append(speedup)
        print(f"{benchmark_name.replace('_', ' ').title()}: {speedup:.2f}x speedup")
    
    if overall_speedups:
        avg_speedup = np.mean(overall_speedups)
        print(f"\nAverage speedup: {avg_speedup:.2f}x")
    
    # Save results if requested
    if args.output_file:
        # Convert numpy types to native Python types for JSON serialization
        def convert_types(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.float64):
                return float(obj)
            elif isinstance(obj, np.int64):
                return int(obj)
            elif isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_types(item) for item in obj]
            return obj
        
        results_json = convert_types(all_results)
        results_json['benchmark_config'] = {
            'n_samples': len(probs),
            'n_classes': len(classes),
            'n_runs': args.n_runs,
            'alpha': args.alpha,
            'use_real_data': args.use_real_data,
            'seed': args.seed
        }
        
        args.output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_file, 'w') as f:
            json.dump(results_json, f, indent=2)
        print(f"\n📊 Results saved to {args.output_file}")


if __name__ == "__main__":
    main()