"""Optimized conformal prediction utilities with performance improvements."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union
from pathlib import Path
import json
import logging
from dataclasses import dataclass

import numpy as np

_LOG = logging.getLogger(__name__)


@dataclass
class ConformalCalibration:
    """Stores calibration artifacts for efficient reuse."""
    cutoff: float
    q_hat: float
    nonconformity_scores: np.ndarray
    classes: Sequence[str]
    alpha: float
    method: str = "standard"
    class_specific_cutoffs: Optional[Dict[str, float]] = None


class OptimizedConformalPredictor:
    """Enhanced conformal predictor optimized for poorly calibrated probabilities."""
    
    def __init__(
        self,
        alpha: float = 0.1,
        method: str = "adaptive_aps",
        use_class_specific: bool = True,
        coverage_target: float = 0.9,
        efficiency_weight: float = 0.3
    ):
        self.alpha = alpha
        self.method = method  # "standard", "aps", "adaptive_aps", "regularized_aps"
        self.use_class_specific = use_class_specific
        self.coverage_target = coverage_target
        self.efficiency_weight = efficiency_weight
        self.calibration: Optional[ConformalCalibration] = None
        
    def _compute_adaptive_aps_scores(self, probs: np.ndarray, true_labels: np.ndarray) -> np.ndarray:
        """Compute Adaptive APS scores with regularization for poorly calibrated probabilities."""
        n_samples, n_classes = probs.shape
        scores = np.zeros(n_samples)
        
        # Apply probability sharpening to combat miscalibration
        temperature = self._estimate_calibration_temperature(probs, true_labels)
        adjusted_probs = self._temperature_scale_probs(probs, temperature)
        
        # Sort probabilities in descending order
        sorted_indices = np.argsort(-adjusted_probs, axis=1)
        sorted_probs = np.take_along_axis(adjusted_probs, sorted_indices, axis=1)
        
        # Find position of true label in sorted array
        true_positions = np.zeros(n_samples, dtype=int)
        for i in range(n_samples):
            true_label = true_labels[i]
            pos = np.where(sorted_indices[i] == true_label)[0][0]
            true_positions[i] = pos
        
        # Compute regularized cumulative probabilities
        cumsum_probs = np.cumsum(sorted_probs, axis=1)
        
        # Add entropy-based penalty for uncertain predictions
        entropies = -np.sum(adjusted_probs * np.log(adjusted_probs + 1e-10), axis=1)
        max_entropy = np.log(n_classes)
        uncertainty_penalty = (entropies / max_entropy) * 0.1  # 10% penalty for maximum entropy
        
        scores = cumsum_probs[np.arange(n_samples), true_positions] + uncertainty_penalty
        
        return 1.0 - scores
    
    def _compute_aps_scores(self, probs: np.ndarray, true_labels: np.ndarray) -> np.ndarray:
        """Compute standard Adaptive Prediction Set nonconformity scores."""
        n_samples, n_classes = probs.shape
        scores = np.zeros(n_samples)
        
        # Sort probabilities in descending order
        sorted_indices = np.argsort(-probs, axis=1)
        sorted_probs = np.take_along_axis(probs, sorted_indices, axis=1)
        
        # Find position of true label in sorted array
        true_positions = np.zeros(n_samples, dtype=int)
        for i in range(n_samples):
            true_label = true_labels[i]
            pos = np.where(sorted_indices[i] == true_label)[0][0]
            true_positions[i] = pos
        
        # Compute cumulative probabilities up to true label
        cumsum_probs = np.cumsum(sorted_probs, axis=1)
        scores = cumsum_probs[np.arange(n_samples), true_positions]
        
        return 1.0 - scores
    
    def _compute_regularized_aps_scores(self, probs: np.ndarray, true_labels: np.ndarray) -> np.ndarray:
        """Compute regularized APS scores that penalize overconfident miscalibrated predictions."""
        # Standard APS scores
        aps_scores = self._compute_aps_scores(probs, true_labels)
        
        # Add regularization based on prediction confidence vs accuracy
        max_probs = np.max(probs, axis=1)
        correct_predictions = np.argmax(probs, axis=1) == true_labels
        
        # Penalty for high confidence incorrect predictions
        confidence_penalty = np.zeros_like(aps_scores)
        overconfident_wrong = (max_probs > 0.8) & (~correct_predictions)
        confidence_penalty[overconfident_wrong] = 0.2 * max_probs[overconfident_wrong]
        
        return aps_scores + confidence_penalty
    
    def _estimate_calibration_temperature(self, probs: np.ndarray, true_labels: np.ndarray) -> float:
        """Estimate calibration temperature from validation probabilities."""
        try:
            from scipy.optimize import minimize_scalar
            
            def temperature_loss(temp):
                if temp <= 0.01:
                    return 1e6
                
                # Convert probs to logits and apply temperature
                logits = np.log(np.clip(probs, 1e-10, 1-1e-10))
                scaled_logits = logits / temp
                
                # Convert back to probabilities
                exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
                temp_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
                
                # Compute negative log-likelihood
                true_probs = temp_probs[np.arange(len(true_labels)), true_labels]
                nll = -np.mean(np.log(true_probs + 1e-10))
                return nll
            
            result = minimize_scalar(temperature_loss, bounds=(0.1, 5.0), method='bounded')
            return max(result.x, 0.5)  # Avoid extreme temperatures
            
        except Exception:
            return 1.0  # Default temperature
    
    def _temperature_scale_probs(self, probs: np.ndarray, temperature: float) -> np.ndarray:
        """Apply temperature scaling to probabilities."""
        if temperature == 1.0:
            return probs
            
        # Convert to logits and scale
        logits = np.log(np.clip(probs, 1e-10, 1-1e-10))
        scaled_logits = logits / temperature
        
        # Convert back to probabilities
        exp_logits = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
    
    def _compute_standard_scores(self, probs: np.ndarray, true_labels: np.ndarray) -> np.ndarray:
        """Compute standard nonconformity scores: 1 - p(true_label)."""
        return 1.0 - probs[np.arange(len(true_labels)), true_labels]
    
    def _compute_nonconformity_vectorized(self, probs: np.ndarray, true_labels: np.ndarray) -> np.ndarray:
        """Enhanced vectorized nonconformity score computation."""
        if self.method == "adaptive_aps":
            return self._compute_adaptive_aps_scores(probs, true_labels)
        elif self.method == "regularized_aps":
            return self._compute_regularized_aps_scores(probs, true_labels)
        elif self.method == "aps":
            return self._compute_aps_scores(probs, true_labels)
        else:
            return self._compute_standard_scores(probs, true_labels)
    
    def calibrate(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        classes: Sequence[str],
        randomize: bool = False,
        random_state: Optional[int] = None,
    ) -> ConformalCalibration:
        """Enhanced calibration with adaptive thresholding for poorly calibrated probabilities."""
        nonconformity = self._compute_nonconformity_vectorized(cal_probs, cal_labels)
        
        # Analyze calibration quality
        calibration_quality = self._assess_calibration_quality(cal_probs, cal_labels)
        _LOG.info(f"Calibration quality metrics: {calibration_quality}")
        
        # Adjust alpha based on calibration quality for better coverage
        adjusted_alpha = self._adaptive_alpha_adjustment(self.alpha, calibration_quality)
        _LOG.info(f"Adjusted alpha from {self.alpha:.3f} to {adjusted_alpha:.3f}")
        
        if self.use_class_specific:
            # Enhanced class-specific calibration
            class_cutoffs = {}
            for class_idx, class_name in enumerate(classes):
                class_mask = cal_labels == class_idx
                n_class_samples = np.sum(class_mask)
                
                if n_class_samples >= 5:  # Minimum samples for reliable calibration
                    class_scores = nonconformity[class_mask]
                    class_probs = cal_probs[class_mask]
                    
                    # Per-class calibration quality adjustment
                    class_quality = self._assess_class_calibration_quality(class_probs, class_idx)
                    class_alpha = self._adaptive_alpha_adjustment(adjusted_alpha, class_quality, per_class=True)
                    
                    cutoff = self._compute_quantile(class_scores, class_alpha, randomize, random_state)
                    class_cutoffs[class_name] = 1.0 - cutoff
                    
                    _LOG.debug(f"Class {class_name}: alpha={class_alpha:.3f}, cutoff={1.0-cutoff:.3f}, samples={n_class_samples}")
                else:
                    # Use global threshold for classes with few samples
                    _LOG.warning(f"Insufficient samples ({n_class_samples}) for class {class_name}, using global threshold")
                    global_q_hat = self._compute_quantile(nonconformity, adjusted_alpha, randomize, random_state)
                    class_cutoffs[class_name] = 1.0 - global_q_hat
            
            # Global cutoff as backup
            global_q_hat = self._compute_quantile(nonconformity, adjusted_alpha, randomize, random_state)
            global_cutoff = 1.0 - global_q_hat
        else:
            class_cutoffs = None
            global_q_hat = self._compute_quantile(nonconformity, adjusted_alpha, randomize, random_state)
            global_cutoff = 1.0 - global_q_hat
        
        self.calibration = ConformalCalibration(
            cutoff=global_cutoff,
            q_hat=global_q_hat,
            nonconformity_scores=nonconformity,
            classes=classes,
            alpha=self.alpha,  # Store original alpha
            method=self.method,
            class_specific_cutoffs=class_cutoffs
        )
        
        return self.calibration
    
    def _assess_calibration_quality(self, probs: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """Assess the quality of probability calibration."""
        try:
            from sklearn.calibration import calibration_curve
            
            # Overall calibration assessment
            max_probs = np.max(probs, axis=1)
            predictions = np.argmax(probs, axis=1)
            accuracy = np.mean(predictions == labels)
            
            # Confidence-accuracy gap
            avg_confidence = np.mean(max_probs)
            confidence_accuracy_gap = abs(avg_confidence - accuracy)
            
            # Expected Calibration Error (ECE) approximation
            try:
                fraction_of_positives, mean_predicted_value = calibration_curve(
                    (predictions == labels).astype(int), max_probs, n_bins=10
                )
                ece = np.mean(np.abs(fraction_of_positives - mean_predicted_value))
            except:
                ece = confidence_accuracy_gap  # Fallback
            
            # Entropy analysis
            entropies = -np.sum(probs * np.log(probs + 1e-10), axis=1)
            avg_entropy = np.mean(entropies)
            max_entropy = np.log(probs.shape[1])
            normalized_entropy = avg_entropy / max_entropy
            
            return {
                'accuracy': float(accuracy),
                'avg_confidence': float(avg_confidence),
                'confidence_accuracy_gap': float(confidence_accuracy_gap),
                'ece': float(ece),
                'normalized_entropy': float(normalized_entropy),
                'overconfidence_score': max(0.0, float(confidence_accuracy_gap))
            }
            
        except Exception as e:
            _LOG.warning(f"Failed to assess calibration quality: {e}")
            return {'accuracy': 0.5, 'overconfidence_score': 0.3}
    
    def _assess_class_calibration_quality(self, class_probs: np.ndarray, class_idx: int) -> Dict[str, float]:
        """Assess calibration quality for a specific class."""
        max_probs = class_probs[:, class_idx]
        avg_confidence = np.mean(max_probs)
        
        # Simple quality measure based on confidence distribution
        confidence_variance = np.var(max_probs)
        
        return {
            'avg_confidence': float(avg_confidence),
            'confidence_variance': float(confidence_variance),
            'overconfidence_score': max(0.0, float(avg_confidence - 0.5))  # Rough estimate
        }
    
    def _adaptive_alpha_adjustment(self, base_alpha: float, quality_metrics: Dict[str, float], per_class: bool = False) -> float:
        """Adaptively adjust alpha based on calibration quality."""
        overconfidence = quality_metrics.get('overconfidence_score', 0.0)
        ece = quality_metrics.get('ece', overconfidence)
        
        # For poorly calibrated models, be more conservative (lower alpha = higher coverage)
        if ece > 0.15:  # Significantly miscalibrated
            adjustment_factor = 0.7  # Make it more conservative
        elif ece > 0.08:  # Moderately miscalibrated
            adjustment_factor = 0.85
        else:  # Well calibrated
            adjustment_factor = 1.0
        
        # Additional adjustment for class-specific calibration
        if per_class:
            adjustment_factor *= 0.9  # Slightly more conservative for per-class
        
        adjusted_alpha = base_alpha * adjustment_factor
        return max(0.01, min(0.3, adjusted_alpha))  # Keep in reasonable bounds
    
    def _compute_quantile(
        self, 
        scores: np.ndarray, 
        alpha: float,
        randomize: bool = False,
        random_state: Optional[int] = None
    ) -> float:
        """Compute the conformal quantile efficiently."""
        if len(scores) == 0:
            raise ValueError("Need at least one score to compute quantile")
        
        sorted_scores = np.sort(scores)
        n = len(sorted_scores)
        idx = int(np.ceil((n + 1) * (1 - alpha))) - 1
        idx = np.clip(idx, 0, n - 1)
        
        if not randomize:
            return float(sorted_scores[idx])
        
        # Randomization for exact finite-sample guarantees
        rng = np.random.RandomState(seed=random_state)
        if idx == 0:
            return float(sorted_scores[0])
        
        lower = sorted_scores[idx - 1]
        upper = sorted_scores[idx]
        if upper == lower:
            return float(upper)
        
        u = rng.rand()
        return float(lower + u * (upper - lower))
    
    def build_prediction_sets_vectorized(
        self, 
        test_probs: np.ndarray, 
        classes: Sequence[str],
        use_adaptive_threshold: bool = True  # Default to adaptive for better handling
    ) -> Tuple[List[List[str]], np.ndarray]:
        """Enhanced prediction set building optimized for poorly calibrated probabilities."""
        if self.calibration is None:
            raise ValueError("Must calibrate before building prediction sets")
        
        n_samples, n_classes = test_probs.shape
        prediction_sets = []
        set_sizes = np.zeros(n_samples)
        
        # Apply temperature scaling if method supports it
        if self.method in ["adaptive_aps", "regularized_aps"]:
            # Estimate temperature for test set
            test_temp = self._estimate_test_temperature(test_probs)
            adjusted_test_probs = self._temperature_scale_probs(test_probs, test_temp)
        else:
            adjusted_test_probs = test_probs
        
        # Determine base cutoffs
        if self.use_class_specific and self.calibration.class_specific_cutoffs:
            # Enhanced class-specific threshold selection
            top_predictions = np.argmax(adjusted_test_probs, axis=1)
            second_predictions = np.argsort(adjusted_test_probs, axis=1)[:, -2]  # Second highest
            
            # Use confidence-weighted threshold selection
            top_confidence = np.max(adjusted_test_probs, axis=1)
            cutoffs = np.zeros(n_samples)
            
            for i in range(n_samples):
                primary_cutoff = self.calibration.class_specific_cutoffs.get(
                    classes[top_predictions[i]], self.calibration.cutoff
                )
                secondary_cutoff = self.calibration.class_specific_cutoffs.get(
                    classes[second_predictions[i]], self.calibration.cutoff
                )
                
                # Blend thresholds based on confidence gap
                confidence_gap = adjusted_test_probs[i, top_predictions[i]] - adjusted_test_probs[i, second_predictions[i]]
                if confidence_gap > 0.3:  # High confidence case
                    cutoffs[i] = primary_cutoff
                else:  # Low confidence - be more inclusive
                    cutoffs[i] = min(primary_cutoff, secondary_cutoff) * 0.9
        else:
            cutoffs = np.full(n_samples, self.calibration.cutoff)
        
        # Enhanced prediction set construction
        for i in range(n_samples):
            prob_row = adjusted_test_probs[i]
            base_cutoff = cutoffs[i]
            
            if use_adaptive_threshold:
                # Multi-factor adaptive threshold
                entropy = -np.sum(prob_row * np.log(prob_row + 1e-10))
                max_entropy = np.log(n_classes)
                normalized_entropy = entropy / max_entropy
                
                # Top prediction confidence
                max_prob = np.max(prob_row)
                
                # Confidence gap (difference between top 2 predictions)
                sorted_probs = np.sort(prob_row)[::-1]
                confidence_gap = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else sorted_probs[0]
                
                # Adaptive threshold adjustment
                if max_prob > 0.8 and confidence_gap > 0.3:
                    # High confidence, sharp prediction - use higher threshold
                    threshold_factor = 1.2
                elif normalized_entropy > 0.8:
                    # High uncertainty - use lower threshold for more inclusive sets
                    threshold_factor = 0.7
                elif confidence_gap < 0.1:
                    # Very uncertain - be more inclusive
                    threshold_factor = 0.6
                else:
                    # Moderate case
                    threshold_factor = 1.0
                
                threshold = base_cutoff * threshold_factor
            else:
                threshold = base_cutoff
            
            # Build prediction set with enhanced fallback logic
            included_mask = prob_row >= threshold
            
            if not np.any(included_mask):
                # Intelligent fallback based on prediction distribution
                if np.max(prob_row) > 0.5:
                    # Include top prediction
                    included_mask[np.argmax(prob_row)] = True
                else:
                    # Very uncertain case - include top 2 predictions
                    top_2_indices = np.argsort(prob_row)[-2:]
                    included_mask[top_2_indices] = True
            
            # Efficiency check - avoid overly large sets
            max_allowed_size = min(5, max(2, int(n_classes * 0.4)))  # At most 40% of classes
            if np.sum(included_mask) > max_allowed_size:
                # Keep only top predictions
                top_indices = np.argsort(prob_row)[-max_allowed_size:]
                included_mask = np.zeros_like(included_mask, dtype=bool)
                included_mask[top_indices] = True
            
            pred_set = [classes[j] for j in np.where(included_mask)[0]]
            prediction_sets.append(pred_set)
            set_sizes[i] = len(pred_set)
        
        return prediction_sets, set_sizes
    
    def _estimate_test_temperature(self, test_probs: np.ndarray) -> float:
        """Estimate appropriate temperature for test probabilities."""
        # Simple heuristic based on confidence distribution
        max_probs = np.max(test_probs, axis=1)
        avg_max_prob = np.mean(max_probs)
        
        if avg_max_prob > 0.8:  # Overconfident
            return 2.0  # Soften the probabilities
        elif avg_max_prob < 0.4:  # Underconfident
            return 0.7  # Sharpen the probabilities
        else:
            return 1.0  # No adjustment needed
    
    def compute_coverage_vectorized(
        self, 
        test_probs: np.ndarray,
        test_labels: np.ndarray,
        classes: Sequence[str],
        return_details: bool = False
    ) -> Union[float, Dict[str, float]]:
        """Compute coverage efficiently with vectorized operations."""
        prediction_sets, set_sizes = self.build_prediction_sets_vectorized(test_probs, classes)
        
        # Vectorized coverage computation
        true_labels_str = [classes[idx] for idx in test_labels]
        hits = np.array([
            true_labels_str[i] in prediction_sets[i] 
            for i in range(len(true_labels_str))
        ])
        
        overall_coverage = np.mean(hits)
        avg_set_size = np.mean(set_sizes)
        
        if not return_details:
            return float(overall_coverage)
        
        # Per-class coverage
        class_coverage = {}
        for class_idx, class_name in enumerate(classes):
            class_mask = test_labels == class_idx
            if np.sum(class_mask) > 0:
                class_hits = hits[class_mask]
                class_coverage[class_name] = float(np.mean(class_hits))
            else:
                class_coverage[class_name] = float('nan')
        
        return {
            'overall_coverage': float(overall_coverage),
            'avg_set_size': float(avg_set_size),
            'class_coverage': class_coverage,
            'coverage_std': float(np.std(hits)),
            'set_size_std': float(np.std(set_sizes))
        }
    
    def save_calibration(self, path: Path) -> None:
        """Save calibration artifacts efficiently."""
        if self.calibration is None:
            raise ValueError("No calibration to save")
        
        # Prepare data for JSON serialization
        data = {
            'cutoff': float(self.calibration.cutoff),
            'q_hat': float(self.calibration.q_hat),
            'alpha': float(self.calibration.alpha),
            'method': self.calibration.method,
            'classes': list(self.calibration.classes),
            'nonconformity_stats': {
                'mean': float(np.mean(self.calibration.nonconformity_scores)),
                'std': float(np.std(self.calibration.nonconformity_scores)),
                'min': float(np.min(self.calibration.nonconformity_scores)),
                'max': float(np.max(self.calibration.nonconformity_scores))
            }
        }
        
        if self.calibration.class_specific_cutoffs:
            data['class_specific_cutoffs'] = {
                str(k): float(v) for k, v in self.calibration.class_specific_cutoffs.items()
            }
        
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


# Backward compatibility functions
def build_prediction_set(probs_row: np.ndarray, classes: Sequence[str], cutoff: float) -> List[str]:
    """Backward compatible prediction set builder."""
    return [classes[idx] for idx, prob in enumerate(probs_row) if prob >= cutoff]


def compute_nonconformity(probs: np.ndarray, true_labels: np.ndarray) -> np.ndarray:
    """Backward compatible nonconformity computation."""
    return 1.0 - probs[np.arange(len(true_labels)), true_labels]


def calibrate_conformal_threshold(
    probs: np.ndarray,
    true_labels: np.ndarray,
    alpha: float = 0.1,
    randomize: bool = False,
    random_state: Optional[int] = None,
) -> Tuple[float, float, np.ndarray]:
    """Backward compatible calibration function with optimizations."""
    predictor = OptimizedConformalPredictor(alpha=alpha, method="standard")
    classes = [str(i) for i in range(probs.shape[1])]  # Dummy classes for compatibility
    
    calibration = predictor.calibrate(probs, true_labels, classes, randomize, random_state)
    return calibration.cutoff, calibration.q_hat, calibration.nonconformity_scores


def compute_coverage(
    probs: np.ndarray,
    true_labels: np.ndarray,
    cutoff: float,
    classes: Sequence[str],
) -> float:
    """Backward compatible coverage computation."""
    hits = []
    for row, label_idx in zip(probs, true_labels):
        candidate_set = build_prediction_set(row, classes, cutoff)
        hits.append(classes[label_idx] in candidate_set)
    return float(np.mean(hits)) if hits else float("nan")


def save_calibration_artifacts(path: Path, q_hat: float, nonconformity: np.ndarray) -> None:
    """Backward compatible calibration saving."""
    payload = {
        "q_hat": float(q_hat), 
        "nonconformity": [float(x) for x in nonconformity.tolist()],
        "nonconformity_stats": {
            "mean": float(np.mean(nonconformity)),
            "std": float(np.std(nonconformity)),
            "count": int(len(nonconformity))
        }
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)