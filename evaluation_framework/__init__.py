"""
AI Model Evaluation Framework
==============================

Comprehensive evaluation framework for LLM and ML models:
- Classification metrics (F1, precision, recall, accuracy)
- Calibration metrics
- Regression testing
- Confidence analysis
- Production monitoring

Demonstrates: LLM evaluation, metrics, calibration, CI/CD testing
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, Field


# =============================================================================
# Data Models
# =============================================================================


class EvaluationResult(BaseModel):
    """Single evaluation result."""

    metric_name: str
    value: float
    confidence_interval: tuple[float, float] = (0.0, 0.0)
    sample_size: int = 0
    timestamp: float = Field(default_factory=time.time)


class ModelPrediction(BaseModel):
    """Model prediction with metadata."""

    prediction: Any
    confidence: float = 0.0
    ground_truth: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluationReport(BaseModel):
    """Complete evaluation report."""

    model_name: str
    metrics: list[EvaluationResult]
    summary: dict[str, float]
    calibration_data: list[dict[str, Any]] | None = None
    regression_results: dict[str, Any] | None = None
    timestamp: float = Field(default_factory=time.time)
    duration_ms: float = 0.0


# =============================================================================
# Classification Metrics
# =============================================================================


class ClassificationMetrics:
    """Calculate classification metrics."""

    @staticmethod
    def precision(y_true: list[int], y_pred: list[int], average: str = "macro") -> float:
        classes = set(y_true) | set(y_pred)
        precisions = []

        for cls in classes:
            tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
            fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            precisions.append(prec)

        if average == "macro":
            return float(np.mean(precisions))
        elif average == "micro":
            total_tp = sum(
                sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
                for c in classes
            )
            total = len(y_true)
            return total_tp / total if total > 0 else 0.0
        else:
            return float(np.mean(precisions))

    @staticmethod
    def recall(y_true: list[int], y_pred: list[int], average: str = "macro") -> float:
        classes = set(y_true) | set(y_pred)
        recalls = []

        for cls in classes:
            tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
            fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            recalls.append(rec)

        if average == "macro":
            return float(np.mean(recalls))
        elif average == "micro":
            total_tp = sum(
                sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
                for c in classes
            )
            total = len(y_true)
            return total_tp / total if total > 0 else 0.0
        else:
            return float(np.mean(recalls))

    @staticmethod
    def f1_score(y_true: list[int], y_pred: list[int], average: str = "macro") -> float:
        p = ClassificationMetrics.precision(y_true, y_pred, average)
        r = ClassificationMetrics.recall(y_true, y_pred, average)
        return 2 * (p * r) / (p + r) if (p + r) > 0 else 0.0

    @staticmethod
    def accuracy(y_true: list[int], y_pred: list[int]) -> float:
        if not y_true:
            return 0.0
        correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
        return correct / len(y_true)

    @staticmethod
    def confusion_matrix(y_true: list[int], y_pred: list[int]) -> dict[str, dict[str, int]]:
        classes = sorted(set(y_true) | set(y_pred))
        matrix: dict[str, dict[str, int]] = {}

        for true_cls in classes:
            matrix[str(true_cls)] = {}
            for pred_cls in classes:
                count = sum(
                    1 for t, p in zip(y_true, y_pred)
                    if t == true_cls and p == pred_cls
                )
                matrix[str(true_cls)][str(pred_cls)] = count

        return matrix

    @staticmethod
    def per_class_report(y_true: list[int], y_pred: list[int]) -> dict[str, dict[str, float]]:
        classes = sorted(set(y_true) | set(y_pred))
        report: dict[str, dict[str, float]] = {}

        for cls in classes:
            tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
            fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
            fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)

            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

            report[str(cls)] = {
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "support": sum(1 for t in y_true if t == cls),
            }

        return report


# =============================================================================
# Calibration Metrics
# =============================================================================


class CalibrationMetrics:
    """Evaluate model calibration (confidence vs accuracy)."""

    @staticmethod
    def expected_calibration_error(
        confidences: list[float],
        correct: list[bool],
        n_bins: int = 10,
    ) -> float:
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0

        for i in range(n_bins):
            low, high = bin_boundaries[i], bin_boundaries[i + 1]
            mask = [(low <= c < high) for c in confidences]

            if not any(mask):
                continue

            bin_conf = [c for c, m in zip(confidences, mask) if m]
            bin_correct = [c for c, m in zip(correct, mask) if m]

            avg_conf = np.mean(bin_conf)
            avg_acc = np.mean([1.0 if x else 0.0 for x in bin_correct])
            bin_size = len(bin_conf) / len(confidences)

            ece += bin_size * abs(avg_acc - avg_conf)

        return float(ece)

    @staticmethod
    def maximum_calibration_error(
        confidences: list[float],
        correct: list[bool],
        n_bins: int = 10,
    ) -> float:
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        mce = 0.0

        for i in range(n_bins):
            low, high = bin_boundaries[i], bin_boundaries[i + 1]
            mask = [(low <= c < high) for c in confidences]

            if not any(mask):
                continue

            bin_conf = [c for c, m in zip(confidences, mask) if m]
            bin_correct = [c for c, m in zip(correct, mask) if m]

            avg_conf = np.mean(bin_conf)
            avg_acc = np.mean([1.0 if x else 0.0 for x in bin_correct])

            mce = max(mce, abs(avg_acc - avg_conf))

        return float(mce)

    @staticmethod
    def reliability_diagram(
        confidences: list[float],
        correct: list[bool],
        n_bins: int = 10,
    ) -> list[dict[str, Any]]:
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        diagram = []

        for i in range(n_bins):
            low, high = bin_boundaries[i], bin_boundaries[i + 1]
            mask = [(low <= c < high) for c in confidences]

            if not any(mask):
                continue

            bin_conf = [c for c, m in zip(confidences, mask) if m]
            bin_correct = [c for c, m in zip(correct, mask) if m]

            diagram.append(
                {
                    "bin_lower": float(low),
                    "bin_upper": float(high),
                    "mean_confidence": float(np.mean(bin_conf)),
                    "mean_accuracy": float(np.mean([1.0 if x else 0.0 for x in bin_correct])),
                    "count": len(bin_conf),
                }
            )

        return diagram


# =============================================================================
# Regression Testing
# =============================================================================


class RegressionTester:
    """Detect model performance regressions."""

    def __init__(self, baseline_threshold: float = 0.05) -> None:
        self.baseline_threshold = baseline_threshold
        self._baselines: dict[str, float] = {}

    def set_baseline(self, metric_name: str, value: float) -> None:
        self._baselines[metric_name] = value

    def check_regression(
        self, metric_name: str, current_value: float
    ) -> dict[str, Any]:
        baseline = self._baselines.get(metric_name)
        if baseline is None:
            return {
                "regressed": False,
                "message": f"No baseline for {metric_name}",
            }

        change = baseline - current_value
        regressed = change > self.baseline_threshold

        return {
            "metric": metric_name,
            "baseline": baseline,
            "current": current_value,
            "change": round(change, 4),
            "regressed": regressed,
            "threshold": self.baseline_threshold,
            "message": (
                f"REGRESSION: {metric_name} dropped by {change:.4f}"
                if regressed
                else f"{metric_name} within acceptable range"
            ),
        }

    def run_suite(
        self, metrics: dict[str, float]
    ) -> dict[str, dict[str, Any]]:
        results = {}
        for name, value in metrics.items():
            results[name] = self.check_regression(name, value)
        return results


# =============================================================================
# Production Monitor
# =============================================================================


class ProductionMonitor:
    """Monitor model performance in production."""

    def __init__(self, window_size: int = 1000) -> None:
        self.window_size = window_size
        self._predictions: list[ModelPrediction] = []
        self._alerts: list[dict[str, Any]] = []

    def log_prediction(self, prediction: ModelPrediction) -> None:
        self._predictions.append(prediction)
        if len(self._predictions) > self.window_size:
            self._predictions = self._predictions[-self.window_size:]

    def get_metrics(self) -> dict[str, float]:
        if not self._predictions:
            return {}

        confidences = [p.confidence for p in self._predictions]
        correct = [
            p.prediction == p.ground_truth
            for p in self._predictions
            if p.ground_truth is not None
        ]

        metrics = {
            "avg_confidence": float(np.mean(confidences)),
            "std_confidence": float(np.std(confidences)),
            "min_confidence": float(np.min(confidences)),
            "max_confidence": float(np.max(confidences)),
            "prediction_count": len(self._predictions),
        }

        if correct:
            metrics["accuracy"] = float(np.mean([1.0 if c else 0.0 for c in correct]))
            metrics["ece"] = CalibrationMetrics.expected_calibration_error(
                confidences[: len(correct)], correct
            )

        return metrics

    def check_alerts(self) -> list[dict[str, Any]]:
        metrics = self.get_metrics()
        alerts = []

        if metrics.get("avg_confidence", 1.0) < 0.5:
            alerts.append({
                "type": "low_confidence",
                "message": f"Average confidence dropped to {metrics['avg_confidence']:.4f}",
                "severity": "high",
            })

        if metrics.get("std_confidence", 0.0) > 0.3:
            alerts.append({
                "type": "high_variance",
                "message": f"Confidence variance is high: {metrics['std_confidence']:.4f}",
                "severity": "medium",
            })

        self._alerts.extend(alerts)
        return alerts

    def get_alert_history(self) -> list[dict[str, Any]]:
        return self._alerts.copy()


# =============================================================================
# Evaluation Runner
# =============================================================================


class EvaluationRunner:
    """Run comprehensive model evaluation."""

    def __init__(self, model_name: str = "default") -> None:
        self.model_name = model_name
        self.classification_metrics = ClassificationMetrics()
        self.calibration_metrics = CalibrationMetrics()
        self.regression_tester = RegressionTester()
        self.monitor = ProductionMonitor()

    def evaluate_classification(
        self,
        y_true: list[int],
        y_pred: list[int],
        confidences: list[float] | None = None,
    ) -> EvaluationReport:
        start_time = time.time()

        metrics = [
            EvaluationResult(
                metric_name="accuracy",
                value=self.classification_metrics.accuracy(y_true, y_pred),
                sample_size=len(y_true),
            ),
            EvaluationResult(
                metric_name="precision_macro",
                value=self.classification_metrics.precision(y_true, y_pred, "macro"),
                sample_size=len(y_true),
            ),
            EvaluationResult(
                metric_name="recall_macro",
                value=self.classification_metrics.recall(y_true, y_pred, "macro"),
                sample_size=len(y_true),
            ),
            EvaluationResult(
                metric_name="f1_macro",
                value=self.classification_metrics.f1_score(y_true, y_pred, "macro"),
                sample_size=len(y_true),
            ),
        ]

        calibration_data = None
        if confidences:
            correct = [t == p for t, p in zip(y_true, y_pred)]
            ece = self.calibration_metrics.expected_calibration_error(confidences, correct)
            mce = self.calibration_metrics.maximum_calibration_error(confidences, correct)

            metrics.append(
                EvaluationResult(
                    metric_name="ece",
                    value=ece,
                    sample_size=len(confidences),
                )
            )
            metrics.append(
                EvaluationResult(
                    metric_name="mce",
                    value=mce,
                    sample_size=len(confidences),
                )
            )

            calibration_data = self.calibration_metrics.reliability_diagram(
                confidences, correct
            )

        summary = {m.metric_name: m.value for m in metrics}

        return EvaluationReport(
            model_name=self.model_name,
            metrics=metrics,
            summary=summary,
            calibration_data=calibration_data,
            duration_ms=(time.time() - start_time) * 1000,
        )

    def run_regression_test(
        self, current_metrics: dict[str, float]
    ) -> dict[str, Any]:
        return self.regression_tester.run_suite(current_metrics)

    def generate_report(
        self, predictions: list[ModelPrediction]
    ) -> dict[str, Any]:
        for pred in predictions:
            self.monitor.log_prediction(pred)

        metrics = self.monitor.get_metrics()
        alerts = self.monitor.check_alerts()

        return {
            "model": self.model_name,
            "metrics": metrics,
            "alerts": alerts,
            "total_predictions": len(predictions),
        }
