"""
Tests for Evaluation Framework
"""

import pytest
from evaluation_framework import (
    ClassificationMetrics,
    CalibrationMetrics,
    RegressionTester,
    ProductionMonitor,
    EvaluationRunner,
    ModelPrediction,
)


class TestClassificationMetrics:
    def test_precision(self):
        y_true = [0, 0, 1, 1, 2, 2]
        y_pred = [0, 1, 1, 1, 2, 0]
        p = ClassificationMetrics.precision(y_true, y_pred)
        assert 0.0 <= p <= 1.0

    def test_recall(self):
        y_true = [0, 0, 1, 1, 2, 2]
        y_pred = [0, 1, 1, 1, 2, 0]
        r = ClassificationMetrics.recall(y_true, y_pred)
        assert 0.0 <= r <= 1.0

    def test_f1_score(self):
        y_true = [0, 0, 1, 1, 2, 2]
        y_pred = [0, 1, 1, 1, 2, 0]
        f1 = ClassificationMetrics.f1_score(y_true, y_pred)
        assert 0.0 <= f1 <= 1.0

    def test_accuracy(self):
        y_true = [0, 0, 1, 1]
        y_pred = [0, 0, 1, 0]
        acc = ClassificationMetrics.accuracy(y_true, y_pred)
        assert acc == 0.75

    def test_confusion_matrix(self):
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 0]
        cm = ClassificationMetrics.confusion_matrix(y_true, y_pred)
        assert cm["0"]["0"] == 1
        assert cm["0"]["1"] == 1
        assert cm["1"]["0"] == 1
        assert cm["1"]["1"] == 1


class TestCalibrationMetrics:
    def test_ece(self):
        confidences = [0.9, 0.8, 0.7, 0.6, 0.5]
        correct = [True, True, True, False, False]
        ece = CalibrationMetrics.expected_calibration_error(confidences, correct)
        assert 0.0 <= ece <= 1.0

    def test_reliability_diagram(self):
        confidences = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
        correct = [True, True, True, False, False, False, False, False, False]
        diagram = CalibrationMetrics.reliability_diagram(confidences, correct)
        assert len(diagram) > 0
        assert all("mean_confidence" in d for d in diagram)


class TestRegressionTester:
    def test_no_regression(self):
        tester = RegressionTester(baseline_threshold=0.05)
        tester.set_baseline("accuracy", 0.95)
        result = tester.check_regression("accuracy", 0.94)
        assert not result["regressed"]

    def test_regression_detected(self):
        tester = RegressionTester(baseline_threshold=0.05)
        tester.set_baseline("accuracy", 0.95)
        result = tester.check_regression("accuracy", 0.85)
        assert result["regressed"]

    def test_run_suite(self):
        tester = RegressionTester(baseline_threshold=0.05)
        tester.set_baseline("f1", 0.90)
        tester.set_baseline("precision", 0.88)
        results = tester.run_suite({"f1": 0.89, "precision": 0.87})
        assert not results["f1"]["regressed"]
        assert not results["precision"]["regressed"]


class TestProductionMonitor:
    def test_log_and_metrics(self):
        monitor = ProductionMonitor()
        for i in range(100):
            monitor.log_prediction(
                ModelPrediction(
                    prediction=i % 2,
                    confidence=0.8 + (i % 10) * 0.02,
                    ground_truth=i % 2,
                )
            )
        metrics = monitor.get_metrics()
        assert metrics["prediction_count"] == 100
        assert "accuracy" in metrics

    def test_alerts(self):
        monitor = ProductionMonitor()
        for _ in range(10):
            monitor.log_prediction(
                ModelPrediction(prediction=0, confidence=0.3, ground_truth=0)
            )
        alerts = monitor.check_alerts()
        assert len(alerts) > 0


class TestEvaluationRunner:
    def test_evaluate_classification(self):
        runner = EvaluationRunner("test_model")
        y_true = [0, 0, 1, 1, 2, 2]
        y_pred = [0, 1, 1, 1, 2, 0]
        confidences = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]

        report = runner.evaluate_classification(y_true, y_pred, confidences)
        assert report.model_name == "test_model"
        assert len(report.metrics) > 0
        assert "accuracy" in report.summary
