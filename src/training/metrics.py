"""
Evaluation metrics for anomaly detection.

Implements the metrics used in the QUPID paper:
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC, MCC, G-Mean

Author: Yash Sharma
Email: connect@yashsharma.ai
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    matthews_corrcoef,
    confusion_matrix,
)


@dataclass
class MetricsResult:
    """Container for evaluation metrics."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    mcc: float
    g_mean: float
    confusion_matrix: Optional[np.ndarray] = None

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "roc_auc": self.roc_auc,
            "mcc": self.mcc,
            "g_mean": self.g_mean,
        }

    def __str__(self) -> str:
        """String representation."""
        lines = [
            f"Accuracy:  {self.accuracy:.4f}",
            f"Precision: {self.precision:.4f}",
            f"Recall:    {self.recall:.4f}",
            f"F1-Score:  {self.f1_score:.4f}",
            f"ROC-AUC:   {self.roc_auc:.4f}",
            f"MCC:       {self.mcc:.4f}",
            f"G-Mean:    {self.g_mean:.4f}",
        ]
        return "\n".join(lines)


def compute_g_mean(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Geometric Mean of class-wise sensitivities.

    G-Mean = sqrt(prod(recall_i)) for all classes i.

    This metric is useful for imbalanced datasets as it
    considers performance on all classes equally.

    Args:
        y_true: True labels
        y_pred: Predicted labels

    Returns:
        G-Mean score
    """
    cm = confusion_matrix(y_true, y_pred)
    n_classes = cm.shape[0]

    # Compute per-class recall (sensitivity)
    recalls = []
    for i in range(n_classes):
        total = cm[i].sum()
        if total > 0:
            recalls.append(cm[i, i] / total)

    if len(recalls) == 0:
        return 0.0

    # Geometric mean
    return np.prod(recalls) ** (1.0 / len(recalls))


def compute_metrics(
    y_true: Union[np.ndarray, List],
    y_pred: Union[np.ndarray, List],
    y_proba: Optional[Union[np.ndarray, List]] = None,
    average: str = "weighted",
) -> MetricsResult:
    """Compute comprehensive evaluation metrics.

    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (optional, for ROC-AUC)
        average: Averaging method for multi-class metrics

    Returns:
        MetricsResult with all metrics
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Basic metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average=average, zero_division=0)
    rec = recall_score(y_true, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0)

    # MCC
    mcc = matthews_corrcoef(y_true, y_pred)

    # G-Mean
    g_mean = compute_g_mean(y_true, y_pred)

    # ROC-AUC (requires probabilities)
    if y_proba is not None:
        y_proba = np.array(y_proba)
        n_classes = y_proba.shape[1] if len(y_proba.shape) > 1 else 2

        if n_classes == 2:
            roc = roc_auc_score(y_true, y_proba[:, 1])
        else:
            try:
                roc = roc_auc_score(y_true, y_proba, multi_class="ovr", average=average)
            except ValueError:
                # Fall back if not all classes present
                roc = 0.0
    else:
        roc = 0.0

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    return MetricsResult(
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1_score=f1,
        roc_auc=roc,
        mcc=mcc,
        g_mean=g_mean,
        confusion_matrix=cm,
    )


@dataclass
class MetricsTracker:
    """Track metrics over training epochs."""

    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    train_metrics: List[MetricsResult] = field(default_factory=list)
    val_metrics: List[MetricsResult] = field(default_factory=list)
    best_val_metric: float = 0.0
    best_epoch: int = 0
    metric_name: str = "accuracy"

    def update(
        self,
        train_loss: float,
        val_loss: Optional[float] = None,
        train_metrics: Optional[MetricsResult] = None,
        val_metrics: Optional[MetricsResult] = None,
    ) -> bool:
        """Update tracker with new epoch results.

        Args:
            train_loss: Training loss
            val_loss: Validation loss
            train_metrics: Training metrics
            val_metrics: Validation metrics

        Returns:
            True if this is the best epoch so far
        """
        self.train_loss.append(train_loss)

        if val_loss is not None:
            self.val_loss.append(val_loss)

        if train_metrics is not None:
            self.train_metrics.append(train_metrics)

        if val_metrics is not None:
            self.val_metrics.append(val_metrics)

            # Check if best
            current_metric = getattr(val_metrics, self.metric_name)
            if current_metric > self.best_val_metric:
                self.best_val_metric = current_metric
                self.best_epoch = len(self.val_metrics) - 1
                return True

        return False

    def get_best_metrics(self) -> Optional[MetricsResult]:
        """Get metrics from best epoch."""
        if self.val_metrics and self.best_epoch < len(self.val_metrics):
            return self.val_metrics[self.best_epoch]
        return None

    def summary(self) -> str:
        """Get summary string."""
        lines = [
            f"Best Epoch: {self.best_epoch + 1}",
            f"Best {self.metric_name}: {self.best_val_metric:.4f}",
        ]

        best_metrics = self.get_best_metrics()
        if best_metrics:
            lines.append("\nBest Epoch Metrics:")
            lines.append(str(best_metrics))

        return "\n".join(lines)
