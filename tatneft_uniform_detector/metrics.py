"""Classification metrics, bootstrap CIs, and visualization utilities."""

from collections.abc import Callable

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from tatneft_uniform_detector.constants import (
    ClassificationConstants,
    MetricsConstants,
)


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstraps: int = MetricsConstants.DEFAULT_BOOTSTRAPS.value,
    confidence_level: float = MetricsConstants.DEFAULT_CONFIDENCE_LEVEL.value,
    random_state: int = MetricsConstants.DEFAULT_RANDOM_STATE.value,
) -> tuple[float, float]:
    """Compute a percentile bootstrap confidence interval for a metric."""
    rng = np.random.default_rng(random_state)
    labels = np.asarray(y_true)
    predictions = np.asarray(y_pred)
    num_samples = len(labels)
    if num_samples == 0:
        return float("nan"), float("nan")

    scores: list[float] = []
    for _ in range(n_bootstraps):
        indices = rng.integers(0, num_samples, size=num_samples)
        try:
            score = float(metric_fn(labels[indices], predictions[indices]))
        except ValueError:
            continue
        if not np.isnan(score):
            scores.append(score)

    if not scores:
        return float("nan"), float("nan")

    alpha = 1.0 - confidence_level
    lower = float(np.percentile(scores, 100.0 * alpha / 2.0))
    upper = float(np.percentile(scores, 100.0 * (1.0 - alpha / 2.0)))
    return lower, upper


def _class_metric_fn(
    metric: Callable[..., np.ndarray],
    class_index: int,
) -> Callable[[np.ndarray, np.ndarray], float]:
    """Build a single-class metric wrapper compatible with bootstrap_ci."""

    def wrapper(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(
            metric(
                y_true,
                y_pred,
                labels=[class_index],
                average=None,
                zero_division=0,
            )[0]
        )

    return wrapper


def compute_classification_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float = MetricsConstants.DEFAULT_THRESHOLD.value,
    with_ci: bool = False,
    n_bootstraps: int = MetricsConstants.DEFAULT_BOOTSTRAPS.value,
    random_state: int = MetricsConstants.DEFAULT_RANDOM_STATE.value,
    class_names: tuple[str, str] = ClassificationConstants.CLASS_NAMES.value,
) -> dict[str, float]:
    """Compute binary classification metrics and optional bootstrap CIs."""
    y_true = np.asarray(labels, dtype=int)
    y_probs = np.asarray(probs, dtype=float)
    y_pred = (y_probs >= threshold).astype(int)

    precision = precision_score(
        y_true,
        y_pred,
        labels=[0, 1],
        average=None,
        zero_division=0,
    )
    recall = recall_score(
        y_true,
        y_pred,
        labels=[0, 1],
        average=None,
        zero_division=0,
    )
    f1_per_class = f1_score(
        y_true,
        y_pred,
        labels=[0, 1],
        average=None,
        zero_division=0,
    )
    roc_auc = (
        float(roc_auc_score(y_true, y_probs))
        if len(np.unique(y_true)) > 1
        else float("nan")
    )

    neg_name, pos_name = class_names
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        f"{neg_name}/precision": float(precision[0]),
        f"{pos_name}/precision": float(precision[1]),
        f"{neg_name}/recall": float(recall[0]),
        f"{pos_name}/recall": float(recall[1]),
        f"{neg_name}/f1": float(f1_per_class[0]),
        f"{pos_name}/f1": float(f1_per_class[1]),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": roc_auc,
    }

    if not with_ci:
        return metrics

    acc_low, acc_high = bootstrap_ci(
        y_true,
        y_pred,
        accuracy_score,
        n_bootstraps=n_bootstraps,
        random_state=random_state,
    )
    metrics["accuracy_ci_lower"] = acc_low
    metrics["accuracy_ci_upper"] = acc_high

    for class_idx, class_name in enumerate(class_names):
        prec_low, prec_high = bootstrap_ci(
            y_true,
            y_pred,
            _class_metric_fn(precision_score, class_idx),
            n_bootstraps=n_bootstraps,
            random_state=random_state,
        )
        rec_low, rec_high = bootstrap_ci(
            y_true,
            y_pred,
            _class_metric_fn(recall_score, class_idx),
            n_bootstraps=n_bootstraps,
            random_state=random_state,
        )
        f1_low, f1_high = bootstrap_ci(
            y_true,
            y_pred,
            _class_metric_fn(f1_score, class_idx),
            n_bootstraps=n_bootstraps,
            random_state=random_state,
        )
        metrics[f"{class_name}/precision_ci_lower"] = prec_low
        metrics[f"{class_name}/precision_ci_upper"] = prec_high
        metrics[f"{class_name}/recall_ci_lower"] = rec_low
        metrics[f"{class_name}/recall_ci_upper"] = rec_high
        metrics[f"{class_name}/f1_ci_lower"] = f1_low
        metrics[f"{class_name}/f1_ci_upper"] = f1_high

    f1_macro_low, f1_macro_high = bootstrap_ci(
        y_true,
        y_pred,
        lambda tr, pr: f1_score(tr, pr, average="macro", zero_division=0),
        n_bootstraps=n_bootstraps,
        random_state=random_state,
    )
    metrics["f1_macro_ci_lower"] = f1_macro_low
    metrics["f1_macro_ci_upper"] = f1_macro_high

    roc_low, roc_high = bootstrap_ci(
        y_true,
        y_probs,
        roc_auc_score,
        n_bootstraps=n_bootstraps,
        random_state=random_state,
    )
    metrics["roc_auc_ci_lower"] = roc_low
    metrics["roc_auc_ci_upper"] = roc_high

    return metrics


def _draw_confusion_matrix(
    figure: Figure,
    axis,
    matrix: np.ndarray,
    title: str,
    class_names: tuple[str, str],
    fmt: str,
) -> None:
    """Render a confusion matrix subplot with readable cell annotations."""
    image = axis.imshow(matrix)
    axis.set_title(title)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_xticks([0, 1])
    axis.set_yticks([0, 1])
    axis.set_xticklabels(class_names)
    axis.set_yticklabels(class_names)

    max_value = float(matrix.max()) if matrix.size > 0 else 1.0
    threshold = max_value * 0.6
    for i in range(2):
        for j in range(2):
            value = matrix[i, j]
            text_color = "white" if value < threshold else "black"
            axis.text(
                j,
                i,
                format(value, fmt),
                ha="center",
                va="center",
                color=text_color,
            )
    figure.colorbar(image, ax=axis)


def plot_classification_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray | None = None,
    class_names: tuple[str, str] = ClassificationConstants.CLASS_NAMES.value,
    title_prefix: str = "",
) -> Figure:
    """Create a 2x2 summary figure of binary classification diagnostics."""
    y_true = np.asarray(labels, dtype=int)
    y_pred = np.asarray(preds, dtype=int)

    figure = Figure(figsize=(14, 11))
    axes = figure.subplots(2, 2)

    cm_raw = confusion_matrix(y_true, y_pred, labels=[0, 1])
    _draw_confusion_matrix(
        figure=figure,
        axis=axes[0, 0],
        matrix=cm_raw,
        title="Confusion Matrix",
        class_names=class_names,
        fmt="d",
    )

    cm_norm = confusion_matrix(y_true, y_pred, labels=[0, 1], normalize="true")
    _draw_confusion_matrix(
        figure=figure,
        axis=axes[0, 1],
        matrix=cm_norm,
        title="Normalized Confusion Matrix",
        class_names=class_names,
        fmt=".2%",
    )

    has_both_classes = len(np.unique(y_true)) > 1
    roc_axis = axes[1, 0]
    if probs is not None and has_both_classes:
        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_auc_value = auc(fpr, tpr)
        roc_axis.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc_value:.4f}")
        roc_axis.plot([0, 1], [0, 1], linestyle="--", label="Random")
        roc_axis.set_xlabel("False Positive Rate")
        roc_axis.set_ylabel("True Positive Rate")
        roc_axis.legend(loc="lower right")
    else:
        roc_axis.text(
            0.5,
            0.5,
            "ROC curve requires both classes and probabilities",
            ha="center",
            va="center",
        )
    roc_axis.set_title("ROC Curve")

    pr_axis = axes[1, 1]
    if probs is not None and has_both_classes:
        precision, recall, _ = precision_recall_curve(y_true, probs)
        ap_value = average_precision_score(y_true, probs)
        pr_axis.plot(recall, precision, label=f"AP = {ap_value:.4f}")
        pr_axis.set_xlabel("Recall")
        pr_axis.set_ylabel("Precision")
        pr_axis.legend(loc="lower left")
    else:
        pr_axis.text(
            0.5,
            0.5,
            "PR curve requires both classes and probabilities",
            ha="center",
            va="center",
        )
    pr_axis.set_title("Precision-Recall Curve")

    if title_prefix:
        figure.suptitle(title_prefix, fontsize=14)
    figure.tight_layout()
    return figure


def plot_training_curves(history: dict[str, list[float]]) -> Figure:
    """Create a 1x3 figure of loss, macro-F1, and ROC-AUC curves."""
    figure = Figure(figsize=(18, 5))
    loss_axis, f1_axis, roc_axis = figure.subplots(1, 3)

    loss_keys = (
        ("train/loss", "Train Loss"),
        ("validation/combined_loss", "Val Combined Loss"),
        ("validation/grayscale/loss", "Val Grayscale Loss"),
        ("validation/color/loss", "Val Color Loss"),
    )
    for key, label in loss_keys:
        values = history.get(key, [])
        if values:
            epochs = list(range(1, len(values) + 1))
            loss_axis.plot(epochs, values, label=label)
    loss_axis.set_title("Loss")
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("BCE Loss")
    loss_axis.grid(True, alpha=0.3)
    loss_axis.legend()

    f1_keys = (
        ("validation/grayscale/f1_macro", "Val Grayscale F1-macro"),
        ("validation/color/f1_macro", "Val Color F1-macro"),
    )
    for key, label in f1_keys:
        values = history.get(key, [])
        if values:
            epochs = list(range(1, len(values) + 1))
            f1_axis.plot(epochs, values, label=label)
    f1_axis.set_title("Macro F1")
    f1_axis.set_xlabel("Epoch")
    f1_axis.set_ylabel("F1-macro")
    f1_axis.grid(True, alpha=0.3)
    f1_axis.legend()

    roc_keys = (
        ("validation/grayscale/roc_auc", "Val Grayscale ROC-AUC"),
        ("validation/color/roc_auc", "Val Color ROC-AUC"),
    )
    for key, label in roc_keys:
        values = history.get(key, [])
        if values:
            epochs = list(range(1, len(values) + 1))
            roc_axis.plot(epochs, values, label=label)
    roc_axis.set_title("ROC-AUC")
    roc_axis.set_xlabel("Epoch")
    roc_axis.set_ylabel("ROC-AUC")
    roc_axis.grid(True, alpha=0.3)
    roc_axis.legend()

    figure.tight_layout()
    return figure
