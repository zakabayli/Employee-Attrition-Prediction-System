"""
model_evaluation.py
───────────────────
Functions that measure how well a trained model performs:
  • evaluate_model()        – returns a dict of key metrics
  • plot_confusion_matrix() – heatmap of correct/wrong predictions
  • plot_roc_curves()       – ROC curve for both models on one chart
  • plot_feature_importance()
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    classification_report,
)


def evaluate_model(model, X_test, y_test, model_name: str = "Model") -> dict:
    """
    Compute the five most important classification metrics.

    Metric glossary
    ───────────────
    Accuracy  – % of all predictions that were correct
    Precision – of everyone we predicted would LEAVE, how many actually left?
    Recall    – of everyone who actually LEFT, how many did we correctly flag?
    F1 Score  – harmonic mean of precision & recall (good for imbalanced data)
    ROC AUC   – overall ability to separate the two classes (0.5=random, 1=perfect)
    """
    y_pred       = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]  # probability of "Leave"

    metrics = {
        "Model"     : model_name,
        "Accuracy"  : accuracy_score(y_test, y_pred),
        "Precision" : precision_score(y_test, y_pred, zero_division=0),
        "Recall"    : recall_score(y_test, y_pred, zero_division=0),
        "F1 Score"  : f1_score(y_test, y_pred, zero_division=0),
        "ROC AUC"   : roc_auc_score(y_test, y_pred_proba),
    }

    print(f"\n  ── {model_name} ──")
    for k, v in metrics.items():
        if k != "Model":
            print(f"    {k:<12}: {v:.4f}")

    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Stay", "Leave"]))

    return metrics, y_pred, y_pred_proba


def plot_confusion_matrix(y_test, y_pred, model_name: str, color: str = "Blues"):
    """
    Return a matplotlib Figure showing the confusion matrix.

    Rows = actual label,  Columns = predicted label
    ┌──────────────────────────────────────────┐
    │              │  Predicted Stay │ Predicted Leave │
    │ Actual Stay  │  True Negative  │  False Positive │
    │ Actual Leave │  False Negative │  True Positive  │
    └──────────────────────────────────────────┘
    """
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap=color, ax=ax,
        xticklabels=["Stay", "Leave"],
        yticklabels=["Stay", "Leave"],
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14, fontweight="bold")
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    return fig


def plot_roc_curves(y_test, lr_proba, rf_proba):
    """
    Return a Figure with ROC curves for both models overlaid.

    The diagonal dashed line = a random / coin-flip classifier.
    A good model curves toward the top-left corner.
    """
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_proba)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)

    auc_lr = roc_auc_score(y_test, lr_proba)
    auc_rf = roc_auc_score(y_test, rf_proba)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr_lr, tpr_lr, lw=2,
            label=f"Logistic Regression  (AUC = {auc_lr:.3f})", color="#3498db")
    ax.plot(fpr_rf, tpr_rf, lw=2,
            label=f"Random Forest        (AUC = {auc_rf:.3f})", color="#2ecc71")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Classifier  (AUC = 0.500)")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return fig


def plot_feature_importance(rf_model, feature_names: list, top_n: int = 15):
    """
    Return a Figure with a horizontal bar chart of Random Forest feature importances.
    """
    importances = rf_model.feature_importances_
    idx = np.argsort(importances)[::-1][:top_n]

    top_feat = [feature_names[i] for i in idx][::-1]
    top_vals = importances[idx][::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(top_feat, top_vals, color="#3498db", edgecolor="white")
    ax.set_xlabel("Importance Score")
    ax.set_title(f"Top {top_n} Feature Importances — Random Forest",
                 fontsize=14, fontweight="bold")
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    plt.tight_layout()
    return fig
