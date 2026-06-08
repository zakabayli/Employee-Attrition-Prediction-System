"""
model_training.py
─────────────────
Trains and saves two ML classifiers:
  • Logistic Regression  (classic linear model – good baseline)
  • Random Forest        (ensemble of decision trees – usually stronger)
"""

import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# ── Train ──────────────────────────────────────────────────────────────────────

def train_logistic_regression(X_train, y_train) -> LogisticRegression:
    """
    Train a Logistic Regression classifier.

    max_iter=1000 → give the solver enough steps to converge
    random_state=42 → reproducible results
    """
    print("  Training Logistic Regression ...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    print("  Done.")
    return model


def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    """
    Train a Random Forest classifier.

    n_estimators=100  → build 100 decision trees
    random_state=42   → reproducible results
    class_weight='balanced' → compensates for the imbalanced dataset
                              (~84% Stay vs ~16% Leave)
    """
    print("  Training Random Forest ...")
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight='balanced',   # important! handles imbalance
    )
    model.fit(X_train, y_train)
    print("  Done.")
    return model


# ── Save / Load ────────────────────────────────────────────────────────────────

def save_model(model, path: str) -> None:
    """Persist a trained model to disk using joblib."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"  Saved: {path}")


def load_model(path: str):
    """Load a previously saved model from disk."""
    return joblib.load(path)
