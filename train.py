"""
train.py
────────
RUN THIS FILE FIRST before launching the app.

It will:
  1. Load the IBM HR dataset
  2. Preprocess the data
  3. Train Logistic Regression & Random Forest
  4. Print evaluation metrics
  5. Save all models to the  models/  folder

Usage:
  python train.py
"""

import os
import joblib
import pandas as pd

from data_preprocessing import load_data, preprocess_data
from model_training     import train_logistic_regression, train_random_forest
from model_evaluation   import evaluate_model


DATASET_PATH = "data/WA_Fn-UseC_-HR-Employee-Attrition.csv"
MODELS_DIR   = "models"


def main():
    print("=" * 55)
    print("   Employee Attrition Prediction — Training Script")
    print("=" * 55)

    # ── Step 1 · Load ─────────────────────────────────────────
    print("\n[1/5]  Loading dataset ...")
    if not os.path.exists(DATASET_PATH):
        print(f"\n  ERROR: Dataset not found at '{DATASET_PATH}'")
        print("  Please download it from Kaggle and place it there.")
        print("  URL: https://www.kaggle.com/datasets/pavansubhasht/"
              "ibm-hr-analytics-attrition-dataset")
        return
    df = load_data(DATASET_PATH)

    # ── Step 2 · Preprocess ───────────────────────────────────
    print("\n[2/5]  Preprocessing data ...")
    (X_train, X_test,
     y_train, y_test,
     scaler, label_encoders, feature_names) = preprocess_data(df)

    # ── Step 3 · Train ────────────────────────────────────────
    print("\n[3/5]  Training models ...")
    lr_model = train_logistic_regression(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)

    # ── Step 4 · Evaluate ─────────────────────────────────────
    print("\n[4/5]  Evaluating models ...")
    evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    evaluate_model(rf_model, X_test, y_test, "Random Forest")

    # ── Step 5 · Save everything ──────────────────────────────
    print("\n[5/5]  Saving models ...")
    os.makedirs(MODELS_DIR, exist_ok=True)

    joblib.dump(lr_model,       f"{MODELS_DIR}/logistic_regression.pkl")
    joblib.dump(rf_model,       f"{MODELS_DIR}/random_forest.pkl")
    joblib.dump(scaler,         f"{MODELS_DIR}/scaler.pkl")
    joblib.dump(label_encoders, f"{MODELS_DIR}/label_encoders.pkl")
    joblib.dump(feature_names,  f"{MODELS_DIR}/feature_names.pkl")

    # Also save test set so the app can load it for charts
    X_test.to_csv(f"{MODELS_DIR}/X_test.csv", index=False)
    y_test.to_csv(f"{MODELS_DIR}/y_test.csv", index=False)

    print(f"\n  All files saved to '{MODELS_DIR}/'")
    print("\n" + "=" * 55)
    print("  SUCCESS!  Now run:  streamlit run app.py")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
