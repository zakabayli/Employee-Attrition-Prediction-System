"""
data_preprocessing.py
─────────────────────
Handles loading and preparing the IBM HR Analytics dataset
for machine learning.

Steps:
  1. Load CSV
  2. Drop irrelevant columns
  3. Encode target (Attrition: Yes→1, No→0)
  4. Encode all text columns with LabelEncoder
  5. Split into train / test  (80 / 20)
  6. Scale with StandardScaler
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split


# ── Public API ────────────────────────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load the IBM HR Analytics dataset.

    Parameters
    ----------
    filepath : str
        Path to the CSV file, e.g. 'data/WA_Fn-UseC_-HR-Employee-Attrition.csv'

    Returns
    -------
    pandas DataFrame with the raw data (all original columns).
    """
    df = pd.read_csv(filepath)
    print(f"  Data loaded: {df.shape[0]} employees, {df.shape[1]} columns")
    return df


def preprocess_data(df: pd.DataFrame):
    """
    Full preprocessing pipeline.

    Returns
    -------
    X_train_scaled  : DataFrame  – scaled training features
    X_test_scaled   : DataFrame  – scaled test features
    y_train         : Series     – training labels (0/1)
    y_test          : Series     – test labels (0/1)
    scaler          : StandardScaler (fitted on train set)
    label_encoders  : dict  {column_name: LabelEncoder}
    feature_names   : list  – column names in the exact order used for training
    """
    df = df.copy()

    # ── 1. Remove columns that carry no useful information ─────────────────
    columns_to_drop = [
        'EmployeeCount',   # always 1
        'EmployeeNumber',  # just an ID
        'Over18',          # always 'Y'
        'StandardHours',   # always 80
    ]
    df.drop(columns=columns_to_drop, inplace=True)

    # ── 2. Encode the target variable ──────────────────────────────────────
    #   'Yes' (left)  → 1
    #   'No'  (stayed)→ 0
    df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})

    # ── 3. Encode all remaining text (categorical) columns ─────────────────
    #   LabelEncoder converts strings to integers, e.g.
    #   'Sales' → 2,  'Research & Development' → 1, 'Human Resources' → 0
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    label_encoders = {}

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le  # save so we can reuse it for predictions later

    # ── 4. Separate features (X) and target (y) ────────────────────────────
    X = df.drop('Attrition', axis=1)
    y = df['Attrition']
    feature_names = X.columns.tolist()   # remember the exact order!

    # ── 5. Train / test split  ─────────────────────────────────────────────
    #   stratify=y  → keeps the same ~16% attrition ratio in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # ── 6. Scale numerical features ────────────────────────────────────────
    #   StandardScaler: mean=0, std=1
    #   IMPORTANT: fit ONLY on train data, then transform both sets.
    #   Fitting on the test set would "leak" information.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Convert back to DataFrames so column names are preserved
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=feature_names)
    X_test_scaled  = pd.DataFrame(X_test_scaled,  columns=feature_names)

    print(f"  Train set: {X_train_scaled.shape}  |  Test set: {X_test_scaled.shape}")
    print(f"  Attrition rate in train: {y_train.mean():.1%}")
    print(f"  Attrition rate in test : {y_test.mean():.1%}")

    return (
        X_train_scaled, X_test_scaled,
        y_train, y_test,
        scaler, label_encoders, feature_names,
    )
