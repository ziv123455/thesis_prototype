import numpy as np
import pandas as pd
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_recall_curve,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "features_numeric.csv"
OUT_MODEL = ROOT / "hook_model.joblib"
OUT_THR = ROOT / "decision_threshold.txt"

TARGET_PRECISION = 0.75  # <-- change to 0.80 if you want stricter winner flags

def build_pipeline(df):
    drop_cols = {"id", "title_text", "transcript_text", "label_above_avg"}
    num_cols = [c for c in df.columns if c not in drop_cols]

    pre = ColumnTransformer(
        transformers=[
            ("title", TfidfVectorizer(max_features=1500, ngram_range=(1,2), min_df=2), "title_text"),
            ("trans", TfidfVectorizer(max_features=2500, ngram_range=(1,2), min_df=2), "transcript_text"),
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), num_cols),
        ],
        remainder="drop"
    )

    # For high precision: remove class_weight to make it less “winner-happy”
    clf = LogisticRegression(max_iter=3000)

    return Pipeline([("pre", pre), ("clf", clf)])

def pick_threshold(y_true, proba, target_precision):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)

    best = None
    for p, r, t in zip(precision[:-1], recall[:-1], thresholds):
        if p >= target_precision:
            if best is None or r > best["recall"]:
                best = {"thr": float(t), "precision": float(p), "recall": float(r)}

    return best

def main():
    df = pd.read_csv(DATA)
    df["title_text"] = df["title_text"].fillna("").astype(str)
    df["transcript_text"] = df["transcript_text"].fillna("").astype(str)
    y = df["label_above_avg"].astype(int).values

    # Train/Val/Test split: 70/15/15 (stratified)
    X_train, X_temp, y_train, y_temp = train_test_split(
        df, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    pipe = build_pipeline(df)
    pipe.fit(X_train, y_train)

    # Choose threshold on VAL set to hit high precision
    val_proba = pipe.predict_proba(X_val)[:, 1]
    choice = pick_threshold(y_val, val_proba, TARGET_PRECISION)

    if choice is None:
        print(f"❌ Could not reach precision ≥ {TARGET_PRECISION:.2f} on validation.")
        print("Try lowering TARGET_PRECISION (e.g., 0.65) or redefining 'winner' to be stricter.")
        return

    thr = choice["thr"]
    print(f"✅ Selected threshold (VAL) for precision ≥ {TARGET_PRECISION:.2f}: {thr:.4f}")
    print(f"VAL precision: {choice['precision']:.4f} | VAL recall: {choice['recall']:.4f}")

    # Final evaluation on TEST set using that threshold
    test_proba = pipe.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= thr).astype(int)

    print("\n--- TEST SET RESULTS (using chosen threshold) ---")
    print("ROC-AUC:", round(roc_auc_score(y_test, test_proba), 4))
    print("PR-AUC :", round(average_precision_score(y_test, test_proba), 4))
    print("Confusion matrix:\n", confusion_matrix(y_test, test_pred))
    print("\nClassification report:\n", classification_report(y_test, test_pred, digits=4))

    # Save model + threshold for the real predictor script later
    joblib.dump(pipe, OUT_MODEL)
    OUT_THR.write_text(str(thr), encoding="utf-8")
    print(f"\n✅ Saved model to: {OUT_MODEL}")
    print(f"✅ Saved threshold to: {OUT_THR}")

if __name__ == "__main__":
    main()