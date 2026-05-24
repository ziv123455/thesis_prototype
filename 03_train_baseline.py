from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score, confusion_matrix
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "features_numeric.csv"
OUT_MODEL = ROOT / "hook_model.joblib"

def main():
    df = pd.read_csv(DATA)

    df["title_text"] = df["title_text"].fillna("").astype(str)
    df["transcript_text"] = df["transcript_text"].fillna("").astype(str)

    y = df["label_above_avg"].astype(int).values

    drop_cols = {"id", "title_text", "transcript_text", "label_above_avg"}
    num_cols = [c for c in df.columns if c not in drop_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        df, y, test_size=0.2, random_state=42, stratify=y
    )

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

    clf = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",   # important for your 75/25 imbalance
        n_jobs=-1
    )

    pipe = Pipeline([
        ("pre", pre),
        ("clf", clf),
    ])

    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
    print("PR-AUC :", round(average_precision_score(y_test, proba), 4))
    print("Confusion matrix:\n", confusion_matrix(y_test, pred))
    print("\nClassification report:\n", classification_report(y_test, pred, digits=4))

    joblib.dump(pipe, OUT_MODEL)
    print(f"\n✅ Saved model to: {OUT_MODEL}")

if __name__ == "__main__":
    main()