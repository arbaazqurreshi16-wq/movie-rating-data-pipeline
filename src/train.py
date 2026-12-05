from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_FILE = BASE_DIR / "processed" / "movies_clean.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_FILE = MODEL_DIR / "high_rated_model.joblib"


def main() -> None:
    if not CLEAN_FILE.exists():
        print(f"Cleaned file not found: {CLEAN_FILE}. Run transform.py first.")
        return

    df = pd.read_csv(CLEAN_FILE)

    # Choose features (X) and target (y) without leaking 'rating'
    feature_cols = [c for c in ["popularity", "vote_count", "original_language"] if c in df.columns]
    if not feature_cols:
        raise ValueError(f"No usable feature columns found in {list(df.columns)}")

    X = df[feature_cols].copy()
    y = df["high_rated"].astype(int)

    numeric_cols = [c for c in ["popularity", "vote_count"] if c in X.columns]
    categorical_cols = [c for c in ["original_language"] if c in X.columns]

    # Preprocess numbers (scale) and text categories (one-hot encode)
    transformers = []
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    if categorical_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
        )

    preprocessor = ColumnTransformer(transformers=transformers)

    # Combine preprocessing + model into a single scikit-learn Pipeline
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    # Split 80% for training and 20% for testing on unseen movies
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"Test Accuracy: {accuracy:.2%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print(f"Saved trained model to: {MODEL_FILE}")


if __name__ == "__main__":
    main()