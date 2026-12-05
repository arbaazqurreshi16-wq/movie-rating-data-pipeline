from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_FILE = BASE_DIR / "models" / "high_rated_model.joblib"


def predict_movie(popularity: float, vote_count: int, original_language: str = "en") -> dict:
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Trained model not found at {MODEL_FILE}. Run src/train.py first.")

    model = joblib.load(MODEL_FILE)

    sample = pd.DataFrame(
        [
            {
                "popularity": popularity,
                "vote_count": vote_count,
                "original_language": original_language.strip().lower(),
            }
        ]
    )

    pred_class = int(model.predict(sample)[0])
    probabilities = model.predict_proba(sample)[0]
    confidence = float(probabilities[pred_class])

    return {
        "high_rated_prediction": pred_class,
        "label": "High Rated (>= 7.0)" if pred_class == 1 else "Not High Rated (< 7.0)",
        "confidence": round(confidence, 4),
    }


def main() -> None:
    examples = [
        {"popularity": 5.0, "vote_count": 50, "original_language": "en"},
        {"popularity": 45.0, "vote_count": 3500, "original_language": "en"},
    ]

    for idx, movie in enumerate(examples, start=1):
        result = predict_movie(**movie)
        print(f"Example {idx} {movie} -> {result}")


if __name__ == "__main__":
    main()