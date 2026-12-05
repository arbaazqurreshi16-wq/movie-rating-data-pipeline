from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "raw" / "movie_data.csv"
OUTPUT_DIR = BASE_DIR / "processed"
OUTPUT_FILE = OUTPUT_DIR / "movies_clean.csv"


def find_rating_column(df: pd.DataFrame) -> str | None:
    for candidate in ["rating", "vote_average", "score"]:
        if candidate in df.columns:
            return candidate
    return None


def transform_movies(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Standardize column names (lowercase, no extra spaces)
    df.columns = [col.strip().lower() for col in df.columns]

    rating_col = find_rating_column(df)
    if rating_col is None:
        raise ValueError(f"No rating column found. Available columns: {list(df.columns)}")

    # Normalize the rating column name to 'rating' so downstream steps stay consistent
    if rating_col != "rating":
        df["rating"] = df[rating_col]

    # Convert numeric columns safely
    for col in ["popularity", "vote_count", "rating"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows missing core training numbers
    required_cols = [c for c in ["popularity", "vote_count", "rating"] if c in df.columns]
    df = df.dropna(subset=required_cols)

    # Remove duplicate movies if 'id' exists, otherwise by 'title'
    if "id" in df.columns:
        df = df.drop_duplicates(subset=["id"])
    elif "title" in df.columns:
        df = df.drop_duplicates(subset=["title"])

    # Clean text column if present
    if "original_language" in df.columns:
        df["original_language"] = (
            df["original_language"].fillna("unknown").astype(str).str.strip().str.lower()
        )

    # Create a clear target label: 1 if rating >= 7.0, else 0
    df["high_rated"] = (df["rating"] >= 7.0).astype(int)

    desired_cols = [
        c
        for c in ["id", "title", "original_language", "popularity", "vote_count", "rating", "high_rated"]
        if c in df.columns
    ]
    return df[desired_cols].reset_index(drop=True)


def validate_cleaned_movies(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Data quality check failed: cleaned DataFrame is empty.")

    if "high_rated" not in df.columns:
        raise ValueError("Data quality check failed: missing 'high_rated' column.")

    invalid_targets = set(df["high_rated"].dropna().unique()) - {0, 1}
    if invalid_targets:
        raise ValueError(f"Data quality check failed: unexpected 'high_rated' values {invalid_targets}.")

    if "popularity" in df.columns and (df["popularity"] < 0).any():
        raise ValueError("Data quality check failed: negative values found in 'popularity'.")

    if "vote_count" in df.columns and (df["vote_count"] < 0).any():
        raise ValueError("Data quality check failed: negative values found in 'vote_count'.")


def main() -> None:
    if not INPUT_FILE.exists():
        print(f"Input file not found: {INPUT_FILE}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(INPUT_FILE)
    print("Raw columns:", [c.strip().lower() for c in raw_df.columns])

    clean_df = transform_movies(raw_df)
    validate_cleaned_movies(clean_df)
    clean_df.to_csv(OUTPUT_FILE, index=False)

    print("Data quality checks passed!")
    print(f"Raw rows:   {len(raw_df)}")
    print(f"Clean rows: {len(clean_df)}")
    print(f"Saved cleaned dataset to: {OUTPUT_FILE}")
    print("\nHigh-rated count (1 = rating >= 7.0, 0 = < 7.0):")
    print(clean_df["high_rated"].value_counts())
    print("\nFirst 5 cleaned rows:")
    print(clean_df.head(5))


if __name__ == "__main__":
    main()