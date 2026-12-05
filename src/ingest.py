from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

def inspect_csv(file_path: Path) -> None:
    print("=" * 60)
    print(f"File: {file_path.name}")
    df = pd.read_csv(file_path)
    print(f"Rows: {len(df)} | Columns: {len(df.columns)}")
    print("Columns:", list(df.columns))
    print("\nMissing values per column:")
    print(df.isnull().sum())
    print("\nFirst 3 rows:")
    print(df.head(3))

def main() -> None:
    # Update this path if your raw folder is directly under the project root:
    # e.g. BASE_DIR / "raw"
    target_dir = BASE_DIR / "raw" if (BASE_DIR / "raw").exists() else RAW_DIR
    csv_files = list(target_dir.glob("*.csv"))

    if not csv_files:
        print(f"No CSV files found in {target_dir}")
        return

    for csv_file in csv_files:
        inspect_csv(csv_file)

if __name__ == "__main__":
    main()