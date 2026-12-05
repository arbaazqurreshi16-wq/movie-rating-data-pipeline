from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import ingest, train, transform


def main() -> None:
    print("=== STEP 1: INGEST ===")
    ingest.main()

    print("\n=== STEP 2: TRANSFORM ===")
    transform.main()

    print("\n=== STEP 3: TRAIN ===")
    train.main()

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()