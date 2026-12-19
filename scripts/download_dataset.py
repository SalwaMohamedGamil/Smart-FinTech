
from pathlib import Path
import shutil
import kagglehub

# 1. Identify the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 2. Define the raw data destination
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# 3. Kaggle dataset information
DATASET_NAME = "laotse/credit-risk-dataset"
CSV_FILENAME = "credit_risk_dataset.csv"


def download_dataset():

    print("Starting Credit Risk Dataset download...")

    # Create data/raw if it does not exist
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    destination_file = RAW_DATA_DIR / CSV_FILENAME

    # Skip download if the CSV already exists
    if destination_file.exists() and destination_file.stat().st_size > 0:
        print(f"Dataset already exists: {destination_file}")
        print("Download skipped.")
        return

    try:
        # 4. Download dataset using KaggleHub
        downloaded_path = kagglehub.dataset_download(
            DATASET_NAME
        )

        print(f"Dataset downloaded to: {downloaded_path}")

        # 5. Find the CSV file
        downloaded_dir = Path(downloaded_path)

        csv_files = list(downloaded_dir.rglob(CSV_FILENAME))

        if not csv_files:
            raise FileNotFoundError(
                f"{CSV_FILENAME} was not found in downloaded dataset."
            )

        # 6. Copy CSV into data/raw
        shutil.copy2(csv_files[0], destination_file)

        print("Dataset copied successfully!")
        print(f"Destination: {destination_file}")

        # 7. Verify the downloaded file
        print(f"File size: {destination_file.stat().st_size:,} bytes")

    except Exception as error:
        print(f"Dataset download failed: {error}")
        raise


if __name__ == "__main__":
    download_dataset()
