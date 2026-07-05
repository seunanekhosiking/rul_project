import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rul_project.config import RAW_DATA_DIR, ensure_project_dirs


DATASET_URL = "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"


def extract_zip(zip_path: Path, target_dir: Path) -> None:
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(target_dir)


def flatten_cmapss_files() -> None:
    for nested_zip in RAW_DATA_DIR.rglob("*.zip"):
        if nested_zip == RAW_DATA_DIR / "CMAPSSData.zip":
            continue
        extract_zip(nested_zip, nested_zip.parent)

    for path in RAW_DATA_DIR.rglob("*.txt"):
        target = RAW_DATA_DIR / path.name
        if path != target and not target.exists():
            target.write_bytes(path.read_bytes())


def main() -> None:
    ensure_project_dirs()
    zip_path = RAW_DATA_DIR / "CMAPSSData.zip"

    if not zip_path.exists():
        print(f"Downloading CMAPSS dataset to {zip_path}")
        urllib.request.urlretrieve(DATASET_URL, zip_path)
    else:
        print(f"Using existing archive: {zip_path}")

    extract_zip(zip_path, RAW_DATA_DIR)
    flatten_cmapss_files()

    print(f"Dataset ready in {RAW_DATA_DIR}")


if __name__ == "__main__":
    main()
