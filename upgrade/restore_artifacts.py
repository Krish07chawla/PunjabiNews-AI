"""Restore the two larger artifacts stored as lossless gzip files in GitHub."""
from pathlib import Path
import gzip
import shutil

root = Path(__file__).resolve().parents[1]
for relative in ("dataset/expanded.csv", "models/random-forest.joblib"):
    target = root / relative
    archive = target.with_suffix(target.suffix + ".gz")
    if target.exists():
        print(f"Already available: {relative}")
    elif archive.exists():
        with gzip.open(archive, "rb") as source, target.open("wb") as destination:
            shutil.copyfileobj(source, destination)
        print(f"Restored: {relative}")
    else:
        raise FileNotFoundError(archive)
