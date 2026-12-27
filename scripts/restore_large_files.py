"""Restore compressed/split repository artifacts byte-for-byte (standard library only)."""
import gzip
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / "scripts/large_files_manifest.json").read_text())
for name, info in manifest.items():
    target = ROOT / name
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == info["sha256"]:
        print("Already verified:", name)
        continue
    temp = target.with_suffix(target.suffix + ".restore-tmp")
    with temp.open("wb") as dst:
        for part in info["parts"]:
            with (gzip.open(ROOT / part, "rb") if info["method"] == "gzip" else (ROOT / part).open("rb")) as src:
                shutil.copyfileobj(src, dst)
    if hashlib.sha256(temp.read_bytes()).hexdigest() != info["sha256"]:
        temp.unlink()
        raise RuntimeError(f"Checksum mismatch for {name}")
    temp.replace(target)
    print("Restored and verified:", name)
