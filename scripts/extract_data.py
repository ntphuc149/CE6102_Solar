"""Verify and extract the four dataset archives.

    python scripts/extract_data.py --archives DIR --out data      # DIR holds the four zip files below
    DATA_REPO=<user>/<dataset repo> HF_TOKEN=... python scripts/extract_data.py --out data   # or download them from Hugging Face

Archives: 9_16_train_set.zip, 9_30_test_set.zip, evaluation_kit.zip, SolarDefectDataset_supplement.zip.
Result layout under --out:
    train/{EO,IR}/{image,label}/train_NNNN.{jpg,json}
    test/{EO,IR}/image/test_NNN.jpg
    evaluation_kit/author-kit_1012/...
    supplement/...   (train_groups.csv)
"""
import argparse
import hashlib
import os
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF_REPO = os.environ.get("DATA_REPO", "")   # private Hugging Face dataset repo holding the archives (optional)
BIG = [("9_16_train_set.zip", "train"), ("9_30_test_set.zip", "test")]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# SHA-256 of the original train / test archives
EXPECTED = {"9_16_train_set.zip": "fbeb9e51f1b3eae1bae88220a0029f04d6eca92f72f22398ff87ce3fd679fb58",
            "9_30_test_set.zip": "b70a46329114cdf4c06b5714a8ee1f9cde1d9aa202ce03c301de958fa028df4a"}


def get_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:  # Kaggle Secrets
        from kaggle_secrets import UserSecretsClient
    except ImportError:
        return None  # fall back to cached `hf auth login`
    for label in ("HF_TOKEN",):
        try:
            return UserSecretsClient().get_secret(label)
        except Exception:
            continue
    return None


def extract_into(zip_path: Path, target: Path, flatten_to: str | None = None) -> None:
    """Extract zip into target; if flatten_to is set, strip wrapper folders
    (e.g. 9_16_train_set/9_16_train_set/train/...) so that `flatten_to` becomes the root."""
    tmp = target.parent / (target.name + "_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)
    src = next(tmp.rglob(flatten_to)) if flatten_to else tmp
    shutil.rmtree(target, ignore_errors=True)
    shutil.move(str(src), str(target))
    shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data"))
    ap.add_argument("--archives", help="folder holding the four zip files (otherwise they are downloaded from $DATA_REPO)")
    ap.add_argument("--keep-zips", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.archives and not HF_REPO:
        raise SystemExit("give --archives DIR, or set DATA_REPO (and HF_TOKEN) to download the archives")
    token = None if args.archives else get_token()

    def fetch(name: str) -> Path:
        if args.archives:
            return Path(args.archives) / name
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(HF_REPO, name, repo_type="dataset", token=token, local_dir=str(out / "_download")))

    for name, folder in BIG:
        local = fetch(name)
        got = sha256(local)
        if got != EXPECTED[name]:
            raise RuntimeError(f"checksum mismatch for {name}: {got} != {EXPECTED[name]}")
        extract_into(local, out / folder, flatten_to=folder)
        print(f"extracted {folder}/")
    extract_into(fetch("evaluation_kit.zip"), out / "evaluation_kit")
    extract_into(fetch("SolarDefectDataset_supplement.zip"), out / "supplement", flatten_to="SolarDefectDataset_supplement")
    if not args.keep_zips:
        shutil.rmtree(out / "_download", ignore_errors=True)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
