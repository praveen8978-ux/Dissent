import shutil
import tarfile
import urllib.request

from dissent.config import DATA_DIR, SCIFACT_DIR

URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
NEEDED = ["corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl", "claims_test.jsonl"]


def main():
    if all((SCIFACT_DIR / name).exists() for name in NEEDED):
        print("SciFact already downloaded.")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive = DATA_DIR / "scifact.tar.gz"
    print("Downloading SciFact...")
    urllib.request.urlretrieve(URL, archive)

    tmp = DATA_DIR / "_extract"
    with tarfile.open(archive) as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(tmp, filter="data")
        else:
            tar.extractall(tmp)

    SCIFACT_DIR.mkdir(parents=True, exist_ok=True)
    for name in NEEDED:
        found = next(tmp.rglob(name), None)
        if found is None:
            raise FileNotFoundError(f"{name} not found in the archive")
        shutil.move(str(found), SCIFACT_DIR / name)

    shutil.rmtree(tmp)
    archive.unlink()
    print(f"Saved to {SCIFACT_DIR}")


if __name__ == "__main__":
    main()