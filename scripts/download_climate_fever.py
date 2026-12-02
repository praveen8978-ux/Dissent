import urllib.request

from dissent.config import CLIMATE_FEVER_DIR, CLIMATE_FEVER_URL


def main():
    out = CLIMATE_FEVER_DIR / "climate-fever.jsonl"
    if out.exists():
        print("Climate-FEVER already downloaded.")
        return
    CLIMATE_FEVER_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading Climate-FEVER...")
    urllib.request.urlretrieve(CLIMATE_FEVER_URL, out)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()