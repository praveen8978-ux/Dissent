import csv
from datetime import datetime

from dissent.config import RESULTS_DIR

FIELDS = ["stage", "method", "dataset", "split", "metric", "value", "ci_low", "ci_high", "n", "updated"]


def save_result(stage, method, dataset, split, metric, value, ci_low, ci_high, n):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "metrics.csv"

    rows = []
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    key = (stage, method, dataset, split, metric)
    rows = [r for r in rows if (r["stage"], r["method"], r["dataset"], r["split"], r["metric"]) != key]
    rows.append({
        "stage": stage, "method": method, "dataset": dataset, "split": split, "metric": metric,
        "value": round(value, 4), "ci_low": round(ci_low, 4), "ci_high": round(ci_high, 4),
        "n": n, "updated": datetime.now().isoformat(timespec="seconds"),
    })

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)