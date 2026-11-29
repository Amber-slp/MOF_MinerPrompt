"""Read per-paper reverse-verification tables and compare archived totals."""
import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import sys

SCORING = Path(__file__).resolve().parents[1] / "02-scoring"
TABLES = {
    "GPT-4.1": "GPT-4.1_accuracy.csv",
    "DeepSeek-V3.2": "DeepSe ek-v3.2_accuracy.csv",
}


def summarize(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    papers = [row for row in rows if row["NUM"].isdigit()]
    total = next(row for row in rows if row["NUM"].casefold() == "total")
    fractions = [tuple(map(int, row["Error ratio"].split("/"))) for row in papers]
    errors = sum(num for num, _ in fractions)
    fields = sum(den for _, den in fractions)
    return {
        "papers": len(papers),
        "mean_reported_paper_accuracy": float(sum(Decimal(row["Acc."]) for row in papers) / len(papers)),
        "row_error_ratio": f"{errors}/{fields}",
        "row_field_accuracy": (fields - errors) / fields,
        "archived_total_accuracy": float(total["Acc."]),
        "archived_total_error_ratio": total["Error ratio"],
        "matches_archived_total_error_ratio": f"{errors}/{fields}" == total["Error ratio"],
    }


def score_example():
    root = SCORING.parent
    sys.path.insert(0, str(root / "01-ape/multi-domain"))
    from prepare_batch import pack
    from run_ape import read, score

    fixture = root / "06-demo/ape"
    manifest = read(fixture / "batch-manifest.json")
    paper = next(p for p in pack(manifest, fixture, 14000) if p["paper_id"] == "cd-ttftb")
    paper["gold"] = [
        {"material": "Cd2(TTFTB)", "property": "electrical_conductivity", "value": value,
         "unit": "S/cm", "origin": "experimental", "terms": ["pellet", method]}
        for value, method in [("2.29 × 10−6", "two-contact probe"), ("4.08 × 10−6", "four-contact probe")]
    ]
    response = next(row for row in read(fixture / "batch-output.json") if row["id"] == paper["id"])
    return score(paper, response["data"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true", help="Score the Cd2(TTFTB) fixture against two source annotations.")
    args = parser.parse_args()
    result = score_example() if args.example else {name: summarize(SCORING / file) for name, file in TABLES.items()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
