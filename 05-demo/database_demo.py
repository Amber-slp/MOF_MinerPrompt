"""Join matching V3 material records and measurements by record_id."""
import argparse
import csv
import json
from pathlib import Path
import re
import unicodedata

DATA = Path(__file__).resolve().parents[1] / "03-database/data"


def normalized(value):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", value).casefold())


def search(text, property_name, limit):
    query = normalized(text)
    kind = property_name.strip().casefold()
    columns = ("mof_name", "formula", "source_title", "source_doi")
    csv.field_size_limit(10_000_000)

    with (DATA / "materials.csv").open(encoding="utf-8-sig", newline="") as stream:
        materials = {
            row["record_id"]: row
            for row in csv.DictReader(stream)
            if any(query in normalized(row[name]) for name in columns)
        }
    with (DATA / "measurements.csv").open(encoding="utf-8-sig", newline="") as stream:
        hits = []
        for row in csv.DictReader(stream):
            material = materials.get(row["record_id"])
            if material is None or (kind and row["property_name"].strip().casefold() != kind):
                continue
            hits.append({
                "record_id": row["record_id"],
                "material": material["mof_name"],
                "doi": material["source_doi"],
                "round3_state": material["round3_state"],
                "property": row["property_name"],
                "value": json.loads(row["value_json"]),
                "unit": json.loads(row["unit_json"]),
                "conditions": json.loads(row["conditions_json"]),
                "supplemental_conditions": json.loads(row["test_conditions_round3_json"]),
            })
            if len(hits) == limit:
                break
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default="Ni3(HITP)2")
    parser.add_argument("--property", default="electrical conductivity")
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    if args.limit < 1 or not normalized(args.query):
        parser.error("Use a nonempty query and a positive limit.")
    print(json.dumps(search(args.query, args.property, args.limit), indent=2))


if __name__ == "__main__":
    main()
