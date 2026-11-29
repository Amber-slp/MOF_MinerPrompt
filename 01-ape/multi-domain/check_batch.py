"""Consolidate parsed batches by paper and flag evidence that needs review."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from run_ape import evidence_ok, material_key, read, save, words


def audit(packets, rows):
    batches = {packet["id"]: packet for packet in packets}
    grouped = {}
    seen = set()
    for row in rows:
        packet = batches[row["id"]]
        if packet["id"] in seen:
            raise ValueError(f"Duplicate extraction batch {packet['id']}")
        seen.add(packet["id"])
        paper = grouped.setdefault(packet["paper_id"], {
            "paper_id": packet["paper_id"], "doi": packet.get("doi"), "domain": packet["domain"],
            "segments": [], "materials": {}, "review_items": [],
        })
        paper["segments"].append({"id": row["id"], "error": row.get("error"),
                                  **row.get("metrics", {})})
        blocks = {block["block_id"]: words(block["text"]) for block in packet["blocks"]}
        for material in row.get("data", {}).get("materials", []):
            name = material["name"]
            key = material_key(name)
            existing = paper["materials"].setdefault(key, {
                "name": name, "identity_mentions": [], "facts": [], "measurements": [],
            })
            for category, entries in (("identity_mentions", [material]),
                                      ("facts", material.get("facts", [])),
                                      ("measurements", material.get("measurements", []))):
                for item in entries:
                    claim = {k: v for k, v in item.items() if k not in {"facts", "measurements"}}
                    claim["segment_id"] = row["id"]
                    claim["evidence_status"] = "verbatim_found" if evidence_ok(item, blocks) else "needs_review"
                    existing[category].append(claim)
                    if claim["evidence_status"] == "needs_review":
                        paper["review_items"].append({"material": name, "category": category, **claim})
    if seen != set(batches):
        raise ValueError("Extraction results missing for: " + ", ".join(sorted(set(batches) - seen)))

    for paper in grouped.values():
        paper["materials"] = list(paper["materials"].values())
        # Preserve repeated observations if they carry different conditions, origins, or evidence.
        for material in paper["materials"]:
            for category in ("facts", "measurements"):
                by_content = defaultdict(list)
                for item in material[category]:
                    item = dict(item)
                    segment_id = item.pop("segment_id")
                    signature = json.dumps(item, sort_keys=True, ensure_ascii=False)
                    by_content[signature].append(segment_id)
                material[category] = [{**json.loads(key), "segment_ids": ids}
                                      for key, ids in by_content.items()]
    return list(grouped.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--extractions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(read(args.input), read(args.extractions))
    save(args.output, result)
    for paper in result:
        print(paper["paper_id"], len(paper["segments"]), "segments;",
              len(paper["review_items"]), "evidence review items")


if __name__ == "__main__":
    main()
