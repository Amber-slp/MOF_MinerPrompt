"""Pack Markdown or text from a paper list into evidence-addressable API batches."""
import argparse
import hashlib
import re
from pathlib import Path
from run_ape import DOMAINS, read, save


def source_blocks(text, namespace, limit):
    # Keep Markdown tables and wrapped text together when they fit.
    result = []
    for paragraph in re.split(r"\n[ \t]*\n", text.strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        while len(paragraph) > limit:
            cut = max(paragraph.rfind("\n", 0, limit + 1),
                      paragraph.rfind(" ", 0, limit + 1), limit // 2)
            result.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].lstrip()
        result.append(paragraph)
    return [{"block_id": f"{namespace}:{i:04d}", "text": body} for i, body in enumerate(result, 1)]


def segment(blocks, limit):
    current = []
    length = 0
    for block in blocks:
        size = len(block["text"])
        if current and length + size > limit:
            yield current
            current, length = [], 0
        current.append(block)
        length += size
    if current:
        yield current


def pack(documents, directory, limit):
    packets = []
    for paper in documents:
        if paper["domain"] not in DOMAINS:
            raise ValueError(f"Unknown domain {paper['domain']}")
        all_blocks, sources = [], []
        entries = [("main", paper["main"])]
        entries += [(f"si{i}", source) for i, source in enumerate(paper.get("si", []), 1)]
        for prefix, filename in entries:
            source = directory / filename
            raw = source.read_bytes()
            text = raw.decode("utf-8-sig")
            sources.append({"source": filename, "section": prefix,
                            "sha256": hashlib.sha256(raw).hexdigest()})
            blocks = source_blocks(text, prefix, limit // 2)
            if not blocks:
                raise ValueError(f"Empty source {filename}")
            all_blocks.extend(blocks)
        for index, blocks in enumerate(segment(all_blocks, limit), 1):
            packets.append({"id": f"{paper['id']}.{index:02d}", "paper_id": paper["id"],
                            "doi": paper.get("doi"), "domain": paper["domain"],
                            "scope": "parsed_full_text_segment", "segment": index,
                            "sources": sources, "blocks": blocks})
    return packets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-characters", type=int, default=14000)
    args = parser.parse_args()
    if args.max_characters < 1000:
        parser.error("max-characters must be at least 1000")
    packets = pack(read(args.manifest), args.manifest.resolve().parent, args.max_characters)
    save(args.output, packets)
    print(f"Created {len(packets)} batches")


if __name__ == "__main__":
    main()
