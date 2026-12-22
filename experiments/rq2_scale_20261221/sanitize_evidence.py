#!/usr/bin/env python3
"""Replace operator-local absolute paths/hostnames in archived P0-A evidence.

Preserves the original bytes on the host; only the committed copy is rewritten.
"""
import argparse
import re
from pathlib import Path

SUFFIXES = {".json", ".jsonl", ".log", ".tsv", ".txt", ".md"}


def sanitize(text: str) -> str:
    text = re.sub(r"/home/[^/\s\"']+", "<host>", text)
    text = re.sub(r"/Users/[^/\s\"']+", "<host>", text)
    text = re.sub(r"\brbh\d+\b", "<gpu-host>", text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    bad = []
    for path in sorted(Path(args.root).rglob("*")):
        if not path.is_file() or path.suffix not in SUFFIXES:
            continue
        old = path.read_text(errors="ignore")
        new = sanitize(old)
        if args.check:
            if new != old:
                bad.append(str(path))
        elif new != old:
            path.write_text(new)
    if bad:
        raise SystemExit("unsanitized: " + ", ".join(bad))
    print("sanitized evidence clean")


if __name__ == "__main__":
    main()
