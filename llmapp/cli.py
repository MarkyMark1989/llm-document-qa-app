"""Build abbreviation indexes from the command line, using the same pipeline as the web app.

    python -m llmapp.cli articles/Article1.pdf articles/Article2.pdf --out outputs
"""

import argparse
import json
import sys
import time
from pathlib import Path

from .abbreviations import build_index, format_index, sort_index
from .backends import LLMError, gemini_backend, open_source_backend
from .documents import extract_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--backend", choices=["open-source", "gemini"], default="open-source")
    parser.add_argument("--order", choices=["alphabetical", "appearance"], default="alphabetical")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args(argv)

    try:
        backend = gemini_backend() if args.backend == "gemini" else open_source_backend()
    except LLMError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"Model: {backend.label}")
    args.out.mkdir(parents=True, exist_ok=True)

    for path in args.files:
        text = extract_text(path.read_bytes(), path.name)
        started = time.time()

        def progress(done, total):
            print(f"\r{path.name}: part {min(done + 1, total)}/{total}", end="", flush=True)

        items = build_index(text, backend, progress=progress)
        elapsed = time.time() - started
        print(f"\r{path.name}: {len(items)} abbreviations in {elapsed:.0f}s")
        ordered = sort_index(items, args.order)
        index = format_index(ordered)
        print(index + "\n")
        (args.out / f"{path.stem}_abbreviations.txt").write_text(index + "\n", encoding="utf-8")
        record = {
            "file": path.name,
            "model": backend.label,
            "seconds": round(elapsed),
            "abbreviations": [vars(a) for a in ordered],
        }
        (args.out / f"{path.stem}_abbreviations.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
