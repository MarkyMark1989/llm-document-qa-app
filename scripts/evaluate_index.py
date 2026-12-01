"""Compare generated abbreviation indexes with the hand-built reference lists.

An entry is "correct" when the abbreviation matches and at least half of the reference term's
words (3+ letters) appear in the app's full term; "exact wording" requires the same words.

    python scripts/evaluate_index.py outputs            # reads outputs/ArticleN_abbreviations.json
"""

import json
import re
import sys
from pathlib import Path

REFERENCE = json.loads((Path(__file__).parent / "reference_abbreviations.json").read_text())


def words(term: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", term.lower()) if len(w) > 2}


def same_wording(a: str, b: str) -> bool:
    norm = lambda t: re.sub(r"\s+", " ", t.replace("\u2019", "'")).strip().lower()
    return norm(a) == norm(b)


def main(folder: str) -> None:
    for name, expected in REFERENCE.items():
        if name.startswith("_"):
            continue
        path = Path(folder) / f"{name}_abbreviations.json"
        if not path.exists():
            print(f"{name}: no output yet")
            continue
        got = {a["abbreviation"]: a["full_term"] for a in json.loads(path.read_text())["abbreviations"]}
        hits = [k for k in expected if k in got]
        wrong_term = [k for k in hits if len(words(expected[k]) & words(got[k])) / max(1, len(words(expected[k]))) < 0.5]
        missed = [k for k in expected if k not in got]
        extra = [k for k in got if k not in expected]
        correct = len(hits) - len(wrong_term)
        exact = [k for k in hits if same_wording(expected[k], got[k])]
        print(f"{name}: {correct}/{len(expected)} correct (recall {correct / len(expected):.0%}), "
              f"{len(got)} listed (precision {correct / max(1, len(got)):.0%}), "
              f"{len(exact)} with the reference's exact wording")
        for k in hits:
            if k not in wrong_term and k not in exact:
                print(f"   wording:    {k}: got '{got[k]}', reference '{expected[k]}'")
        for k in missed:
            print(f"   missed:     {k}: {expected[k]}")
        for k in wrong_term:
            print(f"   wrong term: {k}: got '{got[k]}', expected '{expected[k]}'")
        for k in extra:
            print(f"   extra:      {k}: {got[k]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs")
