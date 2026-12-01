"""Abbreviation index for long articles (Question 2).

Pipeline:
1. Drop the reference list, then split the article into chunks that fit the model's context.
2. For each chunk, find parenthesized candidates with a regex and pass them to the LLM as hints.
   The LLM decides which ones are real definitions and copies the full term.
3. Check every LLM answer against the article. The model must quote the words that define the
   abbreviation; the quote has to be in the chunk and contain both the abbreviation and most words
   of the full term (or, failing that, the two must sit close together in the chunk). This removes
   expansions the model made up from its own knowledge.
4. Merge duplicates (keeping the first definition) and sort.
"""

import json
import re
from dataclasses import dataclass
from typing import Callable

from .backends import Backend
from .text import chunk_text

SYSTEM_PROMPT = """You build abbreviation indexes for scientific articles.

Read the excerpt and list every abbreviation that the excerpt DEFINES, meaning the full term and the abbreviation appear together. Common forms:
- "full term (ABBR)", e.g. "exponential random graph model (ERGM)"
- several in one phrase, e.g. "weighted degree centrality (WDC) and structural holes (SH)" defines both WDC and SH
- a heading or label, e.g. "Age of organization (AO):"
- "ABBR (full term)", e.g. "IPCs (International Patent Classification)"
- "full term, i.e., ABBR"

The user message starts with a list of parenthesized strings that a regex found in the excerpt. Go through that list one item at a time: include every item whose full term the excerpt gives, and skip the rest. Then add any definitions in other forms that the list missed. Definitions in acknowledgements and footnotes count too.

Rules:
- Only include abbreviations defined in this excerpt. Never expand an abbreviation from your own knowledge.
- Skip parentheses that are not abbreviations: citations like "(Smith, 2017)", equation numbers like "(4)", figure or table references like "(Fig. 1)", author initials like "(X. Lian)", and lists of math variables like "(X, Y)".
- Copy the full term as it is written in the excerpt. Lowercase its first letter if it is capitalized only because it starts a sentence or heading; keep capitals for proper nouns such as "Chinese Academy of Sciences".
- Give the singular form: "public research institutions, i.e., PRIs" becomes PRI: public research institution.
- Keep variable subscripts that are part of the abbreviation, e.g. "technological diversity of organization i (TDi)" gives TDi.

- The full term must be the words the excerpt itself pairs with the abbreviation. For example, "the 4-digit IPC (IPC4)" gives IPC4: 4-digit IPC.
- For each entry, copy the exact words from the excerpt that contain the definition into "evidence".

Reply with JSON only, in this shape:
{"abbreviations": [{"abbreviation": "WDC", "full_term": "weighted degree centrality", "evidence": "combining the weighted degree centrality (WDC) and structural holes (SH)"}]}
If the excerpt defines no abbreviations, reply {"abbreviations": []}."""

_CANDIDATE = re.compile(r"\(\s*([^()]{1,20}?)\s*\)")
_REFERENCES = re.compile(r"^\s*(references|reference list|bibliography|literature cited)\s*$", re.I | re.M)


@dataclass
class Abbreviation:
    abbreviation: str
    full_term: str
    position: int  # character offset of the definition in the article, used for "order of appearance"


def strip_references(text: str) -> str:
    """Cut the reference list (if a heading for it appears in the second half of the text)."""
    matches = [m for m in _REFERENCES.finditer(text) if m.start() > len(text) * 0.5]
    return text[: matches[-1].start()] if matches else text


def find_candidates(text: str) -> list[str]:
    """Short parenthesized strings that look like abbreviations: they contain 2+ capitals or a capital and a digit."""
    seen = []
    for match in _CANDIDATE.finditer(text):
        inner = match.group(1)
        if re.search(r"\d{4}", inner) or len(inner.split()) > 3:
            continue
        if len(re.findall(r"[A-Z]", inner)) >= 2 or re.search(r"[A-Z].*\d|\d.*[A-Z]", inner):
            if inner not in seen:
                seen.append(inner)
    return seen


def parse_llm_json(raw: str) -> list[dict]:
    """Pull the list of {abbreviation, full_term} objects out of a model reply, tolerating code fences and stray text."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    data = None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}|\[.*\]", raw, re.S)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                return []
    if isinstance(data, dict):
        data = data.get("abbreviations", [])
    if not isinstance(data, list):
        return []
    items = []
    for item in data:
        if isinstance(item, dict):
            abbr = str(item.get("abbreviation", "")).strip()
            full = str(item.get("full_term", "")).strip()
            if abbr and full:
                evidence = str(item.get("evidence", "") or "").strip()
                items.append({"abbreviation": abbr, "full_term": full, "evidence": evidence})
    return items


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def evidence_supports(abbr: str, full_term: str, evidence: str, chunk: str) -> bool:
    """True if the quoted evidence really is in the chunk and contains both the abbreviation and the full term."""
    if not evidence:
        return False
    quote = _squash(evidence)
    if quote not in _squash(chunk):
        return False
    if not re.search(r"(?<![a-z0-9])" + re.escape(abbr.lower()), quote):
        return False
    words = _content_words(full_term)
    return bool(words) and sum(1 for w in words if w in quote) / len(words) >= 0.6


def _written_form(abbr: str, evidence: str) -> str:
    """The abbreviation as written in the evidence, including a lowercase subscript or plural ending."""
    match = re.search(r"(?<![A-Za-z0-9])" + re.escape(abbr) + r"[a-z]{0,2}(?![A-Za-z0-9])", evidence)
    return match.group(0) if match else abbr


def fix_capitalization(full_term: str, text: str) -> str:
    """Lowercase a first word that is capitalized only because it starts a sentence or heading.

    "Age of organization" becomes "age of organization", but "Herfindahl–Hirschman Index" and
    "Markov chain" stay as they are (more than one capital, or the word never appears in lowercase).
    """
    words = full_term.split()
    first = words[0]
    if not re.fullmatch(r"[A-Z][a-z\-]+", first):
        return full_term
    if any(re.search(r"[A-Z]", w) for w in words[1:]):
        return full_term
    if not re.search(r"(?<![A-Za-z])" + re.escape(first.lower()) + r"(?![A-Za-z])", text):
        return full_term
    return first[0].lower() + full_term[1:]


def normalize_abbreviation(abbr: str) -> str:
    abbr = abbr.strip().strip("()[]:;,").strip()
    abbr = re.sub(r"’s$|'s$", "", abbr)
    # Plural forms like "PRIs" or "IPCs" become "PRI" and "IPC".
    if re.fullmatch(r"[A-Z0-9&]{2,}s", abbr):
        abbr = abbr[:-1]
    return abbr


def _content_words(term: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", term.lower()) if len(w) > 2 and w not in {"the", "and", "for"}]


def locate_definition(abbr: str, full_term: str, text: str, window: int = 300) -> int | None:
    """Position where `abbr` occurs with most of `full_term`'s words nearby, or None if it isn't there."""
    words = _content_words(full_term)
    if not words:
        return None
    pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(abbr) + r"(?:s|’s|'s)?(?![A-Za-z0-9])")
    lowered = text.lower()
    for match in pattern.finditer(text):
        nearby = lowered[max(0, match.start() - window) : match.end() + window]
        found = sum(1 for w in words if w in nearby)
        if found / len(words) >= 0.6:
            return match.start()
    return None


def is_plausible(abbr: str, full_term: str) -> bool:
    if not re.search(r"[A-Z]", abbr) or len(abbr) > 15 or len(abbr.split()) > 3:
        return False
    if abbr.lower() == full_term.lower() or len(full_term) <= len(abbr):
        return False
    if re.fullmatch(r"(fig|table|eq|eqs|figs)\.?\s*\d+", abbr, re.I):
        return False
    # An expansion is a name, not a description: "F statistic for the joint exclusion of all ..." isn't one.
    if len(full_term.split()) > 8:
        return False
    # The abbreviation's first character must start a word of the full term (as in Schwartz & Hearst, 2003).
    # This rejects pairings like "UBID: January 1999 to May 1999".
    first = next((c for c in abbr.lower() if c.isalnum()), "")
    starts = {w[0] for w in re.split(r"[\s\-\u2010-\u2015/]+", full_term.lower()) if w}
    return first in starts


def build_index(
    text: str,
    backend: Backend,
    progress: Callable[[int, int], None] | None = None,
) -> list[Abbreviation]:
    """Run the full pipeline and return grounded, de-duplicated abbreviations in order of appearance."""
    body = strip_references(text)
    chunks = chunk_text(body, backend.chunk_chars, overlap=300)
    found: dict[str, Abbreviation] = {}

    def accept(items: list[dict], chunk: str) -> None:
        for item in items:
            abbr = normalize_abbreviation(item["abbreviation"])
            full = re.sub(r"\s+", " ", item["full_term"]).strip(" .,;:")
            full = re.sub(r"(’s|'s)$", "", full)
            if not is_plausible(abbr, full):
                continue
            if evidence_supports(abbr, full, item["evidence"], chunk):
                # Use the form written in the article, e.g. "CPTEj" when the model wrote "CPTE".
                written = _written_form(abbr, item["evidence"])
                abbr = normalize_abbreviation(written)
                if written != abbr and written.endswith("s") and re.search(r"[^s]s$", full):
                    # Plural definition ("institutions, i.e., PRIs"): give the singular term.
                    full = full[:-1]
            elif locate_definition(abbr, full, chunk, window=120) is None:
                # The quote didn't check out and the article doesn't pair them closely.
                continue
            position = locate_definition(abbr, full, body)
            if position is None:
                continue
            full = fix_capitalization(full, body)
            key = abbr.casefold()
            if key not in found or position < found[key].position:
                found[key] = Abbreviation(abbr, full, position)

    for i, chunk in enumerate(chunks):
        if progress:
            progress(i, len(chunks))
        candidates = find_candidates(chunk)
        hint = (
            "Parenthesized strings found in this excerpt (some are not abbreviations): "
            + ", ".join(f"({c})" for c in candidates)
            if candidates
            else "No parenthesized abbreviation candidates were found by a quick scan, but check for other forms."
        )
        reply = backend.chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{hint}\n\n<excerpt>\n{chunk}\n</excerpt>"},
            ],
            json_mode=True,
            temperature=0.0,
        )
        accept(parse_llm_json(reply), chunk)

        # Second look: acronym-like candidates the model skipped get a short, focused follow-up.
        skipped = [
            c for c in candidates
            if _looks_like_acronym(c) and normalize_abbreviation(c).casefold() not in found
        ]
        if skipped:
            snippets = []
            for c in skipped:
                at = chunk.find(f"({c})")
                snippets.append(chunk[max(0, at - 250) : at + len(c) + 30])
            excerpt = "\n\n---\n\n".join(snippets)
            reply = backend.chat(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": "Check these candidates again: "
                        + ", ".join(f"({c})" for c in skipped)
                        + ". For each one, decide from its snippet whether the text gives its full term."
                        + f"\n\n<excerpt>\n{excerpt}\n</excerpt>",
                    },
                ],
                json_mode=True,
                temperature=0.0,
            )
            accept(parse_llm_json(reply), chunk)

    # "IPC codes: International Patent Classification codes" repeats "IPC: International Patent Classification".
    for key, item in list(found.items()):
        head, _, tail = item.abbreviation.partition(" ")
        if tail.islower() and head.casefold() in found and item.full_term.lower().endswith(tail.lower()):
            del found[key]

    if progress:
        progress(len(chunks), len(chunks))
    return sorted(found.values(), key=lambda a: a.position)


def _looks_like_acronym(candidate: str) -> bool:
    """'SIPO', 'S&T', 'R&D C', 'IPC4' yes; 'X. Lian', 'X, Y', 'Dataset 1' no."""
    if re.fullmatch(r"[A-Z]\.\s+[A-Z][a-z]+", candidate) or "," in candidate:
        return False
    return bool(re.fullmatch(r"[A-Z][A-Za-z0-9&.\- ]{1,11}", candidate)) and len(re.findall(r"[A-Z]", candidate)) >= 2


def sort_index(items: list[Abbreviation], order: str = "alphabetical") -> list[Abbreviation]:
    if order == "alphabetical":
        return sorted(items, key=lambda a: (a.abbreviation.casefold(), a.position))
    return sorted(items, key=lambda a: a.position)


def format_index(items: list[Abbreviation], bullet: str = "•\t") -> str:
    """Format like the assignment example: '•<tab>WDC: weighted degree centrality', one per line."""
    return "\n".join(f"{bullet}{a.abbreviation}: {a.full_term}" for a in items)
