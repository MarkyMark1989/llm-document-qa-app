import json

from llmapp.abbreviations import (
    Abbreviation,
    build_index,
    evidence_supports,
    find_candidates,
    fix_capitalization,
    format_index,
    locate_definition,
    normalize_abbreviation,
    parse_llm_json,
    sort_index,
    strip_references,
)
from llmapp.backends import Backend

ARTICLE = (
    "Combinative power. This indicator is calculated by combining the weighted degree centrality (WDC) "
    "and structural holes (SH) filled by the IPC4 j (Brennecke and Rank, 2017).\n"
    "We included four control variables.\nAge of organization (AO): We hypothesize that age matters.\n"
    "We will refer to both as public research institutions, i.e., PRIs. See (Fig. 1) and equation (4).\n"
    "A PRI holds patents."
)


class FakeBackend(Backend):
    def __init__(self, replies):
        super().__init__(model="fake", chunk_chars=10000)
        self.replies = list(replies)
        self.calls = []

    def chat(self, messages, json_mode=False, temperature=0.2):
        self.calls.append(messages)
        return self.replies.pop(0)


def test_find_candidates_skips_citations_and_numbers():
    candidates = find_candidates(ARTICLE)
    assert "WDC" in candidates and "SH" in candidates and "AO" in candidates
    assert not any("2017" in c for c in candidates)
    assert "4" not in candidates


def test_parse_llm_json_variants():
    good = '{"abbreviations": [{"abbreviation": "WDC", "full_term": "weighted degree centrality", "evidence": "x"}]}'
    assert parse_llm_json(good)[0]["abbreviation"] == "WDC"
    assert parse_llm_json("```json\n" + good + "\n```")[0]["full_term"] == "weighted degree centrality"
    assert parse_llm_json('Here you go: [{"abbreviation": "SH", "full_term": "structural holes"}]')[0]["evidence"] == ""
    assert parse_llm_json("not json") == []
    assert parse_llm_json('{"abbreviations": [{"abbreviation": "", "full_term": "x"}]}') == []


def test_normalize_abbreviation():
    assert normalize_abbreviation("PRIs") == "PRI"
    assert normalize_abbreviation("(IPC4)") == "IPC4"
    assert normalize_abbreviation("SEC’s") == "SEC"
    assert normalize_abbreviation("TDi") == "TDi"


def test_locate_definition_rejects_made_up_terms():
    assert locate_definition("WDC", "weighted degree centrality", ARTICLE) is not None
    assert locate_definition("WDC", "wide data channel", ARTICLE) is None
    assert locate_definition("XYZ", "weighted degree centrality", ARTICLE) is None


def test_evidence_supports():
    quote = "combining the weighted degree centrality (WDC) and structural holes (SH)"
    assert evidence_supports("SH", "structural holes", quote, ARTICLE)
    assert not evidence_supports("SH", "standard hours", quote, ARTICLE)
    assert not evidence_supports("SH", "structural holes", "a quote that is not in the article (SH)", ARTICLE)


def test_fix_capitalization():
    assert fix_capitalization("Age of organization", ARTICLE) == "age of organization"
    assert fix_capitalization("Chinese Academy of Sciences", ARTICLE) == "Chinese Academy of Sciences"
    assert fix_capitalization("Markov chain", "A Markov chain (MC).") == "Markov chain"


def test_strip_references():
    text = "Body " * 100 + "\nReferences\nSmith, J. (2017). Paper (SP)."
    assert "Smith" not in strip_references(text)
    assert strip_references("References\n" + "Body " * 100) .startswith("References")


def test_build_index_end_to_end_filters_bad_entries():
    reply = json.dumps(
        {
            "abbreviations": [
                {"abbreviation": "WDC", "full_term": "weighted degree centrality",
                 "evidence": "combining the weighted degree centrality (WDC)"},
                {"abbreviation": "SH", "full_term": "structural holes",
                 "evidence": "and structural holes (SH) filled"},
                {"abbreviation": "AO", "full_term": "Age of organization", "evidence": "Age of organization (AO)"},
                {"abbreviation": "PRIs", "full_term": "public research institution",
                 "evidence": "public research institutions, i.e., PRIs"},
                {"abbreviation": "IPC", "full_term": "International Patent Classification", "evidence": ""},
                {"abbreviation": "Fig. 1", "full_term": "figure one", "evidence": "(Fig. 1)"},
            ]
        }
    )
    backend = FakeBackend([reply])
    items = build_index(ARTICLE, backend)
    pairs = [(a.abbreviation, a.full_term) for a in items]
    assert pairs == [
        ("WDC", "weighted degree centrality"),
        ("SH", "structural holes"),
        ("AO", "age of organization"),
        ("PRI", "public research institution"),
    ]
    assert "(WDC)" in backend.calls[0][1]["content"]  # candidates are passed as hints


def test_sort_and_format():
    items = [Abbreviation("WDC", "weighted degree centrality", 10), Abbreviation("SH", "structural holes", 20)]
    assert [a.abbreviation for a in sort_index(items)] == ["SH", "WDC"]
    assert [a.abbreviation for a in sort_index(items, "appearance")] == ["WDC", "SH"]
    assert format_index(items) == "•\tWDC: weighted degree centrality\n•\tSH: structural holes"


def test_follow_up_pass_recovers_skipped_acronym():
    text = "Our collection began with patents listed in China's State Intellectual Property Office (SIPO)3 and more."
    first = json.dumps({"abbreviations": []})
    second = json.dumps({"abbreviations": [{
        "abbreviation": "SIPO", "full_term": "State Intellectual Property Office",
        "evidence": "State Intellectual Property Office (SIPO)"}]})
    backend = FakeBackend([first, second])
    items = build_index(text, backend)
    assert [(a.abbreviation, a.full_term) for a in items] == [("SIPO", "State Intellectual Property Office")]
    assert "Check these candidates again: (SIPO)" in backend.calls[1][1]["content"]


def test_written_form_keeps_subscript_and_singularizes_plural():
    text = "Thus, the combinative power of IPC4 j, i.e., CPTEj, is high. We call them public research institutions, i.e., PRIs."
    reply = json.dumps({"abbreviations": [
        {"abbreviation": "CPTE", "full_term": "combinative power of IPC4 j", "evidence": "the combinative power of IPC4 j, i.e., CPTEj"},
        {"abbreviation": "PRI", "full_term": "public research institutions", "evidence": "public research institutions, i.e., PRIs"},
    ]})
    items = build_index(text, FakeBackend([reply]))
    assert [(a.abbreviation, a.full_term) for a in items] == [
        ("CPTEj", "combinative power of IPC4 j"),
        ("PRI", "public research institution"),
    ]


def test_is_plausible_rejects_non_expansions():
    from llmapp.abbreviations import is_plausible
    assert not is_plausible("UBID", "January 1999 to May 1999")
    assert not is_plausible("4-Cycle", "basic four cycles")
    assert not is_plausible("F1", "F statistic for the joint exclusion of all lagged dependent variables in each equation")
    for abbr, full in [("IPC4", "4-digit IPC"), ("R&D C", "research and development collaboration"),
                       ("HHI", "Herfindahl–Hirschman Index"), ("S.E.E.", "standard error of the estimate"),
                       ("TDi", "technological diversity of organization i")]:
        assert is_plausible(abbr, full), abbr


def test_possessive_and_redundant_variant_are_cleaned():
    text = ("Using the Securities and Exchange Commission's (SEC's) filings. Elements are IPCs "
            "(International Patent Classification), coded via International Patent Classification codes (IPC codes).")
    reply = json.dumps({"abbreviations": [
        {"abbreviation": "SEC", "full_term": "Securities and Exchange Commission's", "evidence": "Securities and Exchange Commission's (SEC's)"},
        {"abbreviation": "IPC", "full_term": "International Patent Classification", "evidence": "IPCs (International Patent Classification)"},
        {"abbreviation": "IPC codes", "full_term": "International Patent Classification codes", "evidence": "International Patent Classification codes (IPC codes)"},
    ]})
    items = build_index(text, FakeBackend([reply]))
    assert [(a.abbreviation, a.full_term) for a in items] == [
        ("SEC", "Securities and Exchange Commission"),
        ("IPC", "International Patent Classification"),
    ]
