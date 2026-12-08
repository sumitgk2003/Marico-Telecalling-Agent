"""Spoken product name -> catalogue SKUs (CLAUDE.md §7.4). Pure functions, no database.

Steps: lowercase + strip punctuation -> spoken sizes/number words to digits -> aliases (any script) to
canonical words -> fuzzy-correct remaining misspellings ("gol" -> "gold") -> score every SKU with rapidfuzz
-> keep the clear leaders -> filter by the pack size if one was said.
Never picks between pack sizes of the same product unless the size was said (CS12): several left = ask.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz, process

from .aliases import (BIG_WORDS, BOTTLE_WORDS, NUMBER_WORDS, SIZE_PHRASES, SMALL_WORDS, STOPWORDS,
                      UNIT_WORDS, WORD_ALIASES)

MIN_SCORE = 70          # below this the SKU is not a match at all
LEAD = 10               # SKUs within this many points of the best stay in the running
CORRECT_LATIN = 80      # fuzz.ratio for fixing a misspelled Latin word
CORRECT_NATIVE = 75     # ... and an unknown native-script word against the alias spellings
CATEGORY_PENALTY = 15   # "coconut oil" matching only via the category ranks below a name match
BASE = {"ml": ("ml", 1), "litre": ("ml", 1000), "g": ("g", 1), "kg": ("g", 1000)}

_ALIAS = sorted(((v.lower(), k) for k, vs in WORD_ALIASES.items() for v in vs), key=lambda x: -len(x[0]))
_NATIVE_ALIAS = {v: k for v, k in _ALIAS if not v.isascii() and " " not in v}
_UNIT = {w.lower(): u for u, ws in UNIT_WORDS.items() for w in ws}
_UNIT_RE = "|".join(sorted(map(re.escape, _UNIT), key=len, reverse=True))
_SIZE_RE = re.compile(rf"(\d+(?:\.\d+)?)\s*({_UNIT_RE})(?=\s|$)")


@dataclass
class Match:
    skus: list[str]                       # best candidates, best first
    size_said: str | None = None          # e.g. "500 ml", as understood
    note: str | None = None               # for the agent, e.g. size not available
    scores: dict[str, int] = field(default_factory=dict)


def parse_size(pack: str) -> tuple[str, float] | None:
    """'1 litre' -> ('ml', 1000.0); '340 g' -> ('g', 340.0)."""
    m = _SIZE_RE.search(pack.lower())
    if not m:
        return None
    dim, mult = BASE[_UNIT[m.group(2)]]
    return dim, float(m.group(1)) * mult


def _sub_phrases(text: str, table: dict[str, list[str]]) -> str:
    for target, phrases in table.items():
        for ph in sorted(phrases, key=len, reverse=True):
            text = re.sub(rf"(?<!\S){re.escape(ph.lower())}(?!\S)", f" {target} ", text)
    return text


def normalise(query: str, vocab: set[str]) -> tuple[str, list[str]]:
    """-> (text with sizes as '<n> <unit>' and canonical words, product words only)."""
    # only real punctuation: \w would also drop Indic vowel signs (पैराशूट -> broken)
    q = " " + re.sub(r"""[,!?;:"'()\[\]{}<>/\\|।॥_\-]""", " ", query.lower()) + " "
    q = _sub_phrases(q, SIZE_PHRASES)
    q = _sub_phrases(q, NUMBER_WORDS)
    for variant, canon in _ALIAS:                          # aliases, longest first
        if " " in variant:
            q = re.sub(rf"(?<!\S){re.escape(variant)}(?!\S)", f" {canon} ", q)
        elif variant.isascii():
            q = re.sub(rf"(?<![a-z]){re.escape(variant)}(?![a-z])", f" {canon} ", q)
        else:   # native word: whole word, or the start of an inflected one (तेलाचे) if the alias is long
            tail = r"\S*" if len(variant) >= 3 else ""
            q = re.sub(rf"(?<!\S){re.escape(variant)}{tail}(?!\S)", f" {canon} ", q)
    words = []
    no_sizes = _SIZE_RE.sub(" ", q)
    for w in no_sizes.split():
        if w in STOPWORDS or w in SMALL_WORDS or w in BIG_WORDS or w in BOTTLE_WORDS or w.replace(".", "").isdigit():
            continue
        if w in vocab:
            words.append(w)
        elif w.isascii() and len(w) >= 3:
            hit = process.extractOne(w, vocab, scorer=fuzz.ratio, score_cutoff=CORRECT_LATIN)
            if hit:
                words.append(hit[0])
        elif not w.isascii():
            hit = process.extractOne(w, list(_NATIVE_ALIAS), scorer=fuzz.ratio, score_cutoff=CORRECT_NATIVE)
            if hit:
                words.extend(_NATIVE_ALIAS[hit[0]].split())
    return q, words


def match_products(query: str, products: list[dict]) -> Match:
    """products: rows with SKU_ID, Brand, Product_Name, Pack_Size, Category."""
    names = {p["SKU_ID"]: f"{p['Brand']} {p['Product_Name']}".lower() for p in products}
    cats = {p["SKU_ID"]: p["Category"].lower() for p in products}
    vocab = {w for t in list(names.values()) + list(cats.values()) for w in t.split()}
    vocab |= {w for k in WORD_ALIASES for w in k.split()}
    text, words = normalise(query, vocab)
    if not words:
        return Match([])
    said = " ".join(dict.fromkeys(words))
    scores = {}
    said_words = set(words)

    def score(text: str) -> float:
        # token_set_ratio is 100 whenever one side's words are a subset of the other's, so "saffola masala
        # oats" would tie with "saffola oats": scale by how many of the SAID words the name contains.
        covered = len(said_words & set(text.split())) / len(said_words)
        return fuzz.token_set_ratio(said, text) * (0.5 + 0.5 * covered)

    for sku, name in names.items():
        name = " ".join(dict.fromkeys(name.split()))      # "parachute parachute coconut oil" -> once
        by_cat = score(f"{name} {cats[sku]}") - CATEGORY_PENALTY
        scores[sku] = round(max(score(name), by_cat))
    best = max(scores.values())
    if best < MIN_SCORE:
        return Match([], scores=scores)
    cands = sorted((s for s in scores if scores[s] > best - LEAD), key=lambda s: -scores[s])
    packs = {p["SKU_ID"]: p["Pack_Size"] for p in products}
    tokens = set(text.split())

    if tokens & BOTTLE_WORDS:                                 # "bottle": liquids only, if any
        liquid = [s for s in cands if (parse_size(packs[s]) or ("",))[0] == "ml"]
        cands = liquid or cands
    m = _SIZE_RE.search(text)
    if m:
        size = parse_size(m.group(0))
        size_said = f"{m.group(1)} {_UNIT[m.group(2)]}"
        same = [s for s in cands if parse_size(packs[s]) == size]
        if same:
            return Match(same, size_said, scores=scores)
        return Match(cands, size_said, scores=scores,
                     note=f"No {size_said} pack of that product. Available: "
                          + ", ".join(sorted({packs[s] for s in cands})) + ". Ask which one.")
    bare = [float(n) for n in re.findall(r"(?<![\d.])(\d+)(?![\d.])", text) if float(n) >= 40]
    if bare:                                                  # "Parachute 500 wala"
        same = [s for s in cands if any(parse_size(packs[s]) and parse_size(packs[s])[1] == n for n in bare)]
        if same:
            return Match(same, f"{int(bare[0])}", scores=scores)
    for words_, pick in ((SMALL_WORDS, min), (BIG_WORDS, max)):
        if tokens & words_:                                   # "chhota" / "bada": per product, that end
            by_product: dict[str, list[str]] = {}
            for s in cands:
                by_product.setdefault(names[s], []).append(s)
            cands = [pick(group, key=lambda s: (parse_size(packs[s]) or ("", 0))[1])
                     for group in by_product.values()]
    return Match(cands, scores=scores)
