"""Blacklist matching (Strategy pattern) and ``kamus.json`` helpers.

Input is the ASR contract (``[{"word", "start", "end", "confidence"}]``).
Output is the matcher contract, one dict per segment to censor::

    [{"word": str, "matched_term": str, "score": float, "start": float, "end": float}]

``score`` is a similarity in percent (0-100). Multi-word terms ("kill yourself")
are matched against windows of consecutive words, and overlapping hits keep the
highest score.
"""

from __future__ import annotations

import json
import re
import unicodedata
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, Optional, Union

Word = dict[str, object]
Match = dict[str, object]

KAMUS_PATH = Path(__file__).resolve().parent.parent / "kamus.json"
CUSTOM_CATEGORY = "custom_blacklist"


# --------------------------------------------------------------------------- #
# Text normalisation
# --------------------------------------------------------------------------- #
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a",
                       "$": "s"})


def normalize(text: str) -> str:
    """Lowercase, strip accents and punctuation, map leetspeak, collapse spaces."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = text.lower().translate(_LEET)
    text = _NON_ALNUM.sub(" ", text)
    return " ".join(text.split())


def squeeze(text: str) -> str:
    """Collapse stretched letters: ``"anjiiiing"`` -> ``"anjing"``."""
    return re.sub(r"(.)\1+", r"\1", text)


# --------------------------------------------------------------------------- #
# Phonetic code (Indonesian + English consonant classes)
# --------------------------------------------------------------------------- #
# Ordered: longer clusters first. Values are consonant class letters.
_CLUSTERS_COMMON: list[tuple[str, str]] = [
    ("sch", "S"), ("sh", "S"), ("sy", "S"),
    ("ng", "N"), ("ny", "N"),
    ("kh", "K"), ("gh", "K"), ("ck", "K"), ("q", "K"), ("x", "KS"),
    ("ph", "F"), ("v", "F"), ("f", "F"),
    ("dj", "J"), ("tj", "J"), ("dz", "J"),
    ("th", "T"),
]
# "c" is /tʃ/ in Indonesian ("cuk") but /k/ or /s/ in English ("cunt", "cent").
_CLUSTERS_ID: list[tuple[str, str]] = [("ch", "J"), ("c", "J")]
_CLUSTERS_EN: list[tuple[str, str]] = [("ch", "J"), ("ce", "Se"), ("ci", "Si"), ("cy", "Si"),
                                       ("c", "K")]
_SINGLE: dict[str, str] = {
    "b": "P", "p": "P",           # final b is devoiced in Indonesian: "sebab" ~ "sebap"
    "d": "T", "t": "T",
    "g": "K", "k": "K",
    "j": "J",
    "s": "S", "z": "S",
    "m": "M", "n": "N",
    "l": "L", "r": "R", "w": "W",
}
_VOWELS = set("aeiouy")


def phonetic_code(text: str, variant: str = "id") -> str:
    """Encode a word by how its consonants sound.

    Vowels and ``h`` are dropped (except a leading vowel, kept as ``A``), consonants
    with similar sounds share one class, and repeats collapse. Examples::

        phonetic_code("anjing") == phonetic_code("anjeng") == "ANJN"
        phonetic_code("bangsat") == phonetic_code("bangsad") == "PNST"

    Args:
        text: Word or phrase.
        variant: ``"id"`` (c = /tʃ/) or ``"en"`` (c = /k/ or /s/).
    """
    word = squeeze(normalize(text).replace(" ", ""))
    if not word:
        return ""
    clusters = _CLUSTERS_COMMON + (_CLUSTERS_ID if variant == "id" else _CLUSTERS_EN)

    out: list[str] = ["A"] if word[0] in _VOWELS else []
    i = 0
    while i < len(word):
        for src, dst in clusters:
            if word.startswith(src, i):
                out.extend(ch for ch in dst if ch.isupper())
                i += len(src)
                break
        else:
            ch = word[i]
            if ch in _SINGLE:
                out.append(_SINGLE[ch])
            i += 1
    return squeeze("".join(out))


# --------------------------------------------------------------------------- #
# kamus.json helpers
# --------------------------------------------------------------------------- #
def load_kamus(path: Union[str, Path] = KAMUS_PATH) -> dict:
    """Read ``kamus.json``. Returns ``{"categories": {}}`` if the file is missing."""
    p = Path(path)
    if not p.is_file():
        return {"version": 1, "categories": {}}
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_kamus(kamus: dict, path: Union[str, Path] = KAMUS_PATH) -> None:
    """Write ``kamus.json`` atomically (temp file, then replace)."""
    p = Path(path)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(kamus, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)


def collect_terms(kamus: dict, categories: Optional[Iterable[str]] = None,
                  extra: Optional[Iterable[str]] = None) -> list[str]:
    """Merge words from the chosen categories plus extra terms, deduplicated.

    Args:
        kamus: Parsed ``kamus.json``.
        categories: Category keys to include; ``None`` uses each category's ``enabled`` flag.
        extra: Additional terms (e.g. the UI's custom blacklist box).
    """
    cats = kamus.get("categories", {})
    chosen = set(categories) if categories is not None else {
        k for k, v in cats.items() if v.get("enabled", True)}
    seen: dict[str, None] = {}
    for key in cats:
        if key in chosen:
            for w in cats[key].get("words", []):
                n = normalize(w)
                if n:
                    seen.setdefault(n, None)
    for w in extra or []:
        n = normalize(w)
        if n:
            seen.setdefault(n, None)
    return list(seen)


def collect_whitelist(kamus: dict) -> list[str]:
    """Safe words from the top-level ``"whitelist"`` key, normalised and deduplicated."""
    return list(dict.fromkeys(n for n in map(normalize, kamus.get("whitelist", [])) if n))


def set_whitelist(words: Iterable[str], path: Union[str, Path] = KAMUS_PATH) -> list[str]:
    """Replace the ``whitelist`` in ``kamus.json`` and save it. Returns the stored list."""
    kamus = load_kamus(path)
    kamus["whitelist"] = list(dict.fromkeys(n for n in map(normalize, words) if n))
    save_kamus(kamus, path)
    return kamus["whitelist"]


def set_custom_blacklist(words: Iterable[str], path: Union[str, Path] = KAMUS_PATH) -> list[str]:
    """Replace the ``custom_blacklist`` category in ``kamus.json`` and save it.

    Returns:
        The normalised, deduplicated list that was stored.
    """
    kamus = load_kamus(path)
    clean = list(dict.fromkeys(n for n in (normalize(w) for w in words) if n))
    cats = kamus.setdefault("categories", {})
    entry = cats.setdefault(CUSTOM_CATEGORY, {"label": "Custom blacklist", "enabled": True})
    entry["words"] = clean
    save_kamus(kamus, path)
    return clean


# --------------------------------------------------------------------------- #
# Strategy base
# --------------------------------------------------------------------------- #
class BaseMatcher(ABC):
    """Find blacklist terms in an ASR word list.

    Args:
        terms: Blacklist terms (single words or phrases).
        threshold: Minimum score (0-100) for a hit; ignored by :class:`ExactMatcher`.
    """

    name: str = "Matcher"

    def __init__(self, terms: Iterable[str], threshold: float = 85.0,
                 whitelist: Optional[Iterable[str]] = None) -> None:
        self.threshold = float(threshold)
        self.set_whitelist(whitelist or [])
        self.set_terms(terms)

    def set_whitelist(self, words: Iterable[str]) -> None:
        """Replace the safe-word list. Whitelisted words/phrases are never censored."""
        self.whitelist: list[str] = list(dict.fromkeys(n for n in map(normalize, words) if n))
        self._safe: set[str] = {squeeze(w) for w in self.whitelist}
        self._safe_lens: list[int] = sorted({len(w.split()) for w in self.whitelist}, reverse=True)

    def protected(self, tokens: list[str]) -> set[int]:
        """Indexes of tokens covered by a whitelist word or phrase (checked first)."""
        covered: set[int] = set()
        for n in self._safe_lens:
            for i in range(len(tokens) - n + 1):
                if squeeze(" ".join(tokens[i:i + n])) in self._safe:
                    covered.update(range(i, i + n))
        return covered

    def set_terms(self, terms: Iterable[str]) -> None:
        """Replace the blacklist (normalised, deduplicated)."""
        self.terms: list[str] = list(dict.fromkeys(n for n in map(normalize, terms) if n))
        self._by_len: dict[int, list[str]] = {}
        for t in self.terms:
            self._by_len.setdefault(len(t.split()), []).append(t)
        self._prepare()

    def _prepare(self) -> None:
        """Hook for subclasses to precompute per-term data."""

    @abstractmethod
    def score(self, text: str, term: str) -> float:
        """Similarity (0-100) between normalised ``text`` and ``term``."""

    def _accept(self, score: float) -> bool:
        return score >= self.threshold

    def match(self, words: list[Word]) -> list[Match]:
        """Return segments to censor, sorted by start time, non-overlapping."""
        tokens = [(normalize(str(w["word"])), w) for w in words]
        tokens = [(t, w) for t, w in tokens if t]
        safe = self.protected([t for t, _ in tokens])
        hits: list[tuple[float, int, int, Match]] = []
        for n, terms in self._by_len.items():
            for i in range(len(tokens) - n + 1):
                if not safe.isdisjoint(range(i, i + n)):
                    continue  # part of a whitelisted word or phrase
                window = tokens[i:i + n]
                text = " ".join(t for t, _ in window)
                best_term, best = "", -1.0
                for term in terms:
                    s = self.score(text, term)
                    if s > best:
                        best_term, best = term, s
                if best_term and self._accept(best):
                    hits.append((best, i, i + n, {
                        "word": " ".join(str(w["word"]) for _, w in window),
                        "matched_term": best_term,
                        "score": round(best, 1),
                        "start": float(window[0][1]["start"]),
                        "end": float(window[-1][1]["end"]),
                    }))

        # Keep the best hit per token span (longer phrases win ties).
        hits.sort(key=lambda h: (-h[0], -(h[2] - h[1])))
        used: set[int] = set()
        out: list[Match] = []
        for _, a, b, m in hits:
            if used.isdisjoint(range(a, b)):
                used.update(range(a, b))
                out.append(m)
        return sorted(out, key=lambda m: m["start"])


class ExactMatcher(BaseMatcher):
    """Exact match after normalisation; stretched letters ("anjiiing") also match."""

    name = "Exact Match"

    def score(self, text: str, term: str) -> float:
        return 100.0 if text == term or squeeze(text) == squeeze(term) else 0.0

    def _accept(self, score: float) -> bool:
        return score >= 100.0


class FuzzyMatcher(BaseMatcher):
    """Edit-distance similarity with ``rapidfuzz.fuzz.ratio``.

    Very short words (3 letters or fewer, e.g. "asu", "cok") must match exactly,
    otherwise common words like "aku" or "cek" would be censored.
    """

    name = "Fuzzy Match"
    SHORT_LEN = 3

    def __init__(self, terms: Iterable[str], threshold: float = 85.0,
                 whitelist: Optional[Iterable[str]] = None) -> None:
        from rapidfuzz import fuzz

        self._ratio = fuzz.ratio
        super().__init__(terms, threshold, whitelist)

    def score(self, text: str, term: str) -> float:
        a, b = squeeze(text), squeeze(term)
        if min(len(a), len(b)) <= self.SHORT_LEN:
            return 100.0 if a == b else 0.0
        return float(self._ratio(a, b))


class PhoneticMatcher(BaseMatcher):
    """Sound-alike matching: compares consonant-class codes, then spelling.

    Score = 70 % code similarity + 30 % spelling similarity, taking the best of the
    Indonesian and English code variants. Words that sound alike but are spelled
    differently ("bangsad", "jancuk"/"dancok") get a high score.
    """

    name = "Phonetic Match"
    CODE_WEIGHT = 0.7

    def __init__(self, terms: Iterable[str], threshold: float = 80.0,
                 whitelist: Optional[Iterable[str]] = None) -> None:
        from rapidfuzz import fuzz

        self._ratio = fuzz.ratio
        super().__init__(terms, threshold, whitelist)

    def _prepare(self) -> None:
        self._codes = {t: (phonetic_code(t, "id"), phonetic_code(t, "en")) for t in self.terms}

    def score(self, text: str, term: str) -> float:
        t_id, t_en = self._codes.get(term) or (phonetic_code(term, "id"), phonetic_code(term, "en"))
        x_id, x_en = phonetic_code(text, "id"), phonetic_code(text, "en")
        a, b = squeeze(text), squeeze(term)
        if min(len(a), len(b)) <= 3:
            # 3 letters or fewer: too little sound to compare ("asu" vs "asi").
            return 100.0 if a == b else 0.0
        spell = float(self._ratio(a, b))
        if len(t_id) <= 2:
            # Few consonants ("babi" -> "P"): code must be equal AND spelling close,
            # otherwise "bobo" would match "babi".
            same = x_id == t_id or x_en == t_en
            return spell if same and spell >= 75 else 0.0
        code = max(self._ratio(x_id, t_id), self._ratio(x_en, t_en))
        return float(self.CODE_WEIGHT * code + (1 - self.CODE_WEIGHT) * spell)


MATCHERS: dict[str, type[BaseMatcher]] = {
    ExactMatcher.name: ExactMatcher,
    FuzzyMatcher.name: FuzzyMatcher,
    PhoneticMatcher.name: PhoneticMatcher,
}
"""UI label -> matcher class."""
