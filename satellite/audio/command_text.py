"""Postprocess final command transcripts without changing wake detection."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from satellite.config.settings import wake_aliases

from .replacements import WORD_REPLACEMENTS

log = logging.getLogger(__name__)
MIN_WAKE_SIMILARITY = 0.20
WORD = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
RUSSIAN_VOWELS = str.maketrans({"о": "а", "ё": "е"})


@dataclass(frozen=True)
class WakeMatch:
    start: int
    end: int
    alias: str
    score: float


def _similarity(candidate: str, alias: str) -> float:
    if candidate == alias:
        return 1.0
    score = SequenceMatcher(None, alias, candidate, autojunk=False).ratio()
    # Discount the vowel-normalized score: it helps with Russian ASR variants
    # such as «норов» for «жора», but must never outrank an exact match.
    folded = SequenceMatcher(None, alias.translate(RUSSIAN_VOWELS),
                             candidate.translate(RUSSIAN_VOWELS), autojunk=False).ratio()
    return max(score, 0.9 * folded)


def _replace_word(word: str) -> str:
    replacement = WORD_REPLACEMENTS.get(word.lower(), word)
    return word if replacement is None else replacement


class CommandTextProcessor:
    def __init__(self, wake_word: str) -> None:
        self._aliases = tuple((" ".join(words), len(words)) for phrase in wake_aliases(wake_word)
                              if (words := WORD.findall(phrase.casefold())))

    def _find_wake(self, words: list[str]) -> WakeMatch | None:
        best: WakeMatch | None = None
        for start in range(len(words)):
            for alias, width in self._aliases:
                end = start + width
                if end > len(words):
                    continue
                score = _similarity(" ".join(words[start:end]), alias)
                if score < MIN_WAKE_SIMILARITY:
                    continue
                # Prefer a longer phrase on equal scores, then the earlier span.
                if best is None or (score, width) > (best.score, best.end - best.start):
                    best = WakeMatch(start, end, alias, score)
        return best

    def process(self, raw: str, *, find_wake: bool = True) -> tuple[str, bool]:
        """Return cleaned text and whether a wake span was removed."""
        log.debug("Vosk command raw: %r", raw)
        words = WORD.findall(raw)
        match = self._find_wake([word.casefold() for word in words]) if find_wake else None
        if match is not None:
            log.debug("Removed wake candidate %r (alias %r, similarity %.3f)",
                      " ".join(words[match.start:match.end]), match.alias, match.score)
            del words[match.start:match.end]
        elif find_wake:
            log.debug("No wake candidate reached similarity %.2f", MIN_WAKE_SIMILARITY)
        result = " ".join(map(_replace_word, words))
        log.debug("Command after word replacements: %r", result)
        return result, match is not None
