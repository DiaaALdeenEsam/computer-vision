"""T3 (part 2): Word search engine.

  - 8 directions (horizontal, vertical, both diagonals, and their reverses)
  - every occurrence of a word is returned (a word may appear twice)
  - a palindrome (LEVEL) is found in both directions on the SAME cells:
    reported once
  - words that cross each other are independent (cells can be shared)
  - tolerant search: if a word is not found exactly, allow 1-2 letters to
    differ, but ONLY in cells the reader was unsure about, and ONLY if the
    word's letter is among that cell's top-3 candidates -> "found (uncertain)".
    This never invents a word: the substituted letter must have been a
    serious candidate for that very cell.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .grid import DIRECTIONS
from .reader import Reading

# 4 "forward" directions; the other 4 are covered by searching the reversed word
FORWARD = {"E": (0, 1), "S": (1, 0), "SE": (1, 1), "NE": (-1, 1)}
OPPOSITE = {"E": "W", "S": "N", "SE": "NW", "NE": "SW"}


@dataclass
class Match:
    word: str
    cells: list[tuple[int, int]]          # first letter -> last letter
    direction: str                         # one of the 8 DIRECTIONS (reading orientation)
    exact: bool = True
    substitutions: list[tuple[int, int, str, str]] = field(default_factory=list)
    # (row, col, letter read, letter of the word) for tolerant matches
    reading_cells: list[tuple[int, int]] = field(default_factory=list)
    # The solver converts `cells` to the ORIGINAL (warped) grid, used for
    # drawing; `reading_cells` keeps the cells in reading orientation.

    @property
    def start(self) -> tuple[int, int]:
        """First cell in reading orientation (as a person reads the sheet)."""
        return (self.reading_cells or self.cells)[0]


@dataclass
class WordResult:
    word: str
    status: str                            # 'found' | 'uncertain' | 'not_found'
    matches: list[Match] = field(default_factory=list)
    palindrome: bool = False
    duplicate_in_list: bool = False

    @property
    def found(self) -> bool:
        return self.status != "not_found"


def load_words(path: str | Path) -> tuple[list[str], list[str]]:
    """One word per line. Upper-case, keep A-Z only, skip empty lines and
    lines starting with '#'. Returns (unique words in order, duplicates)."""
    return parse_words(Path(path).read_text(encoding="utf-8"))


def parse_words(text: str) -> tuple[list[str], list[str]]:
    """Same rules as load_words, for text that is not in a file (web page)."""
    words, dups = [], []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        w = "".join(ch for ch in line.upper() if "A" <= ch <= "Z")
        if len(w) < 2:
            continue
        (dups if w in words else words).append(w)
    return words, dups


class WordSearch:
    def __init__(self, letters: list[str], readings: list[list[Reading]] | None = None):
        """letters: list of rows (strings). readings: same shape (optional,
        needed for the tolerant search)."""
        self.letters = letters
        self.R, self.C = len(letters), len(letters[0])
        self.readings = readings
        self._lines = self._build_lines()

    # ------------------------------------------------------------ lines
    def _build_lines(self):
        """All maximal lines in the 4 forward directions, as (string, cells, dir)."""
        lines = []
        R, C = self.R, self.C
        for name, (dr, dc) in FORWARD.items():
            starts = set()
            for r in range(R):
                for c in range(C):
                    pr, pc = r - dr, c - dc          # start = no predecessor
                    if not (0 <= pr < R and 0 <= pc < C):
                        starts.add((r, c))
            for r, c in sorted(starts):
                cells = []
                while 0 <= r < R and 0 <= c < C:
                    cells.append((r, c))
                    r, c = r + dr, c + dc
                lines.append(("".join(self.letters[a][b] for a, b in cells), cells, name))
        return lines

    # ------------------------------------------------------------ exact
    def find_exact(self, word: str) -> list[Match]:
        found: dict[frozenset, Match] = {}
        rev = word[::-1]
        for s, cells, name in self._lines:
            for target, backwards in ((word, False), (rev, True)):
                i = s.find(target)
                while i != -1:
                    span = cells[i:i + len(word)]
                    key = frozenset(span)
                    if key not in found:          # palindrome: same cells twice
                        if backwards:
                            found[key] = Match(word, span[::-1], OPPOSITE[name])
                        else:
                            found[key] = Match(word, span, name)
                    i = s.find(target, i + 1)
        return list(found.values())

    # ------------------------------------------------------------ tolerant
    def find_tolerant(self, word: str, max_sub: int = 2, max_gap: float = 0.08) -> list[Match]:
        """A substitution is accepted only if ALL of these hold:
          - the cell is uncertain (low confidence or small margin),
          - the word's letter is in the cell's top-3,
          - its score is within `max_gap` of the letter that was read
            (a close second, not just any candidate),
          - at most one substitution per 4 letters (max 2): guessing 2 of the
            5 letters of a short word is too much.
        """
        if self.readings is None:
            return []
        max_sub = min(max_sub, max(1, len(word) // 4))
        best: list[tuple[float, Match]] = []
        R, C, n = self.R, self.C, len(word)
        for r in range(R):
            for c in range(C):
                for name, (dr, dc) in DIRECTIONS.items():
                    er, ec = r + dr * (n - 1), c + dc * (n - 1)
                    if not (0 <= er < R and 0 <= ec < C):
                        continue
                    subs, support, ok = [], 0.0, True
                    for i, ch in enumerate(word):
                        rr, cc = r + dr * i, c + dc * i
                        if self.letters[rr][cc] == ch:
                            continue
                        rd = self.readings[rr][cc]
                        cand = dict(rd.top3)
                        if (not rd.uncertain or ch not in cand or len(subs) >= max_sub
                                or rd.confidence - cand[ch] > max_gap):
                            ok = False
                            break
                        subs.append((rr, cc, self.letters[rr][cc], ch))
                        support += cand[ch]
                    if ok and subs:
                        cells = [(r + dr * i, c + dc * i) for i in range(n)]
                        best.append((support / len(subs) - len(subs),
                                     Match(word, cells, name, exact=False, substitutions=subs)))
        best.sort(key=lambda t: -t[0])
        return [best[0][1]] if best else []

    # ------------------------------------------------------------ all words
    def solve(self, words: list[str], duplicates: list[str] = (), tolerant: bool = True,
              max_sub: int = 2) -> list[WordResult]:
        out = []
        for w in words:
            matches = self.find_exact(w)
            status = "found" if matches else "not_found"
            if not matches and tolerant:
                matches = self.find_tolerant(w, max_sub)
                status = "uncertain" if matches else "not_found"
            out.append(WordResult(w, status, matches, palindrome=(w == w[::-1]),
                                  duplicate_in_list=w in duplicates))
        return out
