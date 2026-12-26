"""B2 (bonus): free-path words, "Wasla" style.

In the classic puzzle a word lies on a straight line. Here every next letter
is ANY of the 8 neighbours of the previous one, and a cell is never used
twice in the same path, so a word can bend.

Algorithm
  1. Trie: all words of the list are stored in one prefix tree.
  2. Backtracking (depth-first search): start from every cell whose letter
     begins some word, then extend the path to a neighbour only if the
     letters read so far are still a PREFIX of some word (the trie node has a
     child for that letter). A wrong path is cut after 1-2 letters instead of
     being explored to the end.
  3. When a node ends a word, the current path is recorded for that word and
     the search continues (the same prefix may belong to a longer word:
     PIXEL / PIXELS).
  One DFS pass finds every word of the list, not one pass per word.

Several paths: a word can be written along more than one path; all of them
are returned, the most direct first (fewest turns), so the straight classic
placement is shown first and `n` (in the app) cycles through the others.

Cost: bounded by `max_paths` per word and by a visited-node budget (about 2200
nodes per ms, so 60 000 nodes ~ 27 ms even for a grid made of one letter), so one
search stays inside one video frame (measured by experiments/b2_path_experiment.py).
`stats.truncated` tells when the budget was hit (some paths may then be missing).

The class has the same interface as search.WordSearch (find_exact / solve),
so solver.py can use either.
"""

from __future__ import annotations

from dataclasses import dataclass

from .grid import DIRECTIONS
from .reader import Reading
from .search import Match, WordResult

STEPS = list(DIRECTIONS.items())          # [(name, (dr, dc)), ...] the 8 neighbours


# ====================================================================== trie
class TrieNode:
    __slots__ = ("children", "word")

    def __init__(self):
        self.children: dict[str, TrieNode] = {}
        self.word: str | None = None          # set when a list word ends here


class Trie:
    def __init__(self, words=()):
        self.root = TrieNode()
        for w in words:
            self.add(w)

    def add(self, word: str) -> None:
        node = self.root
        for ch in word:
            node = node.children.setdefault(ch, TrieNode())
        node.word = word

    def has_prefix(self, prefix: str) -> bool:
        node = self.root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return False
        return True


# ================================================================ path helpers
def turns(path: list[tuple[int, int]]) -> int:
    """Number of direction changes along the path (0 = straight line)."""
    steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])]
    return sum(s != t for s, t in zip(steps, steps[1:]))


def direction_name(path: list[tuple[int, int]]) -> str:
    """Compass name for a straight path, 'PATH' for a bent one."""
    if turns(path) > 0 or len(path) < 2:
        return "PATH"
    step = (path[1][0] - path[0][0], path[1][1] - path[0][1])
    for name, d in STEPS:
        if d == step:
            return name
    return "PATH"


@dataclass
class PathStats:
    nodes: int = 0                 # DFS nodes visited
    truncated: bool = False        # budget hit (some paths may be missing)


# ============================================================== path searcher
class PathSearch:
    def __init__(self, letters: list[str], readings: list[list[Reading]] | None = None,
                 max_paths: int = 30, max_nodes: int = 60_000):
        """letters: rows of the grid (strings). `readings` is accepted for
        compatibility with WordSearch; the tolerant search is not used here
        (every letter must match exactly)."""
        self.letters = letters
        self.R, self.C = len(letters), len(letters[0])
        self.readings = readings
        self.max_paths = max_paths
        self.max_nodes = max_nodes
        self.stats = PathStats()

    # ------------------------------------------------------------ core DFS
    def search(self, words: list[str]) -> dict[str, list[list[tuple[int, int]]]]:
        """{word: [path, ...]} for every word of `words`; paths = cell lists
        from the first to the last letter."""
        trie = Trie(words)
        found: dict[str, list[list[tuple[int, int]]]] = {w: [] for w in words}
        self.stats = PathStats()
        R, C, grid = self.R, self.C, self.letters
        used = [[False] * C for _ in range(R)]
        path: list[tuple[int, int]] = []
        budget = self.max_nodes

        def dfs(r: int, c: int, node: TrieNode) -> None:
            nonlocal budget
            budget -= 1
            self.stats.nodes += 1
            if budget < 0:
                self.stats.truncated = True
                return
            used[r][c] = True
            path.append((r, c))
            if node.word is not None and len(found[node.word]) < self.max_paths:
                found[node.word].append(list(path))
            if node.children:
                for _, (dr, dc) in STEPS:
                    if self.stats.truncated:                  # budget spent: stop at once
                        break
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < R and 0 <= nc < C and not used[nr][nc]:
                        child = node.children.get(grid[nr][nc])
                        if child is not None:                 # prefix still valid
                            dfs(nr, nc, child)
            path.pop()
            used[r][c] = False

        for r in range(R):
            for c in range(C):
                child = trie.root.children.get(grid[r][c])
                if child is not None and not self.stats.truncated:
                    dfs(r, c, child)
        return {w: self._order(w, ps) for w, ps in found.items()}

    @staticmethod
    def _order(word: str, paths: list[list[tuple[int, int]]]):
        """Drop the mirror image of a palindrome path, then sort: fewest
        turns first (the straight placement), then by position."""
        if word == word[::-1]:
            seen, unique = set(), []
            for p in paths:
                key = min(tuple(p), tuple(p[::-1]))
                if key not in seen:
                    seen.add(key)
                    unique.append(p)
            paths = unique
        return sorted(paths, key=lambda p: (turns(p), p))

    # ------------------------------------------- same interface as WordSearch
    def find_exact(self, word: str) -> list[Match]:
        return self._matches(word, self.search([word])[word])

    @staticmethod
    def _matches(word: str, paths) -> list[Match]:
        return [Match(word, p, direction_name(p)) for p in paths]

    def solve(self, words: list[str], duplicates: list[str] = (), tolerant: bool = False,
              max_sub: int = 2) -> list[WordResult]:
        all_paths = self.search(list(words))
        out = []
        for w in words:
            matches = self._matches(w, all_paths[w])
            out.append(WordResult(w, "found" if matches else "not_found", matches,
                                  palindrome=(w == w[::-1]), duplicate_in_list=w in duplicates))
        return out
