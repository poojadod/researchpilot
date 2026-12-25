"""Semantic Scholar answered from recorded papers, for the CI eval (step 6.2).

A real run's searches change over time, and Semantic Scholar often answers 429, so an
eval that searched the live site could pass or fail for reasons that have nothing to do
with our code. ReplayScholarClient answers the same three calls as ScholarClient
(search, most_cited, get_papers) from papers recorded by scripts/record_questions.py.

The model never writes exactly the same search twice, so answers aren't looked up by
query. Each recording is a pool: every paper real searches returned for one question,
over several runs. A search is answered from the pool:

    search:      papers sharing at least half the search's words, most shared first
                 (a word in the title counts twice), ties broken by citations.
    most_cited:  papers whose title or abstract has the topic as a whole phrase,
                 most cited first.
    get_papers:  by id, in any form ScholarClient accepts.

The same search always gets the same answer. Recordings hold Semantic Scholar's ids,
titles, years, citation counts and links, never its abstracts: an abstract and the
authors come from arXiv (free to reuse, CC0) when the paper has an arXiv id.
"""

import json
import math
import re
from pathlib import Path
from typing import Self

from servers.paper import Paper, PaperLookup
from servers.scholar_client import MAX_SEARCH_RESULTS, lookup_id

RECORDINGS = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "recorded"

# Words too common to say what a search is about.
STOP_WORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "into", "is", "it", "of", "on", "or", "that", "the", "their", "to", "what", "when", "which", "with", "via", "do", "does", "can", "using", "use"]
)


def words(text: str | None) -> list[str]:
    """The words of a text in lower case: letters and digits only, so "Mixture-of-Experts" is 3 words."""
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def search_words(text: str) -> set[str]:
    """The words of a search that say what it's about."""
    return set(words(text)) - STOP_WORDS


class ReplayScholarClient:
    """Answers search, most_cited and get_papers from recorded papers, like ScholarClient."""

    def __init__(self, recordings: Path = RECORDINGS) -> None:
        self.papers: dict[str, Paper] = {}
        for path in sorted(recordings.glob("*.json")):
            for item in json.loads(path.read_text())["papers"]:
                paper = Paper.model_validate(item)
                self.papers.setdefault(paper.id, paper)
        if not self.papers:
            raise FileNotFoundError(f"no recorded papers in {recordings}")
        # Each paper's words, worked out once.
        self._title = {pid: set(words(p.title)) for pid, p in self.papers.items()}
        self._abstract = {pid: set(words(p.abstract)) for pid, p in self.papers.items()}
        self._text = {pid: " " + " ".join(words(f"{p.title} {p.abstract or ''}")) + " " for pid, p in self.papers.items()}

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    async def aclose(self) -> None:
        return None

    def _citations(self, pid: str) -> int:
        return self.papers[pid].citation_count or 0

    async def search(self, query: str, max_results: int = 10) -> list[Paper]:
        """Recorded papers sharing at least half the search's words, best match first."""
        query = query.strip()
        if not query:
            raise ValueError("the search query is empty")
        max_results = max(1, min(max_results, MAX_SEARCH_RESULTS))
        wanted = search_words(query)
        if not wanted:
            return []
        needed = max(1, math.ceil(len(wanted) / 2))
        scored = []
        for pid in self.papers:
            in_title = wanted & self._title[pid]
            in_abstract = (wanted & self._abstract[pid]) - in_title
            if len(in_title) + len(in_abstract) >= needed:
                scored.append((2 * len(in_title) + len(in_abstract), self._citations(pid), pid))
        scored.sort(key=lambda s: (-s[0], -s[1], s[2]))
        return [self.papers[pid] for _, _, pid in scored[:max_results]]

    async def most_cited(self, topic: str, max_results: int = 15) -> list[Paper]:
        """Recorded papers with the topic as a whole phrase in the title or abstract, most cited first."""
        topic = topic.strip().strip('"').strip()
        if not topic:
            raise ValueError("the topic is empty")
        max_results = max(1, min(max_results, MAX_SEARCH_RESULTS))
        phrase = " " + " ".join(words(topic)) + " "
        found = [pid for pid in self.papers if phrase.strip() and phrase in self._text[pid]]
        found.sort(key=lambda pid: (-self._citations(pid), pid))
        return [self.papers[pid] for pid in found[:max_results]]

    async def resolve(self, ids: list[str]) -> dict[str, Paper | None]:
        """Each id as given, with its recorded paper or None, like ScholarClient.resolve.

        The CI eval scores with this lookup, so a cited id outside the recordings counts as
        made up: the pipeline could only have found it in a recorded search result.
        """
        return {raw: self.papers.get(lookup_id(raw)) for raw in dict.fromkeys(ids)}

    async def get_papers(self, ids: list[str]) -> PaperLookup:
        """Look recorded papers up by id; ids that match none are reported in not_found."""
        papers: dict[str, Paper] = {}
        not_found: list[str] = []
        for raw in ids:
            paper = self.papers.get(lookup_id(raw))
            if paper is None:
                not_found.append(raw)
            else:
                papers.setdefault(paper.id, paper)
        return PaperLookup(papers=list(papers.values()), not_found=not_found)
