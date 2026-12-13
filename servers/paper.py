"""The one paper shape both MCP servers return, and the rules for its id."""

import re
from typing import Literal

from pydantic import BaseModel, Field

# New-style arXiv ids (0704.0001 to 2401.15884) and old-style ones (hep-th/9901001),
# each with an optional version such as v2.
_ARXIV_NEW = re.compile(r"^(\d{4}\.\d{4,5})(v\d+)?$")
_ARXIV_OLD = re.compile(r"^([a-z-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?$")


class Paper(BaseModel):
    """One paper, in the same shape whichever server found it."""

    id: str = Field(
        pattern=r"^(arXiv|DOI|CorpusId):\S+$",
        description="arXiv:..., DOI:... or CorpusId:...; Semantic Scholar's API accepts it as is",
    )
    title: str
    authors: list[str]
    year: int | None
    venue: str | None = Field(
        description="Where it was published; for preprints None (arXiv) or 'arXiv.org' (Semantic Scholar)"
    )
    abstract: str | None = Field(description="None when the source has no abstract")
    url: str
    source: Literal["arxiv", "semantic_scholar"]
    citation_count: int | None = Field(description="From Semantic Scholar; None from arXiv")


class PaperLookup(BaseModel):
    """The answer to "look these ids up": the papers found, and the ids that weren't.

    Both servers' lookup tools return this, so a made-up citation shows up plainly in
    `not_found` instead of silently disappearing.
    """

    papers: list[Paper] = Field(description="Papers found, in the order their ids were given")
    not_found: list[str] = Field(
        description="Ids, as given, that match no paper or aren't valid ids"
    )


def arxiv_id(raw: str) -> str:
    """Turn any form of an arXiv id into the bare id, without its version.

    Accepts '2401.15884v2', 'arXiv:2401.15884', 'http://arxiv.org/abs/2401.15884v2'
    and old-style ids such as 'hep-th/9901001v1'.
    """
    s = raw.strip()
    s = re.sub(r"^https?://(export\.)?arxiv\.org/(abs|pdf)/", "", s)
    s = s.removesuffix(".pdf")
    s = re.sub(r"^arxiv:", "", s, flags=re.IGNORECASE)
    for pattern in (_ARXIV_NEW, _ARXIV_OLD):
        if match := pattern.match(s):
            return match.group(1)
    raise ValueError(f"not an arXiv id: {raw!r}")


def make_id(
    *, arxiv: str | None = None, doi: str | None = None, corpus_id: int | str | None = None
) -> str:
    """Pick a paper's id: its arXiv id first, then its DOI, then its Semantic Scholar CorpusId.

    Using the same order everywhere gives a paper found by both servers the same id.
    """
    if arxiv:
        return f"arXiv:{arxiv_id(arxiv)}"
    if doi:
        bare = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", doi.strip(), flags=re.IGNORECASE)
        # DOIs ignore case, so lower-casing them makes duplicates match.
        return f"DOI:{bare.lower()}"
    if corpus_id:
        return f"CorpusId:{corpus_id}"
    raise ValueError("a paper needs an arXiv id, a DOI or a CorpusId")
