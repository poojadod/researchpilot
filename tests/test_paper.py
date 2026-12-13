"""Tests for servers/paper.py: the Paper model and the id rules (D18)."""

import pytest
from pydantic import ValidationError

from servers.paper import Paper, arxiv_id, make_id


# parametrize runs the same test once per (input, expected) pair.
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2401.15884", "2401.15884"),
        ("2401.15884v2", "2401.15884"),  # the version is removed
        ("arXiv:2401.15884", "2401.15884"),
        ("ARXIV:2401.15884", "2401.15884"),  # the prefix ignores case
        ("  2401.15884  ", "2401.15884"),  # spaces around it are ignored
        ("0704.0001", "0704.0001"),  # the oldest new-style ids have 4 digits after the dot
        ("http://arxiv.org/abs/1706.03762v7", "1706.03762"),
        ("https://arxiv.org/pdf/1706.03762v7.pdf", "1706.03762"),
        ("https://export.arxiv.org/abs/1706.03762", "1706.03762"),
        ("hep-th/9901001v1", "hep-th/9901001"),  # old-style id
        ("math.GT/0309136", "math.GT/0309136"),  # old-style id with a subject class
    ],
)
def test_arxiv_id_accepts_every_common_form(raw: str, expected: str) -> None:
    assert arxiv_id(raw) == expected


@pytest.mark.parametrize("raw", ["not-an-id", "", "1706", "DOI:10.1000/abc"])
def test_arxiv_id_rejects_what_isnt_an_arxiv_id(raw: str) -> None:
    with pytest.raises(ValueError):
        arxiv_id(raw)


def test_make_id_prefers_arxiv_then_doi_then_corpus_id() -> None:
    assert make_id(arxiv="1706.03762v7", doi="10.1/x", corpus_id=1) == "arXiv:1706.03762"
    assert make_id(doi="10.1/x", corpus_id=1) == "DOI:10.1/x"
    assert make_id(corpus_id=13756489) == "CorpusId:13756489"


def test_make_id_needs_at_least_one_id() -> None:
    with pytest.raises(ValueError):
        make_id()


@pytest.mark.parametrize(
    ("doi", "expected"),
    [
        ("https://doi.org/10.18653/V1/2020.ACL-MAIN.1", "DOI:10.18653/v1/2020.acl-main.1"),
        ("doi:10.1000/AbC", "DOI:10.1000/abc"),
        ("10.1000/abc", "DOI:10.1000/abc"),
    ],
)
def test_make_id_strips_doi_links_and_lower_cases(doi: str, expected: str) -> None:
    assert make_id(doi=doi) == expected


def _paper(**changes: object) -> dict[str, object]:
    """The fields of a valid Paper, with any changes a test wants."""
    fields: dict[str, object] = {
        "id": "arXiv:1706.03762",
        "title": "Attention Is All You Need",
        "authors": ["Ashish Vaswani"],
        "year": 2017,
        "venue": None,
        "abstract": None,
        "url": "https://arxiv.org/abs/1706.03762",
        "source": "arxiv",
        "citation_count": None,
    }
    return fields | changes


def test_paper_converts_a_year_given_as_text() -> None:
    assert Paper(**_paper(year="2017")).year == 2017


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "1706.03762"},  # no prefix
        {"year": "last year"},  # not a number
        {"source": "google"},  # not one of our two sources
    ],
)
def test_paper_rejects_bad_data(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Paper(**_paper(**bad))
