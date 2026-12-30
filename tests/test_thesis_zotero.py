import sys
from io import BytesIO
from urllib.error import URLError

import pytest

pytest.importorskip("bibtexparser", reason="uv run --group thesis pytest")
from paper.shared import zotero


@pytest.fixture
def run(monkeypatch, tmp_path):
    bib = tmp_path / "ref.bib"
    bib.write_text("% existing\n", encoding="utf-8")
    monkeypatch.setattr(zotero, "BIB", bib)

    def fetch(doi="10.1234/test", count=1, key="Test2025"):
        def request(url, timeout):
            if count is None:
                raise URLError("offline")
            result = BytesIO(
                (f"@article{{original, title={{Title}}, doi={{{doi}}}, "
                 "file={private-path}, abstract={private-text}}").encode()
            )
            result.headers = {"Total-Results": str(count)}
            return result

        monkeypatch.setattr(zotero, "urlopen", request)
        monkeypatch.setattr(sys, "argv", ["zotero.py", "Title", "--key", key])
        zotero.main()

    return fetch, bib


def test_append_once_without_private_fields(run):
    fetch, bib = run
    fetch()
    text = bib.read_text(encoding="utf-8")
    assert text.startswith("% existing\n")
    assert "@article{Test2025," in text
    assert "private" not in text
    fetch(doi="10.1234/TEST", key="OtherKey")
    assert bib.read_text(encoding="utf-8") == text
    with pytest.raises(SystemExit):
        fetch(doi="10.1234/other")
    assert bib.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("count", [0, 2, None])
def test_no_write_on_ambiguous_or_failed_lookup(run, count):
    fetch, bib = run
    with pytest.raises(SystemExit):
        fetch(count=count)
    assert bib.read_text(encoding="utf-8") == "% existing\n"
