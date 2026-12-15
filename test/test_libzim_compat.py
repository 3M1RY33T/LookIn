"""libzim 3.x and 4.x name the by-id entry lookup differently.

libzim 3.x has ``Archive._get_entry_by_id``; 4.x renamed it ``get_entry_by_id``
and dropped the underscore name. Ingest walks entries by id, so with the wrong
name every entry was skipped and ingest failed with "No valid content found".
"""

from api.utils import iterate_articles


class _Item:
    def __init__(self, mimetype, html):
        self.mimetype = mimetype
        self.content = memoryview(html.encode("utf-8"))


class _Entry:
    def __init__(self, path, title, mimetype, html, is_redirect=False):
        self.path, self.title, self.is_redirect = path, title, is_redirect
        self._item = _Item(mimetype, html)

    def get_item(self):
        return self._item


_ENTRIES = [
    _Entry("volcano", "Volcano", "text/html", "<p>A volcano erupts lava.</p>"),
    _Entry("style.css", "", "text/css", "p {}"),
    _Entry("old-volcano", "Old", "text/html", "", is_redirect=True),
    _Entry("glacier", "Glacier", "text/html; charset=utf-8", "<p>Ice moves.</p>"),
]


class _Libzim4Archive:
    """Only the public name, as in libzim 4.x."""

    all_entry_count = len(_ENTRIES)

    def get_metadata(self, key):
        return b"Nature" if key == "Title" else b""

    def get_entry_by_id(self, i):
        return _ENTRIES[i]


class _Libzim3Archive(_Libzim4Archive):
    """Only the underscore name, as in libzim 3.x."""

    get_entry_by_id = None

    def _get_entry_by_id(self, i):
        return _ENTRIES[i]


def _paths(archive, **kwargs):
    return [a["entry_path"] for a in iterate_articles("n.zim", archive=archive, **kwargs)]


def test_libzim4_archive_yields_its_html_articles():
    assert _paths(_Libzim4Archive()) == ["volcano", "glacier"]


def test_libzim3_archive_yields_its_html_articles():
    assert _paths(_Libzim3Archive()) == ["volcano", "glacier"]


def test_entry_ranges_work_with_libzim4():
    assert _paths(_Libzim4Archive(), start=1, stop=4) == ["glacier"]


# Full-text search: libzim 4 renamed Search.getResults / getEstimatedMatches
# to get_results / get_estimated_matches.


class _SearchResult:
    """libzim 4.x yields these instead of path strings."""

    def __init__(self, path):
        self.path = path


class _Search4:
    def get_results(self, start, count):
        return [_SearchResult(p) for p in ["volcano", "glacier"][start:start + count]]

    def get_estimated_matches(self):
        return 2


class _Search3:
    def getResults(self, start, count):  # noqa: N802 - libzim 3.x name
        return ["volcano", "glacier"][start:start + count]

    def getEstimatedMatches(self):  # noqa: N802 - libzim 3.x name
        return 2


def test_search_results_under_both_libzim_names():
    from api.zim_fulltext import search_estimated_matches, search_results

    for search in (_Search4(), _Search3()):
        assert list(search_results(search, 0, 1)) == ["volcano"]
        assert search_estimated_matches(search) == 2
