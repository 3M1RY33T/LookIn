"""
Keyword search straight from a ZIM's own full-text index, with no ingest.

Most Kiwix ZIMs ship a Xapian full-text index. libzim can query it directly, so
a freshly downloaded ZIM is searchable at once, before the (much slower)
embedding ingest has run — or at all, on a machine too small to embed it.
"""

import os
from typing import Dict, List, Optional

from api.utils import clean_text

_archives: Dict[str, object] = {}

MAX_RESULTS = 50
SNIPPET_CHARS = 300


def open_archive(zim_path: str):
    from libzim.reader import Archive

    key = os.path.abspath(zim_path)
    archive = _archives.get(key)
    if archive is None:
        if not os.path.isfile(key):
            raise FileNotFoundError(f"ZIM file not found: {zim_path}")
        archive = _archives[key] = Archive(key)
    return archive


def search_results(search, start: int, count: int) -> List[str]:
    """Entry paths of a libzim ``Search``'s results.

    libzim 3.x has ``getResults``, yielding path strings; 4.x has
    ``get_results``, yielding ``SearchResult`` objects with a ``.path``.
    """
    get = getattr(search, "get_results", None) or search.getResults
    return [getattr(result, "path", result) for result in get(start, count)]


def search_estimated_matches(search) -> int:
    """Estimated match count (libzim 4.x ``get_estimated_matches``, 3.x ``getEstimatedMatches``)."""
    get = getattr(search, "get_estimated_matches", None) or search.getEstimatedMatches
    return int(get())


def _snippet(archive, path: str) -> Optional[str]:
    try:
        entry = archive.get_entry_by_path(path)
        item = entry.get_item()
        if not item.mimetype.startswith("text/html"):
            return None
        text = clean_text(item.content.tobytes().decode("utf-8", errors="ignore"))
    except Exception:
        return None
    return text[:SNIPPET_CHARS]


def fulltext_search(zim_path: str, query: str, limit: int = 10, snippets: bool = True) -> dict:
    """
    Search one ZIM's built-in full-text index.

    Returns ``{"zim_path", "estimated_matches", "results": [{path, title, snippet}]}``.
    Raises ValueError when the ZIM has no full-text index.
    """
    from libzim.search import Query, Searcher

    if not query or not query.strip():
        raise ValueError("query must not be empty")
    archive = open_archive(zim_path)
    if not archive.has_fulltext_index:
        raise ValueError(
            f"'{os.path.basename(zim_path)}' has no full-text index; ingest it "
            "and use semantic search instead."
        )
    limit = max(1, min(int(limit), MAX_RESULTS))
    search = Searcher(archive).search(Query().set_query(query))
    results: List[dict] = []
    for path in search_results(search, 0, limit):
        try:
            title = archive.get_entry_by_path(path).title
        except Exception:
            title = path
        result = {"path": path, "title": title}
        if snippets:
            result["snippet"] = _snippet(archive, path)
        results.append(result)
    return {
        "zim_path": os.path.abspath(zim_path),
        "estimated_matches": search_estimated_matches(search),
        "results": results,
    }


def read_article(zim_path: str, entry_path: str, max_chars: Optional[int] = None) -> dict:
    """The full cleaned text of one article, by its path inside the ZIM."""
    archive = open_archive(zim_path)
    try:
        entry = archive.get_entry_by_path(entry_path)
    except KeyError:
        raise KeyError(f"No entry '{entry_path}' in {os.path.basename(zim_path)}")
    if entry.is_redirect:
        entry = entry.get_redirect_entry()
    item = entry.get_item()
    if not item.mimetype.startswith("text/html"):
        raise ValueError(f"Entry '{entry_path}' is {item.mimetype}, not an article")
    text = clean_text(item.content.tobytes().decode("utf-8", errors="ignore"))
    truncated = max_chars is not None and len(text) > max_chars
    return {
        "zim_path": os.path.abspath(zim_path),
        "entry_path": entry.path,
        "title": entry.title or entry.path,
        "text": text[:max_chars] if truncated else text,
        "truncated": truncated,
        "length": len(text),
    }
