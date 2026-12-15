from html.parser import HTMLParser

from libzim.reader import Archive


def zim_title(archive) -> str | None:
    """The ZIM's human title, falling back to its Name metadata."""
    for key in ("Title", "Name"):
        try:
            value = archive.get_metadata(key)
        except Exception:
            continue
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="ignore")
        if value:
            return value
    return None


def _entry_by_id(archive):
    """The archive's by-id entry lookup under either libzim name.

    libzim 4.x made it public as ``get_entry_by_id`` and removed
    ``_get_entry_by_id``, the only name libzim 3.x has.
    """
    lookup = getattr(archive, "get_entry_by_id", None) or getattr(
        archive, "_get_entry_by_id", None
    )
    if lookup is None:
        raise AttributeError("this libzim Archive has no by-id entry lookup")
    return lookup


def iterate_articles(zim_path, start: int = 0, stop: int | None = None, archive=None):
    """
    Iterate over the HTML articles in a ZIM file.

    Walks entries by id with ``all_entry_count`` and the by-id lookup, which
    libzim 3.x names ``_get_entry_by_id`` and libzim 4.x ``get_entry_by_id``
    (see ``_entry_by_id``).  Only text/html entries are yielded; CSS,
    JavaScript, images, JSON and internal metadata entries are skipped.

    ``start``/``stop`` restrict the walk to a range of entry ids, so parallel
    ingest workers can each take a slice of the same archive and the slices
    concatenate to exactly the serial order. ``archive`` lets a worker reuse
    the Archive it already opened.

    Each article carries ``entry_path``, the entry's path inside the ZIM, so a
    search hit can be traced back to the full article (``get_article``).
    """
    archive = archive if archive is not None else Archive(zim_path)
    title = zim_title(archive)
    stop = archive.all_entry_count if stop is None else min(stop, archive.all_entry_count)
    # Resolved outside the per-entry try: a missing lookup must fail loudly,
    # not skip every entry.
    entry_by_id = _entry_by_id(archive)

    for i in range(start, stop):
        try:
            entry = entry_by_id(i)
        except Exception:
            continue

        if entry.is_redirect:
            continue

        try:
            item = entry.get_item()

            if not item.mimetype.startswith("text/html"):
                continue

            content = item.content.tobytes().decode("utf-8", errors="ignore")

            yield {
                "title": entry.title or entry.path,
                "text": content,
                "zim_title": title,
                "zim_path": zim_path,
                "entry_path": entry.path,
            }

        except Exception:
            continue


# Elements whose content is never prose: code the browser runs, styling, and
# markup that only renders as graphics. The regex cleaner kept all of it, so a
# page's inline JavaScript and CSS were embedded and keyword-indexed as text.
_SKIPPED_ELEMENTS = frozenset({"script", "style", "noscript", "template", "svg", "math"})


class _TextExtractor(HTMLParser):
    """Collect the text of an HTML document, skipping non-prose elements."""

    def __init__(self):
        # convert_charrefs decodes &amp;, &lt;, &#8217; ... in text, which the
        # regex cleaner left as literal entity strings.
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIPPED_ELEMENTS:
            self._skip_depth += 1
        # Every tag boundary separates words, as the regex cleaner's " " did,
        # so "<td>a</td><td>b</td>" stays two words.
        self._parts.append(" ")

    def handle_startendtag(self, tag, attrs):
        self._parts.append(" ")

    def handle_endtag(self, tag):
        if tag in _SKIPPED_ELEMENTS and self._skip_depth:
            self._skip_depth -= 1
        self._parts.append(" ")

    def handle_data(self, data):
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        return "".join(self._parts)


def clean_text(text):
    """
    Plain text of an HTML document: tags removed, entities decoded, the bodies
    of script/style (and other non-prose) elements dropped, whitespace
    collapsed to single spaces.
    """
    parser = _TextExtractor()
    parser.feed(text)
    parser.close()
    return " ".join(parser.text().split())
