"""
LookIn's offline search, served over the Model Context Protocol.

    lookin mcp                        # stdio, for Claude Desktop, Cursor, ...
    lookin mcp --http                 # streamable HTTP at /mcp (opt-in)
    lookin-mcp                        # same as `lookin mcp` (what `uvx lookin-mcp` runs)

Every tool is read-only: agents can search, read articles and list what is
installed, but cannot ingest, delete, download or change configuration.

Over stdio, stdout *is* the JSON-RPC channel, so anything this process prints
must go to stderr. The retrieval trace is redirected at startup, and the SDK's
stdio transport diverts fd 1 to stderr while it runs.

The MCP SDK is a core dependency of ``lookin-mcp`` since 0.4.2.
"""

import os
import sys
import threading
from collections import OrderedDict
from typing import Optional

try:
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations
except ImportError as exc:  # pragma: no cover - exercised only without the MCP SDK
    raise ImportError(
        "The MCP server needs the MCP SDK: pip install --upgrade lookin-mcp"
    ) from exc

from api import retrieval_trace
from api.env import getenv
from api.chunk_store import STORE_FORMAT_VERSION

DEFAULT_MAX_LOADED = 3
DEFAULT_HTTP_HOST = "127.0.0.1"
DEFAULT_HTTP_PORT = 8765
MAX_TOP_K = 50

INSTRUCTIONS = """\
LookIn searches offline knowledge bases built from ZIM files (Wikipedia, \
DevDocs, Stack Exchange and other Kiwix archives) on this machine, with no \
network access.

- list_collections: which ingested collections and raw ZIM files exist.
- search: hybrid semantic + keyword search over an ingested collection.
- zim_fulltext_search: keyword search using a ZIM's own index, no ingest needed.
- get_article: the full text of an article a search hit came from.
"""

READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)


class CollectionCache:
    """
    The loaded collections, least recently used evicted first.

    Each loaded collection holds its vector index (memory-mapped) and its
    keyword postings, so a server answering over many collections keeps only
    the ``max_loaded`` most recently searched in memory.
    """

    def __init__(self, max_loaded: int = DEFAULT_MAX_LOADED):
        self.max_loaded = max(1, int(max_loaded))
        self._loaded: "OrderedDict[str, tuple]" = OrderedDict()
        self._lock = threading.Lock()
        self.default: Optional[str] = None

    def get(self, name: str) -> tuple:
        from api.vectordb import index_exists, load_pair

        with self._lock:
            pair = self._loaded.get(name)
            if pair is not None:
                self._loaded.move_to_end(name)
                return pair
        if not index_exists(name):
            raise ToolError(
                f"No ingested collection named '{name}'. Call list_collections to "
                "see what exists."
            )
        pair = load_pair(name)
        with self._lock:
            self._loaded[name] = pair
            self._loaded.move_to_end(name)
            while len(self._loaded) > self.max_loaded:
                self._loaded.popitem(last=False)
            if self.default is None:
                self.default = name
        return pair

    def loaded(self) -> list:
        with self._lock:
            return list(self._loaded)


def _databases() -> list:
    from api.vectordb import list_databases

    return [d for d in list_databases(".") if d["complete"]]


def _installed_zims() -> list:
    """Installed ZIM files from the manifest, without rescanning (read-only)."""
    from api.zim_downloader import MANIFEST_FILE

    if not os.path.exists(MANIFEST_FILE):
        return []
    import json

    try:
        with open(MANIFEST_FILE) as handle:
            installed = json.load(handle).get("installed", {})
    except (OSError, ValueError):
        return []
    return [
        {"id": fid, "title": info.get("title") or fid, "path": os.path.abspath(info["path"])}
        for fid, info in sorted(installed.items())
        if info.get("path") and os.path.exists(info["path"])
    ]


def _resolve_zim(zim: str) -> str:
    """A ZIM given by manifest id or by path. Only .zim files are opened."""
    for entry in _installed_zims():
        if zim in (entry["id"], entry["path"]):
            return entry["path"]
    path = os.path.abspath(os.path.expanduser(zim))
    if not path.endswith(".zim"):
        raise ToolError(f"'{zim}' is not an installed ZIM id or a .zim path")
    if not os.path.isfile(path):
        raise ToolError(f"ZIM file not found: {zim}")
    return path


def create_server(max_loaded: int = DEFAULT_MAX_LOADED, embedder=None) -> MCPServer:
    """
    Build the MCP server. ``embedder`` is created lazily on the first semantic
    search unless one is supplied (tests pass a shared one).
    """
    collections = CollectionCache(max_loaded)
    embedder_lock = threading.Lock()
    state = {"embedder": embedder}

    def get_embedder():
        with embedder_lock:
            if state["embedder"] is None:
                from api.embedder import Embedder

                state["embedder"] = Embedder()
            return state["embedder"]

    def default_collection() -> str:
        if collections.default:
            return collections.default
        try:
            from api.zim_collections import get_active_collection

            active = get_active_collection()
            if active:
                from api.vectordb import index_exists

                name = f"{active['id']}_db"
                if index_exists(name):
                    return name
        except Exception:
            pass
        databases = _databases()
        if len(databases) == 1:
            return databases[0]["name"]
        names = ", ".join(d["name"] for d in databases) or "none"
        raise ToolError(
            f"No collection given and no default; pass collection= one of: {names}"
        )

    server = MCPServer(name="lookin", instructions=INSTRUCTIONS)

    @server.tool(annotations=READ_ONLY)
    def list_collections() -> dict:
        """
        List what can be searched: ingested collections (for `search`) and
        installed ZIM files (for `zim_fulltext_search` and `get_article`).
        """
        from api.chunk_store import ChunkStore

        databases = []
        for db in _databases():
            info = {"name": db["name"], "loaded": db["name"] in collections.loaded()}
            try:
                store = ChunkStore.read(db["name"])
                info["chunks"] = len(store)
                # The format version alone is not enough: a store can be
                # format 3 yet hold records written before entry_path existed.
                info["supports_get_article"] = bool(
                    store.format_version >= STORE_FORMAT_VERSION
                    and len(store)
                    and (store.metadata[0] or {}).get("entry_path")
                )
            except Exception as exc:
                info["error"] = str(exc)
            databases.append(info)
        zims = []
        for zim in _installed_zims():
            entry = dict(zim)
            try:
                from api.zim_fulltext import open_archive

                entry["has_fulltext_index"] = bool(open_archive(zim["path"]).has_fulltext_index)
            except Exception as exc:
                entry["error"] = str(exc)
            zims.append(entry)
        return {
            "collections": databases,
            "zim_files": zims,
            "default_collection": collections.default,
        }

    @server.tool(annotations=READ_ONLY)
    def load_collection(name: str) -> dict:
        """
        Load an ingested collection and make it the default for `search`.
        Searching a collection loads it automatically; this only pre-warms it.
        """
        db, bm25 = collections.get(name)
        collections.default = name
        return {
            "name": name,
            "chunks": len(db.texts),
            "keyword_index": bm25 is not None,
            "loaded": collections.loaded(),
        }

    @server.tool(annotations=READ_ONLY)
    def search(query: str, collection: Optional[str] = None, top_k: int = 5) -> dict:
        """
        Hybrid semantic + keyword search over an ingested offline collection.

        Returns passages with their source article. Pass a result's `zim_path`
        and `entry_path` to `get_article` for the whole article. An empty result
        with `abstained: true` means nothing relevant was found.
        """
        from api.retrieval import retrieve

        if not query or not query.strip():
            raise ToolError("query must not be empty")
        name = collection or default_collection()
        db, bm25 = collections.get(name)
        top_k = max(1, min(int(top_k), MAX_TOP_K))
        # No query cache: it is keyed on the query alone, and this server
        # answers for several collections at once.
        outcome, mode = retrieve(
            query,
            top_k,
            db=db,
            bm25=bm25,
            embedder=get_embedder(),
            cache=None,
            allow_web=False,
            detailed=True,
        )
        results = []
        for candidate in outcome.candidates[:top_k]:
            meta = {}
            if not candidate.is_web and 0 <= candidate.index < len(db.metadata):
                meta = db.metadata[candidate.index] or {}
            results.append(
                {
                    "chunk_id": candidate.index,
                    "text": candidate.text,
                    "article_title": meta.get("article_title"),
                    "zim_title": meta.get("zim_title"),
                    "zim_path": meta.get("zim_path"),
                    "entry_path": meta.get("entry_path"),
                    "score": round(candidate.rrf_score, 6),
                    "cosine": None if candidate.cosine is None else round(candidate.cosine, 4),
                }
            )
        return {
            "collection": name,
            "search_mode": mode,
            "abstained": outcome.abstained,
            "reason": outcome.reason,
            "results": results,
        }

    @server.tool(annotations=READ_ONLY)
    def get_article(
        zim_path: Optional[str] = None,
        entry_path: Optional[str] = None,
        collection: Optional[str] = None,
        chunk_id: Optional[int] = None,
        max_chars: int = 20000,
    ) -> dict:
        """
        The full text of one article. Give either `zim_path` + `entry_path`
        (from a `search` or `zim_fulltext_search` hit), or `collection` +
        `chunk_id` from a `search` hit.
        """
        from api.zim_fulltext import read_article

        if entry_path is None:
            if collection is None or chunk_id is None:
                raise ToolError("Give zim_path and entry_path, or collection and chunk_id.")
            db, _ = collections.get(collection)
            if not 0 <= chunk_id < len(db.metadata):
                raise ToolError(f"chunk_id {chunk_id} is out of range for '{collection}'")
            meta = db.metadata[chunk_id] or {}
            entry_path = meta.get("entry_path")
            zim_path = meta.get("zim_path")
            if not entry_path:
                raise ToolError(
                    f"Collection '{collection}' was ingested before article paths "
                    "were recorded, so its hits cannot be traced to an article. "
                    "Re-ingest it to enable get_article."
                )
        if not zim_path:
            raise ToolError("zim_path is required with entry_path")
        max_chars = max(1, min(int(max_chars), 200000))
        try:
            return read_article(_resolve_zim(zim_path), entry_path, max_chars=max_chars)
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise ToolError(str(exc).strip("'\"")) from exc

    @server.tool(annotations=READ_ONLY)
    def zim_fulltext_search(query: str, zim: Optional[str] = None, limit: int = 10) -> dict:
        """
        Keyword search using a ZIM file's own built-in full-text index. Works on
        any installed ZIM immediately, without ingesting it. `zim` is an
        installed ZIM id or path; omit it to search every installed ZIM.
        """
        from api.zim_fulltext import fulltext_search, open_archive

        if zim:
            try:
                return {"searches": [fulltext_search(_resolve_zim(zim), query, limit)]}
            except (ValueError, FileNotFoundError) as exc:
                raise ToolError(str(exc)) from exc
        searches, skipped = [], []
        for entry in _installed_zims():
            try:
                if not open_archive(entry["path"]).has_fulltext_index:
                    skipped.append(entry["id"])
                    continue
                searches.append(fulltext_search(entry["path"], query, limit))
            except Exception:
                skipped.append(entry["id"])
        if not searches and not skipped:
            raise ToolError("No ZIM files are installed; pass zim= a .zim path.")
        return {"searches": searches, "skipped": skipped}

    server.collections = collections  # for tests and diagnostics
    return server


PRIVACY_WARNING = """\
WARNING: serving LookIn's MCP tools over HTTP at {url}
  Anyone who can reach this address can search your offline collections and
  read their articles. There is no authentication. Keep the default host
  (127.0.0.1) unless you understand who else can connect.
"""


def main(argv=None, prog: str = "lookin mcp") -> None:
    import argparse

    parser = argparse.ArgumentParser(prog=prog)
    add_arguments(parser)
    run(parser.parse_args(argv))


def add_arguments(parser) -> None:
    parser.add_argument(
        "--data-dir",
        help="Directory holding the collections (default: the current directory)",
    )
    parser.add_argument(
        "--max-loaded",
        type=int,
        default=int(
            getenv(
                "LOOKIN_MCP_MAX_LOADED",
                "TENSOR_SERVE_MCP_MAX_LOADED",
                default=str(DEFAULT_MAX_LOADED),
            )
        ),
        help=f"Collections kept loaded at once (default: {DEFAULT_MAX_LOADED})",
    )
    parser.add_argument(
        "--http",
        action="store_true",
        help="Serve streamable HTTP at /mcp instead of stdio (no authentication)",
    )
    parser.add_argument("--host", default=DEFAULT_HTTP_HOST, help="HTTP host (with --http)")
    parser.add_argument(
        "--port", type=int, default=DEFAULT_HTTP_PORT, help="HTTP port (with --http)"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Trace retrieval steps to stderr"
    )


def run(args) -> None:
    # stdout belongs to the protocol in stdio mode; keep diagnostics off it in
    # both modes so the two behave alike.
    retrieval_trace.set_default_stream(sys.stderr)
    if args.verbose:
        os.environ[retrieval_trace.VERBOSE_ENV] = "1"
    if args.data_dir:
        os.chdir(os.path.expanduser(args.data_dir))

    server = create_server(max_loaded=args.max_loaded)
    if args.http:
        url = f"http://{args.host}:{args.port}/mcp"
        print(PRIVACY_WARNING.format(url=url), file=sys.stderr, flush=True)
        server.run("streamable-http", host=args.host, port=args.port, streamable_http_path="/mcp")
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
