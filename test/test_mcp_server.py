"""
The MCP server end to end: a real ZIM built with libzim's writer, ingested into
two collections, served in-process and over a real stdio subprocess.
"""

import json
import os
import sys
from pathlib import Path

import anyio
import pytest

pytest.importorskip("mcp")

from libzim.writer import Creator, Hint, Item, StringProvider  # noqa: E402
from mcp import Client, StdioServerParameters  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

ARTICLES = {
    "volcano": (
        "Volcanoes",
        "<html><head><style>p { color: red }</style><script>var x = 1;</script></head>"
        "<body><h1>Volcanoes</h1><p>A volcano is a rupture in the crust of a planet "
        "through which lava, volcanic ash and gases escape from a magma chamber. "
        "Basaltic eruptions are effusive; andesitic magma erupts explosively.</p></body></html>",
    ),
    "glacier": (
        "Glaciers",
        "<html><body><h1>Glaciers</h1><p>A glacier is a persistent body of dense ice "
        "that moves under its own weight. Glaciers carve fjords and cirques and "
        "store most of the planet's fresh water.</p></body></html>",
    ),
    "photosynthesis": (
        "Photosynthesis",
        "<html><body><h1>Photosynthesis</h1><p>Photosynthesis converts light energy "
        "into chemical energy in chloroplasts, producing glucose and releasing "
        "oxygen &amp; water vapour.</p></body></html>",
    ),
}


class _Article(Item):
    def __init__(self, path, title, html):
        super().__init__()
        self._path, self._title, self._html = path, title, html

    def get_path(self):
        return self._path

    def get_title(self):
        return self._title

    def get_mimetype(self):
        return "text/html"

    def get_contentprovider(self):
        return StringProvider(self._html)

    def get_hints(self):
        return {Hint.FRONT_ARTICLE: True}


def _build_zim(path: Path, articles: dict, title: str) -> Path:
    with Creator(str(path)).config_indexing(True, "eng") as creator:
        creator.set_mainpath(next(iter(articles)))
        for entry_path, (article_title, html) in articles.items():
            creator.add_item(_Article(entry_path, article_title, html))
        creator.add_metadata("Title", title)
        creator.add_metadata("Language", "eng")
    return path


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """Two ingested collections plus a manifest, in a scratch working directory."""
    from api.embedder import Embedder
    from api.ingest import run_ingestion

    root = tmp_path_factory.mktemp("mcp")
    nature = _build_zim(root / "nature.zim", ARTICLES, "Nature")
    other = _build_zim(
        root / "kitchen.zim",
        {
            "bread": (
                "Bread",
                "<html><body><p>Bread is baked from a dough of flour and water, "
                "leavened with yeast or sourdough starter.</p></body></html>",
            )
        },
        "Kitchen",
    )
    previous = os.getcwd()
    os.chdir(root)
    try:
        run_ingestion(str(nature), "nature_db", workers=1)
        run_ingestion(str(other), "kitchen_db", workers=2)
        (root / "zim_manifest.json").write_text(
            json.dumps(
                {
                    "installed": {
                        "nature": {"id": "nature", "path": str(nature), "title": "Nature"},
                        "kitchen": {"id": "kitchen", "path": str(other), "title": "Kitchen"},
                    }
                }
            )
        )
        yield {"root": root, "nature": nature, "kitchen": other, "embedder": Embedder()}
    finally:
        os.chdir(previous)


@pytest.fixture
def in_workspace(workspace, monkeypatch):
    monkeypatch.chdir(workspace["root"])
    return workspace


def _call(server, name, arguments=None):
    async def go():
        async with Client(server) as client:
            return await client.call_tool(name, arguments or {})

    return anyio.run(go)


def _payload(result):
    assert not result.is_error, result.content
    return result.structured_content or json.loads(result.content[0].text)


def _server(workspace, max_loaded=3):
    from api.mcp_server import create_server

    return create_server(max_loaded=max_loaded, embedder=workspace["embedder"])


def test_parallel_ingest_matches_serial(in_workspace, tmp_path, monkeypatch):
    from api.chunk_store import ChunkStore
    from api.ingest import run_ingestion

    monkeypatch.chdir(tmp_path)
    run_ingestion(str(in_workspace["nature"]), "serial", workers=1)
    run_ingestion(str(in_workspace["nature"]), "parallel", workers=3)
    serial, parallel = ChunkStore.read("serial"), ChunkStore.read("parallel")
    assert len(serial) == len(parallel) >= 3
    assert serial.texts == parallel.texts
    assert serial.metadata == parallel.metadata


def test_tools_are_listed_and_read_only(in_workspace):
    async def go():
        async with Client(_server(in_workspace)) as client:
            return (await client.list_tools()).tools

    tools = {tool.name: tool for tool in anyio.run(go)}
    assert set(tools) == {
        "search",
        "get_article",
        "list_collections",
        "load_collection",
        "zim_fulltext_search",
    }
    assert all(tool.annotations.read_only_hint for tool in tools.values())


def test_list_collections(in_workspace):
    data = _payload(_call(_server(in_workspace), "list_collections"))
    names = {c["name"]: c for c in data["collections"]}
    assert set(names) == {"nature_db", "kitchen_db"}
    assert names["nature_db"]["chunks"] >= 3
    assert names["nature_db"]["supports_get_article"] is True
    assert {z["id"] for z in data["zim_files"]} == {"nature", "kitchen"}
    assert all(z["has_fulltext_index"] for z in data["zim_files"])


def test_search_two_collections_and_lru(in_workspace):
    server = _server(in_workspace, max_loaded=1)

    nature = _payload(
        _call(server, "search", {"query": "volcano magma lava eruption", "collection": "nature_db"})
    )
    assert nature["results"], nature
    top = nature["results"][0]
    assert top["article_title"] == "Volcanoes"
    assert top["entry_path"] == "volcano"
    # Script and style bodies never reach the index.
    assert all("var x" not in r["text"] and "color: red" not in r["text"] for r in nature["results"])

    kitchen = _payload(
        _call(server, "search", {"query": "bread dough yeast flour", "collection": "kitchen_db"})
    )
    assert kitchen["results"][0]["article_title"] == "Bread"
    # max_loaded=1: loading the second collection evicted the first.
    assert server.collections.loaded() == ["kitchen_db"]


def test_search_unknown_collection_is_a_tool_error(in_workspace):
    result = _call(_server(in_workspace), "search", {"query": "x", "collection": "nope_db"})
    assert result.is_error
    assert "No ingested collection named 'nope_db'" in result.content[0].text


def test_get_article_from_search_hit(in_workspace):
    server = _server(in_workspace)
    hit = _payload(
        _call(server, "search", {"query": "glacier ice fjords", "collection": "nature_db"})
    )["results"][0]

    by_path = _payload(
        _call(server, "get_article", {"zim_path": hit["zim_path"], "entry_path": hit["entry_path"]})
    )
    assert by_path["title"] == "Glaciers"
    assert "persistent body of dense ice" in by_path["text"]

    by_chunk = _payload(
        _call(server, "get_article", {"collection": "nature_db", "chunk_id": hit["chunk_id"]})
    )
    assert by_chunk["text"] == by_path["text"]


def test_get_article_refuses_collections_without_entry_paths(in_workspace, tmp_path, monkeypatch):
    """A collection ingested before entry_path existed gets a re-ingest message."""
    import shutil

    from api.chunk_store import ChunkStore, clear_cache

    for suffix in (".chunks", ".bm25", ".faiss_flat.index"):
        shutil.copy(in_workspace["root"] / f"nature_db{suffix}", tmp_path / f"old_db{suffix}")
    monkeypatch.chdir(tmp_path)
    store = ChunkStore.read("old_db")
    legacy_meta = [{k: v for k, v in m.items() if k != "entry_path"} for m in store.metadata]
    ChunkStore(list(store.texts), legacy_meta).save("old_db")
    clear_cache()

    server = _server(in_workspace)
    assert _payload(_call(server, "search", {"query": "volcano magma lava eruption", "collection": "old_db"}))["results"]
    listed = {c["name"]: c for c in _payload(_call(server, "list_collections"))["collections"]}
    assert listed["old_db"]["supports_get_article"] is False
    result = _call(server, "get_article", {"collection": "old_db", "chunk_id": 0})
    assert result.is_error
    assert "Re-ingest" in result.content[0].text


def test_zim_fulltext_search_needs_no_ingest(in_workspace):
    server = _server(in_workspace)
    one = _payload(_call(server, "zim_fulltext_search", {"query": "photosynthesis", "zim": "nature"}))
    hits = one["searches"][0]["results"]
    assert hits[0]["path"] == "photosynthesis"
    assert hits[0]["title"] == "Photosynthesis"
    assert "oxygen & water" in hits[0]["snippet"]

    every = _payload(_call(server, "zim_fulltext_search", {"query": "sourdough"}))
    found = {h["path"] for s in every["searches"] for h in s["results"]}
    assert found == {"bread"}


def test_zim_fulltext_search_rejects_non_zim_paths(in_workspace):
    result = _call(_server(in_workspace), "zim_fulltext_search", {"query": "x", "zim": "/etc/passwd"})
    assert result.is_error
    assert "not an installed ZIM" in result.content[0].text


def test_stdio_subprocess_keeps_stdout_clean_with_verbose(in_workspace):
    """
    Over stdio, stdout is the JSON-RPC channel: with the retrieval trace on, a
    single stray line would break the session. The trace must land on stderr.
    """
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "cli", "mcp", "--verbose"],
        cwd=str(in_workspace["root"]),
        env={**os.environ, "PYTHONPATH": str(ROOT), "TQDM_DISABLE": "1"},
    )

    async def go():
        async with Client(params) as client:
            tools = (await client.list_tools()).tools
            result = await client.call_tool(
                "search", {"query": "volcano lava", "collection": "nature_db"}
            )
            return tools, result

    # The trace prints one line per retrieval stage; had any reached stdout,
    # the client would have failed to parse the response to this call.
    tools, result = anyio.run(go)
    assert len(tools) == 5
    assert _payload(result)["results"][0]["entry_path"] == "volcano"


def test_stdio_client_sees_the_server_named_lookin(in_workspace):
    """The launch name: clients list this server as `lookin`, not `tensor-serve`."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "lookin", "mcp"],
        cwd=str(in_workspace["root"]),
        env={**os.environ, "PYTHONPATH": str(ROOT), "TQDM_DISABLE": "1"},
    )

    async def go():
        async with Client(params) as client:
            await client.list_tools()
            return client.server_info

    info = anyio.run(go)
    assert info is not None
    assert info.name == "lookin"


def test_lookin_mcp_entry_point_starts_the_mcp_server(in_workspace):
    """`lookin-mcp` (what `uvx lookin-mcp` runs, per server.json) is `lookin mcp`."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-c", "import lookin; lookin.mcp_main()"],
        cwd=str(in_workspace["root"]),
        env={**os.environ, "PYTHONPATH": str(ROOT), "TQDM_DISABLE": "1"},
    )

    async def go():
        async with Client(params) as client:
            tools = await client.list_tools()
            return client.server_info, tools

    info, tools = anyio.run(go)
    assert info is not None
    assert info.name == "lookin"
    assert len(tools.tools) == 5


def test_lookin_mcp_entry_point_is_declared():
    """The registry entry depends on the `lookin-mcp` script existing."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'lookin-mcp = "lookin:mcp_main"' in text


def test_trace_goes_to_stderr_in_mcp_mode(in_workspace, capsys):
    """Unit check of the redirect the subprocess test relies on."""
    from api import retrieval_trace
    from api.retrieval import retrieve
    from api.vectordb import load_pair

    db, bm25 = load_pair("nature_db")
    retrieval_trace.set_default_stream(sys.stderr)
    try:
        retrieve("volcano", 3, db=db, bm25=bm25, embedder=in_workspace["embedder"], verbose=True)
    finally:
        retrieval_trace.set_default_stream(None)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "settings" in captured.err
