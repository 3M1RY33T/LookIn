# Changelog

## v0.4.2

LookIn is listed in the official MCP Registry as `io.github.3M1RY33T/lookin`.

- The MCP SDK (`mcp>=2.0,<3`) is now a core dependency: `pip install lookin-mcp`
  includes the MCP server. The `[mcp]` extra still installs, but adds nothing.
- New `lookin-mcp` command, the same as `lookin mcp`. Registry-based installers
  run `uvx lookin-mcp`, which needs an executable named after the package.
- `server.json` describes the registry entry; the README carries the
  `mcp-name` marker the registry uses to verify the PyPI package.
- README: a `uvx` client config, and install instructions without the extra.

### Fixed

- Ingest found no articles with libzim 4.x (what Python 3.11+ installs today),
  failing with "No valid content found in ZIM file". libzim 4 renamed
  `Archive._get_entry_by_id` to `get_entry_by_id`; both names now work, and a
  missing lookup raises instead of silently skipping every entry.
- ZIM full-text search (`zim_fulltext_search`, `GET /zim/fulltext-search`)
  failed with libzim 4.x, which renamed `getResults`/`getEstimatedMatches` to
  `get_results`/`get_estimated_matches` and returns result objects instead of
  paths. Both versions now work.

## v0.4.1

Documentation only; no code changes.

- The README header shows the new LookIn logo (`assets/lookin-tile.svg`),
  linked by absolute URL so it also renders on PyPI.
- The README opens by noting that LookIn was formerly known as Tensor Serve,
  with a link to the migration section.

## v0.4.0

### Renamed to LookIn

- Tensor Serve is now **LookIn**. Install with `pip install lookin-mcp` (the
  PyPI name `lookin` is taken); the command is `lookin`, `python -m lookin`
  replaces `python -m tensor_serve`, and the MCP server announces itself to
  clients as `lookin`. The repository moved to
  https://github.com/3M1RY33T/lookin and the image to `ghcr.io/3m1ry33t/lookin`.
- Deprecated aliases, each warning on stderr: the `tensor-serve` command, and
  the `TENSOR_*` / `TENSOR_SERVE_*` environment variables (now `LOOKIN_HOST`,
  `LOOKIN_PORT`, `LOOKIN_AUTO_PORT`, `LOOKIN_CONFIG_KEY`,
  `LOOKIN_CONFIG_KEY_FILE`, `LOOKIN_VERBOSE`, `LOOKIN_INGEST_WORKERS`,
  `LOOKIN_MCP_MAX_LOADED`).
- The config encryption key is now `.lookin_config.key`. An existing
  `.tensor_config.key` is still read when the new file is absent, so stored API
  keys keep decrypting. Collections, `config.json`, the encrypted-value marker
  and the `tensor_show_resources` request field are unchanged.
- The Docker image no longer sets a key-file path; the key sits beside
  `/data/config.json`, so existing volumes keep their key.
- See "Migrating from Tensor Serve" in the README.

### MCP server

- `lookin mcp` serves LookIn's offline search to any Model Context Protocol
  client (Claude Desktop, Cursor, Delroy, ...). Install the optional extra with
  `pip install 'lookin-mcp[mcp]'`; the REST server works without it.
- stdio by default, so the client starts the server itself. `--http` opts in to
  streamable HTTP at `http://127.0.0.1:8765/mcp`; it has no authentication and
  prints a privacy warning.
- Five read-only tools: `search`, `get_article`, `list_collections`,
  `load_collection` and `zim_fulltext_search`. Agents cannot ingest, delete,
  download or change configuration. Up to `--max-loaded` collections (default
  3, `LOOKIN_MCP_MAX_LOADED`) stay loaded, least recently used evicted first.
- In stdio mode everything the process prints goes to stderr, so the
  retrieval trace cannot corrupt the protocol stream.

### ZIM full-text search

- Keyword search straight from a ZIM file's own full-text index, with no
  ingest: a freshly downloaded ZIM is searchable at once. Available as the MCP
  tool `zim_fulltext_search` and at REST `GET /zim/fulltext-search`.

### Retrieval

- Per-query keyword weighting, on by default: when keyword search answers a
  query decisively (coverage of the query's IDF in the top hit, and its lead
  over the second), the keyword list is weighted up in fusion for that query
  alone. Settings `adaptive_keyword_weighting` (`true`),
  `keyword_boost_weight` (`10.0`), `keyword_strong_coverage` (`0.95`) and
  `keyword_strong_margin` (`0.0`); `false` restores plain RRF. Passage recall
  on the python_docs store rises from 0.943 to 0.990 (mean), with plain-English
  recall unchanged; see `evals/after-adaptive-python-docs.json`.
- `reranker_pool` sets how many fused candidates the reranker chooses from.
  The default `0` (= `top_k`) keeps the old behaviour; a wider pool trades
  signature and plain-English recall and 40-80x latency for better title
  lookups, so measure before raising it.

### Ingest

- HTML cleaning and chunking run in worker processes while the parent embeds.
  Chunk order, and so the vector and keyword indexes, match a serial run.
  Workers default to one fewer than the CPU count (at most 8); set
  `LOOKIN_INGEST_WORKERS` to override.

### Observability

- `lookin start --verbose` logs one line per retrieval stage to the
  console, for every request the server handles. Previously
  `api/retrieval.py` and `api/hybrid_search.py` had no per-request logging: a
  query that returned nothing showed an empty result set, with no way to tell
  which tier of the two-tier abstention gate rejected it, what the lexical
  evidence and best cosine actually were, whether the query cache answered
  instead of the index, or whether reranking reordered anything.

  Each line carries the numbers that decided the result — `step=settings`,
  `mode`, `cache`, `embed`, `web`, `semantic`, `keyword`, `fuse`, `gate`,
  `hybrid`, `abstain` (when it abstained, with the reason), `rerank`, `result`.
  None prints as `None` rather than being dropped, so "not configured" stays
  distinguishable from "measured zero".

  `--verbose` sets `LOOKIN_VERBOSE=1`; setting that variable directly has
  the same effect. Trace output goes to stdout, so it reaches the desktop app's
  log panel through the child server's pipe. `api.retrieval.retrieve()` also
  takes a `verbose` argument, and `api.hybrid_search.search()` a `trace`, both
  defaulting to off, so tests and the evaluation harness stay quiet.

## v0.3.1

Performance, from measuring where the time actually goes. Retrieval quality is
unchanged throughout — recall@5, precision@1, MRR and abstention all identical
to v0.3.0 on the same corpus.

### Query latency: 4.98ms -> 1.37ms

- **ONNX Runtime for query embedding.** Embedding was 81% of a query. ONNX
  Runtime is 3.4x faster than PyTorch for single short texts and produces the
  same vectors (cosine 1.000000), so an existing index needs no rebuild.
  Install with `pip install 'lookin-mcp[onnx]'`; without it, torch is used.
- ONNX Runtime is pinned to the CPU execution provider. Left to choose, it
  selects CoreML on macOS, which supports 294 of the graph's 418 nodes and pays
  partitioning overhead on every call — measured at 10.67ms/query, two and a
  half times *slower* than PyTorch.
- `embedding_backend` config: `auto` (default), `torch`, `onnx`, `onnx-int8`.
- int8 quantisation is available but **not** the default: it buys 0.37ms per
  query and costs 3.3pp of passage recall and 3.4pp of precision@1.

### Concurrency: +103% at 8 threads

- Concurrent single-query embeddings are coalesced into one model call.
  Measured 734 -> 838 queries/s at one thread and 800 -> 1626 at eight.
- Batching is opportunistic: nobody waits. A fixed 2ms gather window was tried
  and measured worse at every thread count.

### Ingestion

- **Optional Rust extension for index building.** Building the keyword index is
  the one genuinely Python-bound part of the pipeline; the extension is 2.8x
  faster and produces a byte-identical index, verified against the Python path
  in the test suite. Entirely optional — absent, the pure-Python path runs and
  the main wheel stays pure Python. Build with `maturin build --release` in
  `rust/`.
- Ingestion pins PyTorch. The backend ranking inverts for bulk work: on real
  250-token chunks in batches of 512, PyTorch does 323 chunks/s against ONNX's
  127. Only single short queries favour ONNX.

### Fixed

- `Embedder.encode` serialises access to the shared model. HuggingFace's fast
  tokenizer is a Rust object behind a runtime borrow check, and concurrent use
  raised `RuntimeError: Already borrowed` — 4 failures in 200 encodes across 8
  threads, each a 500 to a user. Retrieval runs in a thread pool, so two chat
  requests that both missed the cache hit this.

## v0.3.0

A rewrite of the retrieval pipeline, measured at every step against an
evaluation harness that generates its own gold answers from your corpus.

### Breaking

- **Every collection must be re-ingested.** Chunk sizing, the keyword
  tokeniser and all three index formats changed. Loading an older index raises
  an error naming the collection rather than querying it with a tokeniser it
  was not built with.
- A collection is now three files: `<name>.chunks`, `<name>.bm25` and
  `<name>.<backend>.index`. The chunk text is stored once instead of twice.
- `rank-bm25` is no longer a dependency.
- `hybrid_search()` still returns a list of strings; the new `search()` returns
  scored candidates and is what the pipeline uses.

### Retrieval returned nothing by default

- The shipped `relevance_threshold` of `0.05` sat above the highest score
  Reciprocal Rank Fusion can produce (`3/61 = 0.049`), so every search returned
  an empty list. Stored configs carrying the old value are migrated on load.
- `get_config_value(...) or <default>` turned a configured `0.0` or `False`
  back into the default. Settings are now read with an explicit `None` check.

### Chunks were indexed by their opening fragment

- 500-word chunks tokenise to ~557 word-pieces against a 256-token model, so
  54% of every chunk never reached its own vector. Chunks are now packed to the
  model's real token budget and verified against the tokeniser.

### Abstention

- Retrieval can now report that the corpus cannot answer a question, instead of
  returning its top-k chunks regardless. A question is answered if it is
  lexically grounded (its words exist in the corpus, weighted by IDF) **or**
  semantically confident (a chunk is close enough in embedding space).
- Measured on 10,399 chunks of Python documentation: abstention on unanswerable
  questions went from 0% to 100%, with recall@5, precision@1 and MRR unchanged.
- Tunable via `abstention_enabled`, `lexical_evidence_floor` and
  `semantic_confidence_floor`; readable and writable through `/config`.

### Performance

- Keyword scoring walks an inverted index instead of scoring the whole corpus:
  **104.86ms → 0.85ms** per query at 80,000 chunks. Query p50 on a real corpus
  went 13.3ms → 5.4ms, now bounded by embedding the query.
- Source attribution used to rebuild a corpus-wide lookup on every chat request
  (410ms at 200,000 chunks); candidates carry their own index.
- Retrieval runs off the event loop, so concurrent chat requests no longer
  serialise behind each other.
- The query cache now holds the whole retrieval outcome rather than chunk text
  alone, so the chat proxy is served from it — it previously wrote to the cache
  and never read from it.
- Chunk text is stored once on disk and held once in memory: 51.0MB → 39.4MB
  for a 10,399-chunk collection.

### Durability

- Index files are written to a temporary file and moved into place. Writing in
  place produced **34,704 torn reads out of 34,709** during concurrent access;
  after the change, 0.
- The chunk store is written before the vector index, so a crash mid-build
  reads as "not built" rather than as an index promising chunks that were never
  written.
- Ingest holds an advisory lock; a second build is refused, and a lock left by
  a process that died is detected and broken.
- No index file contains a pickle. Indexes are derived from downloaded ZIMs,
  and `pickle.load` on such a file executes whatever it contains.

### Correctness fixes

- Web search results were appended to the live vector index's text list on every
  request, growing it without bound and desynchronising it from the vectors and
  metadata.
- Pseudo-relevance feedback never expanded anything: it was called without a
  first-pass result. It now runs a feedback pass.
- The chat proxy ran a weaker pipeline than `/search` — no query expansion, the
  wrong reranker model, a hardcoded candidate count. Both share one function.
- BM25 tokenised on whitespace, so `asyncio.gather,` and `asyncio.gather` were
  different terms. A shared tokeniser is used at build and query time.
- `semantic_backend` and `keyword_backend` were stored in config and never used
  to construct anything, leaving `faiss_ivf` and `bm25_plus` unreachable.
- Startup auto-load and `db list` probed `<name>.index` / `<name>.pkl`, which no
  backend has ever written. Discovery now asks the backend.
- FAISS IVF used a cluster count fixed at `sqrt(100000)` regardless of corpus
  size, trained on the first 100 chunks ingested, and left `nprobe` at 1.
- Selecting `faiss_ivf` where FAISS and torch ship conflicting OpenMP runtimes
  aborted the process during training. That environment is now detected and the
  exact backend used instead, with a warning.

### New

- `tensor-serve eval` measures retrieval on a collection using questions
  generated from the corpus, with gold answers known by construction. Reports
  recall@k, precision@1, MRR, abstention rate and a per-stage latency
  breakdown.
- `evals/baseline-python-docs.json` records a baseline to compare against.

### Known limits

- Ingest is 86.6% embedding, so it is bounded by the model (~340 chunks/s here).
  Parallelising the ZIM walk would address 11% of the work and contend for the
  same cores; it was measured and not built.
- `run_multi_ingest` merges collections into one index. Measured cost to a small
  corpus merged into a large one: 2.5% recall@5, 1.7% precision@1.
- Index build time rose (7.95s → 22.66s at 80,000 chunks), traded against every
  query being ~120x faster.

## v0.2.0

Search complexity profiles, pluggable keyword and semantic backends, query
expansion, and cross-encoder reranking.

## v0.1.0

Initial release.
