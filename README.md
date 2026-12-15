# <img align="left" width=50 src="https://raw.githubusercontent.com/3M1RY33T/LookIn/main/assets/lookin-tile.svg" alt="LookIn logo"> LookIn

> **Formerly known as Tensor Serve.** The project was renamed to LookIn in v0.4.0; see [Migrating from Tensor Serve](#migrating-from-tensor-serve).

<!-- mcp-name: io.github.3M1RY33T/lookin -->

`lookin` is a ZIM-based retrieval augmented proxy for any OpenAI-compatible AI. This program lets you download ZIM documentation from the **live Kiwix OPDS catalog**, builds a local semantic vector database from it, and uses that database to provide an AI model relevant context when answering questions.

The purpose of this program is to provide the service for customizing your AI for your specific needs seamlessly.

Combining `keyword search` and `semantic search`, LookIn helps produce more accurate responses for the data you have included in a ZIM database.

```mermaid
flowchart LR
    subgraph build["Once per collection"]
        direction TB
        KIWIX[("Kiwix<br/>OPDS catalog")] -->|download| ZIM[/"ZIM archive"/]
        ZIM -->|ingest| COLL[("Collection<br/>text · postings · vectors")]
    end

    subgraph serve["Every request"]
        direction TB
        CLIENT["Your client<br/>editor · chat UI · script"]
        TS["lookin<br/>OpenAI-compatible proxy"]
        MODEL["Upstream model server<br/>Ollama · LM Studio · any OpenAI API"]
        CLIENT -->|"POST /v1/chat/completions"| TS
        TS -->|"request + retrieved context"| MODEL
        MODEL -->|"answer"| TS -->|"answer + sources"| CLIENT
    end

    COLL -.->|"retrieve"| TS
```

Your client talks to `lookin` exactly as it would talk to the model directly. LookIn
retrieves what is relevant from your own archives, injects it, and forwards the request —
so any tool that speaks the OpenAI API gains your documentation without knowing LookIn exists.

---

## 1. How the AI pipeline works

1. **Download** — ZIM files fetched from Kiwix and stored in the configured ZIM source folder (`zim_files/` by default)
2. **Ingest** — Articles extracted, HTML stripped, split into overlapping chunks sized to the embedding model's real token limit, embedded with `sentence-transformers`, indexed in FAISS **and** BM25
3. **Auto-load** — On server startup, the last active collection's FAISS and BM25 indexes are loaded automatically
4. **Analyze** — Simple queries can skip retrieval; domain-specific queries use the query analyzer to choose the best search mode (`hybrid`, `faiss`, or `bm25`); time-sensitive queries optionally trigger web search
5. **OpenAI-compatible proxy** — For `/v1/chat/completions`, the user message is embedded (or served from cache) → hybrid search retrieves top-k scored chunks (optionally merged with web results) → the abstention gate decides whether the corpus can answer at all → optional cross-encoder reranking improves result order → retrieved context is injected into the request before it is forwarded to the upstream AI server. When the gate does not pass, the request is forwarded with **no** injected context.

### The query path

```mermaid
flowchart TD
    Q["user message"] --> ANALYZE{"needs retrieval?"}
    ANALYZE -->|"no — simple or self-contained"| FORWARD["forward unchanged"]
    ANALYZE -->|yes| CACHE{"seen this<br/>query before?"}
    CACHE -->|"hit — already retrieved and gated"| INJECT
    CACHE -->|miss| MODE["pick search mode<br/>hybrid · faiss · bm25"]

    MODE --> FAISS["FAISS<br/>cosine similarity"]
    MODE --> BM25["BM25<br/>postings lookup"]
    MODE --> WEB["Web search<br/>optional, time-sensitive only"]

    FAISS --> RRF["Reciprocal Rank Fusion<br/>candidates keep their scores"]
    BM25 --> RRF
    WEB --> RRF

    RRF --> GATE{"abstention gate"}
    GATE -->|"nothing passes"| FORWARD
    GATE -->|"candidates pass"| RERANK["cross-encoder rerank<br/>optional"]
    RERANK --> INJECT["inject as system context"]
    INJECT --> UP["upstream model"]
    FORWARD --> UP
```

The three retrievers run against the same chunk numbering, so fusion compares like with like,
and every candidate carries its own index and score the whole way through — which is what
makes both the gate and source attribution possible.

### Hybrid search (FAISS + BM25 + optional Web Search w/ Reciprocal Rank Fusion)

Search requests and OpenAI-compatible chat requests can run **up to three retrievals in parallel** and merge them:

| | FAISS (semantic) | BM25 (keyword) | Web Search |
|---|---|---|---|
| Finds | Conceptually related chunks | Exact term / token matches | Current / recent information |
| Good for | *"How does backpressure work?"* | *"asyncio.gather"*, error codes, API names | *"latest news"*, *"today's events"*, time-sensitive queries |
| Requires setup | Automatic | Automatic | Optional; disabled by default |

Results are merged with **Reciprocal Rank Fusion** (`score = Σ 1 / (60 + rank)`). Chunks that rank well in multiple result sets float to the top. The pipeline degrades gracefully — if one index is unavailable it is skipped.

#### Per-query keyword weighting (on by default)

When keyword search answers a query decisively, its list can be weighted up in fusion for that query alone; every other query fuses exactly as plain RRF. "Decisive" is measured from the keyword scores: the share of the query's IDF found in the top keyword hit (coverage) and how far that hit leads the second (margin). The `fuse` line of `--verbose` shows both and whether the boost fired.

| Setting | Default | Meaning |
|---|---|---|
| `adaptive_keyword_weighting` | `true` | Per-query boost on; `false` restores plain RRF for every query |
| `keyword_boost_weight` | `10.0` | Keyword list weight when boosted (plain RRF = 1.0) |
| `keyword_strong_coverage` | `0.95` | Minimum coverage for the boost |
| `keyword_strong_margin` | `0.0` | Minimum `(score#1 - score#2) / score#1` for the boost |

It brings passage recall on stores ingested with entity decoding back above the baseline (0.943 mean / 0.950 seed 0) without moving anything else. Measured with the generated families (seeds 0-4, sample 60, top_k 5) plus the plain-English questions in `evals/questions-python-docs.json`; full numbers in `evals/after-adaptive-python-docs.json`, plain fusion in `evals/before-adaptive-python-docs.json`:

| Store | Passage recall, plain → boosted (mean / seed 0) | Title (mean) | Signature (mean) | Plain-English recall / MRR / P@1, tune and holdout |
|---|---|---|---|---|
| `python_docs` (existing) | 0.943 / 0.950 → 0.990 / 0.983 | 0.953 → 0.957 | 0.973, unchanged | unchanged |
| re-ingested (entities decoded) | 0.896 / 0.867 → 0.966 / 0.967 | 0.947 → 0.950 | 0.973, unchanged | unchanged |

Nonsense questions are still refused every time, and median search time stays about 1.2-1.3 ms. The boost fires on about 97% of lexical queries (quoted phrases, titles) but on only 3 of 40 plain-English questions, and does not reorder those.

Weight 10 came from a fourth tuning round, past the original 3-round cap. At weights 2-3, a chunk keyword search ranked first but the embedding ranked fourth still lost to a chunk both lists ranked near the top (`2/61 + 1/64 < 2/62 + 1/61`); at 10 it wins. The holdout questions were run once, after the setting was frozen, so a later retune needs fresh questions. Measure your own corpus with `lookin eval --questions evals/questions-python-docs.json --split tune`.

### Index layout and performance

Keyword scoring walks an inverted index, so a query touches only the chunks containing one
of its terms rather than the whole collection. Measured on a synthetic corpus of 500-word
chunks:

```
BM25 query latency, synthetic corpus of 500-word chunks — lower is better

  before   20,000 chunks  ██████████▊                                      25.79 ms
  after    20,000 chunks  ▏                                                 0.22 ms

  before   80,000 chunks  ████████████████████████████████████████████    104.86 ms
  after    80,000 chunks  ▍                                                 0.85 ms
```

On 10,399 chunks of real documentation, where the time goes per query:

```
  embed    before ██████▉                               4.16 ms
           after  ██▍                                   1.42 ms   (ONNX Runtime)

  BM25     before ████████████████████████████████▊    19.75 ms
           after  ▍                                     0.24 ms

  FAISS    before ▍                                     0.24 ms
           after  ▍                                     0.23 ms

  fuse     before ██████████████████████████████████    20.50 ms
           after  ▊                                     0.51 ms
```

Retrieval now costs less than embedding the query, which is the irreducible part. Query p50
over the whole pipeline went 13.3ms to 5.4ms. Building the index is slower in exchange (22.7s at 80,000 chunks), a
one-time cost traded against every query.

Ingest is dominated by embedding, not by I/O or indexing — on 497 articles the split is
read 0.1%, chunk 11.2%, **embed 86.6%**, index 2.0%. Parallelising the ZIM walk across
processes is therefore capped at about 11% and would contend for the cores the encoder is
already using; the throughput ceiling is the embedding model itself, at ~340 chunks/s here.

A collection is three files, and the chunk text is stored once:

```
<name>.chunks              chunk text and metadata, shared by both indexes
<name>.bm25                postings, document lengths and IDF
<name>.faiss_flat.index    vectors — written last, and what readers gate on
```

Ingestion, and the order the files land in:

```mermaid
flowchart LR
    A[/"ZIM article"/] --> B["strip HTML"]
    B --> C["chunk to the encoder's<br/>real token budget"]
    C --> D["embed<br/>sentence-transformers"]
    D --> E["build postings<br/>and vectors"]
    E --> W1["write .chunks"]
    W1 --> W2["write .bm25"]
    W2 --> W3["write .index"]

    W3 -.->|"readers gate on this file,<br/>so it appears last"| R(["collection is now loadable"])
```

Each file is written to a temporary path and moved into place, so a server querying the
collection during a rebuild sees either the old index or the new one — never half of either.

Both indexes read `<name>.chunks` through a process-wide cache, so the corpus is held once
in memory as well as once on disk — 39.4MB total for the 10,399-chunk corpus, down from 51.0MB.

### Choosing an embedding backend

Embedding is the largest single cost in the pipeline, and the fastest backend depends on
what is being embedded. Measured on `all-MiniLM-L6-v2`:

```
single short query                          bulk: real 250-token chunks, batches of 512

  PyTorch     ████████████████  4.00 ms       PyTorch     ████████████████  323 chunks/s
  ONNX        ████▊             1.19 ms       ONNX        ██████▎           127 chunks/s
  ONNX int8   ███▊              0.95 ms
```

The ranking inverts, so `embedding_backend: auto` (the default) picks ONNX Runtime for
queries and PyTorch for ingestion. Both produce the same vectors — cosine 1.000000 — so an
index built by one is queried correctly by the other, and switching needs no rebuild.

ONNX Runtime is an optional extra:

```bash
pip install 'lookin-mcp[onnx]'
```

Without it, everything runs on PyTorch. Two deliberate choices are worth knowing about:
ONNX is pinned to the **CPU execution provider**, because left to choose it selects CoreML
on macOS and runs at 10.67 ms/query — slower than PyTorch — by partitioning the graph; and
**int8 quantisation is not the default**, because it buys 0.37 ms per query and costs 3.3
points of passage recall.

Concurrent queries are coalesced into single model calls, which roughly doubles throughput
under load (800 → 1626 queries/s at eight threads) without slowing a lone caller.

### Optional Rust extension

Retrieval is already native — 81% of a query is inside PyTorch and 4% inside FAISS — so
there is little for a compiled language to win there. Building the keyword index is the
exception: it is loops over Python strings and dictionaries. An optional extension makes it
**2.8x faster**, producing a byte-identical index that the test suite checks against the
Python path.

```bash
cd rust && maturin build --release
pip install target/wheels/tensor_postings-*.whl
```

It is entirely optional. The published `lookin-mcp` wheel is pure Python, needs no Rust
toolchain, and falls back to the Python builder when the extension is absent.

### Durability

Index files are written to a temporary file and then moved into place, so a reader sees
either the old index or the new one, never half of either. Writing in place instead —
which truncates the destination before refilling it — produced **34,704 torn reads out of
34,709** in a few seconds of concurrent access; after the change, 0. A server answering
queries while an ingest runs sits squarely in that window.

The chunk store is written before the vector index, because `index_exists` gates on the
vector index: a crash part-way leaves a store with no index beside it, which reads as
"not built", rather than an index promising chunks that were never written.

An ingest holds an advisory lock on the collection, so two builds refuse to interleave
rather than producing a vector index and a keyword index that disagree about what chunk 7
is. A lock left behind by a process that died is detected and broken, so a crash needs no
manual cleanup.

No index file contains a pickle. An index is derived from a ZIM someone downloaded, and
`pickle.load` on such a file executes whatever it contains; chunk text is stored as a UTF-8
blob plus an offsets array, postings as flat numpy arrays, metadata as JSON, all read with
`allow_pickle=False`.

**On merging collections.** `run_multi_ingest` merges every ZIM into one database. Measured
on real corpora — 153 chunks of this project's documentation, alone and then merged into
10,399 chunks of Python documentation — the merge costs the smaller corpus **2.5% recall@5
and 1.7% precision@1**. Worth knowing, not worth one index per collection.

### Abstention — knowing when not to answer

Retrieval returns scored candidates, not bare text, so the pipeline can tell the difference
between *"here is the answer"* and *"this corpus cannot answer that"*.

```mermaid
flowchart TD
    C["fused candidates<br/>with their scores"] --> L{"lexically grounded?<br/><br/>Σ IDF of query terms<br/>present in the corpus ≥ 1.0"}
    L -->|yes| A["answer<br/>inject the chunks"]
    L -->|"no — the words are not in the corpus"| S{"semantically confident?<br/><br/>best cosine ≥ 0.45"}
    S -->|yes| A
    S -->|no| AB["abstain<br/>inject nothing, forward the question"]
```

Either tier alone is enough. Requiring both would reject exactly the questions embeddings were
added for — a question whose answer shares no vocabulary with it — while requiring neither is
how the pipeline came to answer invented words with confident documentation.

Measured on 10,399 chunks of Python documentation, over questions whose correct answer is
known by construction:

| | top cosine (min / p10 / median) | summed IDF evidence (min / median) |
|---|---|---|
| real questions | 0.201 / 0.399 / 0.610 | 2.27 / 18.42 |
| nonsense | 0.308 / 0.313 / 0.331 | 0.00 / 0.00 |

Evidence separates the two cleanly, because gibberish shares no vocabulary with the corpus.
Cosine does not — nonsense reaches 0.381 while a real question sits at 0.201 — so an absolute
cosine floor alone would reject real questions in order to reject gibberish. Hence evidence
first, cosine as a second chance.

Turning the gate on moved abstention on nonsense from **0% to 100%** with recall@k, precision@1
and MRR unchanged. Verify it on your own corpus with `lookin eval`.

Tune with `abstention_enabled`, `lexical_evidence_floor` and `semantic_confidence_floor`.
Web search results bypass the gate, since they answer what the local corpus cannot.

The query analyzer automatically selects the search strategy:

| Mode | When it is used |
|---|---|
| `hybrid` | Mixed or general queries where semantic and keyword signals both help |
| `faiss` | Conceptual queries such as explanations, architecture, patterns, and design questions |
| `bm25` | Keyword-heavy queries such as API names, code symbols, methods, classes, errors, and short exact searches |

Query embeddings and search results are cached with an in-memory LRU cache to reduce repeated embedding and retrieval work. If enabled, the optional cross-encoder reranker performs a second-stage pass over retrieved chunks before context is sent to the model.

#### Reranker pool

`reranker_pool` sets how many fused candidates the reranker chooses from. The default, `0`, means `top_k`: the reranker reorders the final answer but cannot bring back a chunk fusion ranked just below the cut. A larger value (e.g. `15`) lets it promote such chunks; the result is still cut to `top_k`. The setting does nothing while `reranker_enabled` is `false`. Models are loaded by their full ids, `cross-encoder/ms-marco-MiniLM-L-6-v2` (`lightweight`) and `cross-encoder/ms-marco-MiniLM-L-12-v2` (`balanced`, `production`).

The default stays `0` because a wider pool is not a free win. Measured with the default fusion settings on the 40 tune questions plus generated families (seeds 0-4, sample 60, top_k 5), re-ingested python_docs store:

| Reranker | Passage (mean) | Title | Signature | Plain-English recall | p50 |
|---|---|---|---|---|---|
| off, or pool `0` (L-6) | 0.966 | 0.950 | 0.973 | 1.0 | 1.2 ms off, 20 ms on |
| L-6, pool `15` | 0.913 | 0.977 | 0.963 | 0.95 | 45 ms |
| L-12, pool `15` | 0.976 | 0.977 | 0.960 | 0.95 | 79 ms |

A wider pool helps title lookups and, with L-12, passage quotes, at the cost of signature and plain-English recall and 40-80x the latency. Measure your own corpus before raising it, e.g. `evals/sweep.py ... --set reranker_enabled=true --set reranker_pool=15`.

---

## 2. Search Complexity Profiles

LookIn supports **configurable search complexity tiers** allowing you to optimize for your specific deployment:

| Profile | Search Algorithms | Use Case | Latency | Memory |
|---------|-------------------|----------|---------|--------|
| **Lightweight** | BM25 Okapi + FAISS Flat | Local machines, embedded | <20ms | <500MB |
| **Balanced** (default) | BM25 Okapi + FAISS Flat + Reranking | General purpose servers | 50-100ms | 1-2GB |
| **Production** | BM25+ + FAISS-IVF + Query Expansion + Advanced Reranking | Enterprise servers, large scale | 200-500ms | 4-8GB |
| **Manual** | Custom backend selection | Fine-tuned deployments | Varies | Varies |

### Quick Start: Switching Profiles

**Use a preset profile:**
```bash
lookin config set-search-profile lightweight
lookin config set-search-profile production
```

**Fine-tune with overrides:**
```bash
lookin config set-search-profile balanced \
  --query-expansion prf \
  --enable-reranker
```

**Manual profile (full control):**
```bash
lookin config set-search-profile manual \
  --keyword-backend bm25_plus \
  --semantic-backend faiss_ivf \
  --query-expansion prf \
  --enable-reranker \
  --reranker-model balanced
```

REST endpoints remain available for automation and custom integrations, for example
`POST /config/search-profiles/production`.

### Available Backends

**Keyword Search:**
- `bm25_okapi` - Standard BM25, fast baseline
- `bm25_plus` - Enhanced BM25 with better precision

**Semantic Search:**
- `faiss_flat` - Exact L2 distance search (good for <500K vectors)
- `faiss_ivf` - Approximate search with clustering (optimal for 500K+ vectors)

### Query Expansion (Optional)

Dynamically expands queries to improve recall:
- `none` - No expansion (default, fastest)
- `prf` - Pseudo-relevance feedback (expand with top-1 result terms)
- `entity` - Entity extraction and weighting

### Reranker Models

Fine-tune quality vs. latency trade-off:
- `lightweight` - 22M params, ~50ms per batch (default)
- `balanced` - 71M params, ~100ms per batch (recommended for production)

Detailed information about the RAG proxy implementation can be found [here](api/README.md).

---

## 3. CLI Reference

[CLI Reference](cli/README.md) can be found here. It covers ZIM downloads, configuration, health, cache, cleanup, ingestion, vector databases, and collections.

---

## 5. REST API (`api/main.py`)

[API Reference](api/README.md) can be found here. Contains `Health & Configuration`, `Cache`, `Collections`, `ZIM File Management`, `Vector Database`, `Download progress fields`, `Cleanup`, `OpenAI-Compatible API`, `Settings`, `Web Search for Time-Sensitive Information`, `Search Mode Customization`, `Model auto-detection`.

---

### Using With OpenAI-compatible Tools (Code Editors, etc..)

**Point any OpenAI-compatible tool at `http://localhost:8000/v1`** (or `http://localhost:8000` for tools that auto-discover models):

| Tool | Configuration |
|---|---|
| **Zed** | Settings: `assistant.openai_api_url` = `http://localhost:8000` |
| **Cursor** | Settings → Models → OpenAI Base URL = `http://localhost:8000` |
| **Continue (VS Code)** | `~/.continue/config.json` → `models` → `apiBase` = `http://localhost:8000/v1` |
| **Aider** | `--openai-api-base http://localhost:8000/v1` |
| **Open WebUI** | Admin → Connections → OpenAI API → Base URL = `http://localhost:8000/v1` |
| **OpenAI SDKs** | `client = OpenAI(base_url="http://localhost:8000/v1")` |

---

## 6. MCP server (offline search for agent tools)

LookIn can serve its offline search to any Model Context Protocol client (Claude Desktop, Cursor, Delroy and others). It is listed in the [official MCP Registry](https://registry.modelcontextprotocol.io/v0/servers?search=io.github.3M1RY33T/lookin) as `io.github.3M1RY33T/lookin`. The MCP server ships with the package (since 0.4.2), so one install gives both `lookin mcp` and the equivalent `lookin-mcp` command:

```bash
pip install lookin-mcp
```

**stdio (default)** - the client starts the server itself. Run it from (or point `--data-dir` at) the folder holding your collections:

```json
{
  "mcpServers": {
    "lookin": {
      "command": "lookin",
      "args": ["mcp", "--data-dir", "/path/to/collections"]
    }
  }
}
```

Without installing anything first, [uv](https://docs.astral.sh/uv/) can fetch and run it (this is also what registry-based installers do):

```json
{
  "mcpServers": {
    "lookin": {
      "command": "uvx",
      "args": ["lookin-mcp", "--data-dir", "/path/to/collections"]
    }
  }
}
```

**HTTP (opt-in)** - `lookin mcp --http` serves streamable HTTP at `http://127.0.0.1:8765/mcp` (`--host`, `--port`). It has no authentication, so it prints a privacy warning; keep it on localhost unless you mean to share your collections. Without `--http` no HTTP endpoint exists.

All tools are read-only:

| Tool | What it does |
|---|---|
| `search(query, collection?, top_k?)` | Hybrid semantic + keyword search over an ingested collection; each hit carries its article title, `zim_path` and `entry_path`. |
| `get_article(zim_path + entry_path, or collection + chunk_id)` | Full text of the article a hit came from. Collections ingested before article paths were recorded must be re-ingested first; `get_article` says so. |
| `list_collections()` | Ingested collections (and whether they support `get_article`), plus installed ZIM files. |
| `load_collection(name)` | Pre-load a collection. Up to `--max-loaded` (default 3) stay loaded, least recently used evicted first. |
| `zim_fulltext_search(query, zim?, limit?)` | Keyword search using the ZIM file's own full-text index - works right after download, before or without ingesting. Also at REST `GET /zim/fulltext-search?q=...&zim_id=...`. |

`--verbose` traces each retrieval step to stderr (stdout carries the protocol in stdio mode).

---

## Migrating from Tensor Serve

Tensor Serve was renamed **LookIn** in 0.4.0. The PyPI package is `lookin-mcp` (the name `lookin` is taken), the command is `lookin`, the MCP server announces itself as `lookin`, and the repository moved to [github.com/3M1RY33T/lookin](https://github.com/3M1RY33T/lookin) (old URLs redirect).

```bash
pip uninstall tensor-serve
pip install lookin-mcp          # includes the MCP server since 0.4.2
```

Old names keep working for now, each with a deprecation warning on stderr:

| Before | Now | Old name still works? |
|---|---|---|
| `tensor-serve <command>` | `lookin <command>` | Yes, the `tensor-serve` command warns, then runs `lookin` |
| `python -m tensor_serve` | `python -m lookin` | No |
| `TENSOR_HOST`, `TENSOR_PORT`, `TENSOR_AUTO_PORT` | `LOOKIN_HOST`, `LOOKIN_PORT`, `LOOKIN_AUTO_PORT` | Yes |
| `TENSOR_CONFIG_KEY`, `TENSOR_CONFIG_KEY_FILE` | `LOOKIN_CONFIG_KEY`, `LOOKIN_CONFIG_KEY_FILE` | Yes |
| `TENSOR_SERVE_VERBOSE`, `TENSOR_SERVE_INGEST_WORKERS`, `TENSOR_SERVE_MCP_MAX_LOADED` | `LOOKIN_VERBOSE`, `LOOKIN_INGEST_WORKERS`, `LOOKIN_MCP_MAX_LOADED` | Yes |
| `.tensor_config.key` | `.lookin_config.key` | Yes, read when `.lookin_config.key` is absent |
| `ghcr.io/3m1ry33t/tensor-serve` | `ghcr.io/3m1ry33t/lookin` | Existing tags stay; new releases publish only as `lookin` |

Your saved API keys keep decrypting: an existing `.tensor_config.key` is used until a `.lookin_config.key` exists, so do not delete or rename it by hand. Collections, `config.json` and the `tensor_show_resources` request field are unchanged, and nothing needs re-ingesting. Docker Compose keeps the `tensor_data` volume. If you used `docker run -v tensor_serve_data:/data`, keep passing that volume name.

In an MCP client config, rename the entry and command from `tensor-serve` to `lookin` (see section 6).

---

## Setup

### Prerequisites

- **Python 3.10+** (check with `python3 --version`)
- **pip** (Python package manager, usually bundled with Python)
- **An OpenAI-compatible AI endpoint** (examples: Ollama, LM Studio, OpenAI API, Anthropic, LiteLLM gateway) — optional for basic setup, required for chat functionality

### Setup Example

**1. Install via pip:**

```bash
pip install lookin-mcp            # REST server + MCP server (see section 6)
```

**2. Create and activate a virtual environment (optional but recommended):**

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install lookin-mcp
```

**3. Configure the upstream OpenAI-compatible AI endpoint:**

```bash
lookin config detect-local-ai
lookin config set-ai-endpoint \
  --endpoint http://localhost:11434 \
  --model mistral
```

Optional: inspect models exposed by the configured endpoint:

```bash
lookin config list-models
```

**4. Choose where ZIM files are stored:**

```bash
lookin config set-zim-source ./zim_files
```

**5. Browse and download ZIM content from Kiwix:**

```bash
lookin zim list
lookin zim install wikivoyage_en_europe
```

Optional: use an interactive category downloader instead:

```bash
lookin zim install-category coding
```

**6. Review the saved configuration and installed ZIM files:**

```bash
lookin config show
lookin zim status
```

**7. Start the server:**

```bash
lookin start
```

Other start options:

```bash
lookin start --port 3000              # Custom port
lookin start --auto-port              # Auto-select available port if 8000 is in use
lookin start --reload                 # Development mode with auto-reload
lookin start --verbose                # Log each retrieval step to the console
```

`--verbose` prints one line per retrieval stage for every request the server
handles: the settings that shaped the run, the resolved search mode, whether the
query cache answered, what each retriever returned, how many lists fused, what
the abstention gate measured (`evidence`, `best_cosine`, and which tier passed),
how long reranking took and whether it reordered anything, and the final count.
Every line is prefixed `[retrieval]`. Without the flag the output is unchanged.

Set `LOOKIN_VERBOSE=1` in the environment for the same effect, which is
what `--verbose` does — `uvicorn --reload` re-imports the app in a child
process, and the environment survives that where a module-level flag would not.

> **Note:** If you prefer to install from source (development), clone the repository and install in editable mode:
> ```bash
> git clone https://github.com/3M1RY33T/lookin.git
> cd lookin
> python3 -m venv .venv
> source .venv/bin/activate
> pip install -r requirements.txt
> pip install -e .
> ```

For cloud or gateway providers, include an API key and provider-specific endpoint:

```bash
lookin config set-ai-endpoint \
  --endpoint https://api.openai.com/v1 \
  --model gpt-4o-mini \
  --api-key "$OPENAI_API_KEY"
```

API keys are encrypted before they are written to `config.json`. LookIn uses a local `.lookin_config.key` file by default, or you can provide `LOOKIN_CONFIG_KEY` / `LOOKIN_CONFIG_KEY_FILE` for deployments that manage secrets externally.

### Docker

Build and run locally:

```bash
docker build -t lookin:local .
docker run --rm -p 8000:8000 -v lookin_data:/data lookin:local
```

Or use Compose:

```bash
docker compose up --build
```

The container stores runtime state in `/data`, including `config.json`, encrypted
config key material, ZIM files, collections, and generated vector databases.
When connecting to a host machine AI runtime from Docker Desktop, use the host
gateway address:

```bash
docker compose exec lookin lookin config set-ai-endpoint \
  --endpoint http://host.docker.internal:11434 \
  --model mistral
```

### Supported Environments

**Local AI Runtimes** (no API key needed):
- [Ollama](https://ollama.ai) — easy single-command setup
- [LM Studio](https://lmstudio.ai/) — GUI-based model management
- [vLLM](https://github.com/vllm-project/vllm) — high-performance serving

**Cloud APIs** (API key required):
- OpenAI (`https://api.openai.com/v1`)
- Anthropic Claude
- Other OpenAI-compatible endpoints

**Gateways**:
- LiteLLM — unified interface for multiple providers

---

## Workflow

### Complete Example

**Prerequisites:**
- LookIn is installed (see [Setup](#setup) above)
- An OpenAI-compatible AI endpoint is running locally or accessible via API (e.g., Ollama on `http://localhost:11434`)

**Steps:**

```bash
# 1. Start the server
lookin start

# 2. Leave the server running. In another terminal, check health
lookin health

# 3. Ingest all files from the configured ZIM source folder into a vector database
lookin ingest --source-folder --output-name travel

# 4. Load the database into memory
lookin db load travel

# 5. Optional: enable web search for time-sensitive queries with the configuration CLI
lookin config enable-web-search --provider duckduckgo
lookin config set-search-modes --keyword-mode auto --semantic-mode on

# 6. Start chatting through the OpenAI-compatible proxy
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral",
    "tensor_show_resources": false,
    "messages": [
      {"role": "user", "content": "Who invented the telephone?"}
    ]
  }'

# 7. Time-sensitive query (if web search is enabled, LookIn can search web + ZIM)
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral",
    "messages": [
      {"role": "user", "content": "What is the latest news about AI?"}
    ]
  }'
```

---

## Error Handling

- **400**: Bad request (DB not loaded, AI not configured, invalid input)
- **404**: Resource not found (database files missing)
- **500**: Server error
- **502**: AI endpoint unreachable or error

## Performance Notes

- Ingestion is bounded by the embedding model, not by disk or indexing. On 497 articles the
  split is read 0.1%, chunk 11.2%, **embed 86.6%**, index 2.0% — about 340 chunks/s on a
  10-thread CPU. A large ZIM is therefore a long ingest; it is a one-time cost.
- Indexes are saved to disk and reloaded on startup — no re-ingestion between runs.
- FAISS search is sub-millisecond well past a million vectors (4.3ms at 1M, exact). BM25
  scores only the chunks containing a query term, so it no longer scales with corpus size.
- Retrieval runs off the event loop, so concurrent chat requests do not serialise.
- Query embeddings and search results are cached per query; a repeat question skips retrieval.
- Chat response time is dominated by the upstream model, not by LookIn.
- **Collections built before v0.3.0 must be re-ingested.** The chunk sizing, the keyword
  tokeniser and all three index formats changed; loading an older index raises an error that
  names the collection rather than querying it with the wrong tokeniser.
- **Web search** (when enabled): adds 1-3 seconds per time-sensitive query; cached results are
  instant; disabled by default (zero overhead).

---

## Contributing

Thanks for helping improve LookIn.

Please refer to [Contributing](./CONTRIBUTING.md) for more information.
