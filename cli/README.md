## ZIM File Manager CLI (`lookin zim`)

The command-line tool for managing your local knowledge base files.

```/dev/null/shell.sh#L1-7
python -m lookin zim list                       # List all available category files and their sizes
python -m lookin zim status                     # Show all installed ZIM files
python -m lookin zim status <category>          # Show install status for one category
python -m lookin zim install <file_id>          # Download a specific file by its Kiwix ID
python -m lookin zim uninstall <file_id>        # Remove a file and its manifest entry
python -m lookin zim install-category <category> # Interactive checkbox picker for a category's files
python -m lookin zim install-devdocs            # Interactive checkbox picker for all 231 DevDocs entries
```

- Downloads are resolved through the **live Kiwix OPDS catalog**; archive freshness depends on what Kiwix publishes
- Prefers **text-only (`nopic`) flavours** automatically to keep sizes small
- Downloads can be tracked via **live progress bar**
- Tracks all installed files in `zim_manifest.json`
- Use `PUT /zim/source-folder` to point LookIn at an existing folder of ZIM files, `zim_files/` will be created in the project root if not configured.

### Curated Categories

Four curated categories are available for convenience. They help queue downloads, but they do not define what gets ingested. Ingestion reads actual `.zim` files from source-folder paths, directories, or metadata-backed collections.

| Category | Contents | Approx. size |
|---|---|---|
| Research | Wikipedia, Wikisource, Wikinews | ~65 GB |
| Learning | Wikiversity, Wikibooks | ~5 GB |
| Literature | Project Gutenberg, Wikibooks | ~63 GB |
| Coding | Stack Overflow, All DevDocs (231 entries) | ~80 GB + ~588 MB |

## Configuration CLI (`lookin config`)

Configure the local AI endpoint, ZIM file source, search behavior, and web search settings from the terminal.

```bash
lookin config show
lookin config set-ai-endpoint --endpoint http://localhost:11434 --model gpt-4o-mini --api-key "MY_API_KEY"

lookin config set-zim-source ~/data/zim
lookin config clear-zim-source

lookin config set-search-modes --keyword-mode auto --semantic-mode on
lookin config search-profiles
lookin config set-search-profile lightweight
lookin config set-search-profile manual --keyword-backend bm25_plus --semantic-backend faiss_ivf --query-expansion prf --enable-reranker

lookin config set-context-size 3
lookin config enable-web-search --provider duckduckgo
lookin config disable-web-search

lookin config reset
lookin config list-models --endpoint http://localhost:11434
lookin config detect-local-ai
```

Available configuration commands:

- `show` — Print the current configuration from `config.json` with secrets masked
- `set-ai-endpoint` — Set the AI endpoint, optional model and API key
- `set-zim-source` — Configure a custom ZIM source folder
- `clear-zim-source` — Reset ZIM storage back to the default `zim_files/` folder
- `set-search-modes` — Update keyword and semantic search mode behavior
- `search-profiles` — List available search profiles, backend options, and reranker models
- `set-search-profile` — Apply `lightweight`, `balanced`, `production`, or `manual` search complexity settings with optional overrides
- `set-context-size` — Change how many context documents are used
- `enable-web-search` / `disable-web-search` — Toggle web search for time-sensitive queries
- `reset` — Reset `config.json` to default settings; add `--server http://localhost:8000` to reset a running server through `POST /config/reset`
- `list-models` — Probe an endpoint and list available models
- `detect-local-ai` — Discover local runtimes such as Ollama, LM Studio, or LocalAI

API keys and extra upstream headers are encrypted at rest before they are written to `config.json`. LookIn creates `.lookin_config.key` by default; use `LOOKIN_CONFIG_KEY` or `LOOKIN_CONFIG_KEY_FILE` when you want to manage the encryption key outside the project folder.

Search profile commands update local `config.json` by default. Add `--server http://localhost:8000` to call the running server's `/config/search-profiles` endpoints instead:

```bash
lookin config search-profiles --server http://localhost:8000
lookin config set-search-profile balanced --query-expansion prf --server http://localhost:8000
```

## Health CLI (`lookin health`)

Check the status of a running LookIn server from the terminal.

```bash
lookin health
lookin health --server http://localhost:8000
```

This calls `GET /health` and reports whether the server is up, whether FAISS/BM25 indexes are loaded, whether an AI endpoint is configured, and which collection is active.

## Cache CLI (`lookin cache`)

Inspect or clear the running server's in-memory query and embedding cache.

```bash
lookin cache stats
lookin cache clear
lookin cache stats --server http://localhost:8000
```

Available cache commands:

- `stats` — Call `GET /cache/stats` and show embedding/search cache sizes, max size, and TTL
- `clear` — Call `POST /cache/clear` and remove cached embeddings and search results from the running server

Cache state lives inside the server process, so these commands require LookIn to be running.

## Cleanup CLI (`lookin clean`)

Remove generated working files through the running LookIn server.

```bash
lookin clean
lookin cleanup --server http://localhost:8000
lookin reset
lookin clean-all --keep-collection-folders
```

This calls `POST /clean`, which deletes generated vector database files (`*.index`, `*.pkl`, `*.bm25`) and `__pycache__/` from the server's working directory, then resets the server's loaded database state. It preserves `collections.json`, `config.json`, `zim_manifest.json`, and ZIM files. `lookin cleanup` is accepted as an alias.

Use `lookin reset` when you want the full server-side cleanup bundle. It calls `POST /clean/all`, clears caches, removes generated vector databases, resets `collections.json`, removes matching legacy collection folders by default, and resets `config.json`. ZIM archives are preserved. `lookin clean-all` is accepted as an alias.

## Ingestion CLI (`lookin ingest`)

Create FAISS and BM25 vector databases from local ZIM files without making REST calls.

```bash
lookin ingest /data/zim/python.zim --output-name python_docs
lookin ingest /data/zim/python.zim /data/zim/sqlite.zim --output-name coding_docs
lookin ingest /data/zim --output-name local_docs
lookin ingest --source-folder --output-name all_zims
lookin ingest --collection local_docs --output-name local_docs_db
```

The CLI accepts individual `.zim` files, directories, the active ZIM source folder, or a named collection. Directories are expanded recursively to every `.zim` file they contain. `--source-folder` ingests the active ZIM source folder configured with `lookin config set-zim-source`; `--collection <collection_id>` ingests every `.zim` file referenced by that collection and marks it active for startup auto-load. Always pass `--output-name` so the generated vector database has an explicit name.

## Vector Database CLI (`lookin db`)

List local vector databases and switch the database loaded by a running LookIn server.

```bash
lookin db list
lookin db show local_docs
lookin db load local_docs
lookin db use local_docs --server http://localhost:8000
lookin db status
```

Available database commands:

- `list` — Show local databases, discovered by the files their backend writes (`.faiss_flat.index`, `.chunks`, `.bm25`)
- `show <name>` — Inspect the files for one local database
- `load <name>` / `use <name>` — Call the running server's `/load?name=<db>` endpoint to switch the in-memory database
- `status` — Call the running server's `/health` endpoint to show loaded database status

Loading or switching a database changes state inside the running server process, so `db load` and `db status` require LookIn to be running.

## Retrieval Evaluation CLI (`lookin eval`)

Measure retrieval quality on a collection you have already ingested. Questions are
generated from the corpus itself, so every gold answer is known by construction and
nothing needs labelling by hand.

```bash
lookin eval local_docs_db
lookin eval local_docs_db --top-k 10 --sample 100
lookin eval local_docs_db --baseline evals/baseline.json
lookin eval local_docs_db --seed 7 --json
```

Four question families, each with a different way of knowing the right answer:

| family | how the gold answer is known |
|---|---|
| `passage` | a span copied verbatim out of one chunk — that chunk is the answer |
| `title` | an article's own title — that article's chunks are the answer |
| `signature` | an article's rarest terms — that article's chunks are the answer |
| `nonsense` | words that appear nowhere in the corpus — abstaining is the answer |

`signature` is an **upper bound**: it asks each article about its own rarest vocabulary,
so a real question phrased in shared words scores lower. A low score there is a fact
about your corpus, not necessarily a bug to tune away.

`nonsense` measures **abstention**, reported as a first-class number. A pipeline that
always returns its `top_k` chunks scores 0% and is telling you it cannot distinguish a
real question from gibberish.

Reported per family: recall@k, precision@1, MRR, and abstention rate. Reported once per
run: query latency (p50 / p90 / max, with the cold first call shown separately) and a
per-stage breakdown across embed, BM25, FAISS and fusion, so optimisation targets come
from measurement rather than guesswork.

Caching is bypassed and web search is disabled during a run, so the numbers describe
retrieval rather than cache hits or the network.

Record a baseline before changing retrieval, and compare against it afterwards:

```bash
lookin eval local_docs_db --baseline evals/baseline.json
```

## Collections CLI (`lookin collections`)

Create, inspect, update, delete, select, and ingest ZIM collections from the terminal.

```bash
lookin collections list
lookin collections create local_docs --name "Local Docs" --description "Project documentation"
lookin collections add-files local_docs /data/zim/python.zim /data/zim/sqlite.zim
lookin collections add-files local_docs /data/zim
lookin collections files local_docs
lookin collections update local_docs --description "Python and SQLite docs"
lookin collections ingest local_docs --output-name local_docs_db
lookin collections use local_docs
lookin collections active
lookin collections remove-files local_docs sqlite.zim
lookin collections delete local_docs
lookin collections reset
```

Available collection commands:

- `list` — List metadata-backed collections and any legacy collection folders
- `active` — Show the collection selected for server startup auto-load
- `show <collection_id>` — Show collection metadata and files
- `files <collection_id>` — List files referenced by a collection
- `create <collection_id>` — Create a metadata-backed collection; add `--zim-path <path>` one or more times to seed it from files or directories without copying or linking archives
- `update <collection_id>` — Update `--name` and/or `--description`
- `delete <collection_id>` — Delete collection metadata and any matching legacy collection folder
- `add-files <collection_id> <paths...>` — Add references to existing `.zim` files or every `.zim` file under one or more directories without copying or linking archives
- `remove-files <collection_id> <file_names...>` — Remove selected `.zim` references from the collection
- `ingest <collection_id> --output-name <db>` — Build the named vector database and make the collection active
- `use <collection_id>` — Select the active collection for startup auto-load
- `reset` — Reset `collections.json` and remove matching legacy collection folders; add `--keep-folders` to reset metadata only, or `--server http://localhost:8000` to call `POST /collections/reset`

`lookin collection ...` is accepted as an alias for `lookin collections ...`.

If you already have `.zim` files elsewhere, point LookIn at that folder before listing or installing files:

```bash
curl -X PUT http://localhost:8000/zim/source-folder \
  -H "Content-Type: application/json" \
  -d '{"path": "/data/zim"}'
```

You can also register a single existing ZIM file without changing the source folder:

```bash
curl -X POST http://localhost:8000/zim/register \
  -H "Content-Type: application/json" \
  -d '{
    "path": "/data/zim/stackoverflow.com_en_all.zim",
    "file_id": "stackoverflow.com_en_all",
    "title": "Stack Overflow"
  }'
```
