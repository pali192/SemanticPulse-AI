# SemanticPulse AI

**Hybrid Search & Web Intelligence Platform**

SemanticPulse AI is a local search engine and retrieval evaluation workbench for text collections. It builds Elasticsearch indices from JSONL, generates MiniLM embeddings locally, and lets you compare keyword, semantic, and hybrid retrieval against the same corpus. Search, document previews, system metrics, and evaluation work without API keys.

- **Search** over full documents with BM25 or local embeddings, apply metadata filters, and inspect rank contributions in hybrid results.
- **Evaluate** on labeled queries with ranked metrics, measured latency, and paired confidence intervals.
- **Experiment** with tokenizer-aware passage retrieval and inspect the matched excerpt. Grounded answer generation is optional and disabled by default.

## Architecture

```mermaid
flowchart LR
    Corpus["Local JSONL or BEIR SciFact"] --> Import["Validate, normalize and batch"]
    Import --> Encoder["Pinned MiniLM encoder"]
    Import --> Index["Elasticsearch"]
    Encoder --> Index
    Index --> BM25["BM25 title and body"]
    Index --> KNN["Cosine HNSW"]
    BM25 --> Retrieval["Search service and RRF"]
    KNN --> Retrieval
    Retrieval --> API["FastAPI and Jinja workspace"]
    Retrieval --> Bench["Evaluation CLI"]
    Bench --> Artifact["Latest evaluation JSON"]
    Artifact --> API
    API -->|Explicit answer request| LLM["Optional OpenAI or Anthropic"]
```

The [CLI](src/semanticpulse/cli.py) owns data and index writes, the [search service](src/semanticpulse/search.py) ranks documents, and the [evaluator](src/semanticpulse/evaluate.py) measures retrieval with stored judgments.

Python 3.12 is the reference runtime. FastAPI and Pydantic handle the API and configuration. The default Elasticsearch server is 8.19.26 and the pinned Python client is 8.19.1. The benchmark tables below retain their original 8.19.1 server environment. Sentence Transformers runs MiniLM locally. Jinja, CSS and vanilla JavaScript serve the interface. uv locks dependencies, Pytest covers critical behavior, and Docker Compose runs the platform.

## Quick start with Docker

Use Docker with Compose 2.24 or newer. Allow approximately 4 GB of Docker VM memory for the two containers, with extra headroom for development tools. First-time setup requires network access for the image, dependencies and model.

```sh
docker compose up -d --build --wait
docker compose run --rm app semanticpulse setup-model
docker compose exec app semanticpulse init-index
docker compose exec app semanticpulse ingest datasets/sample/corpus.jsonl --dataset sample
docker compose exec app semanticpulse evaluate datasets/sample --dataset sample
```

Open [the workspace](http://127.0.0.1:8000/) and try **What keeps streets cooler?** in all three modes. The sample contains eight original synthetic documents and three simple judgments for smoke testing. Open [the API reference](http://127.0.0.1:8000/docs) for request schemas.

Both published ports bind to loopback. Within Compose, the app binds to its container network and uses `http://elasticsearch:9200`. Elasticsearch data, model weights and evaluation output have separate named volumes. The app runs as a non-root user and reads the host's `datasets/` directory through a read-only mount. `docker compose down` stops the services and preserves the volumes. On Linux, if Elasticsearch reports an insufficient `vm.max_map_count`, consult the startup logs and [Elastic's Docker requirements](https://www.elastic.co/docs/deploy-manage/deploy/self-managed/install-elasticsearch-docker-prod).

### Upgrade an existing local Compose deployment

Before upgrading a deployment with data you need to keep, take an Elasticsearch snapshot and confirm that it can be restored. An upgraded Elasticsearch data directory cannot be downgraded by swapping the image tag. [Elastic upgrade preparation](https://www.elastic.co/docs/deploy-manage/upgrade/prepare-to-upgrade) · [Elasticsearch 8.19.26 release notes](https://www.elastic.co/guide/en/elasticsearch/reference/8.19/release-notes-8.19.26.html)

From this directory, pull the patch and rebuild the app under the **same Compose project name** so it reuses the existing named volumes. Then check the server version and application readiness. Existing document indices remain the source of retrieval data. If passage retrieval is configured, follow the recovery procedure below for legacy or UUID-mismatched indices.

```sh
docker compose pull elasticsearch
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:9200/
curl -fsS http://127.0.0.1:8000/api/v1/ready
```

Release verification used fresh Compose volumes on Apple Silicon, downloaded the model during explicit setup, and passed sample retrieval, evaluation, and real document and passage tests against Elasticsearch 8.19.26. The existing workspace deployment was left in place.

## Host development and SciFact

Install uv and use it to provision Python 3.12, or use an existing Python 3.12 installation. The project lock covers macOS and Linux. You can run just Elasticsearch in Docker and keep the API, model and evaluation output in the workspace.

```sh
uv sync --locked --python 3.12 --extra model --extra llm
docker compose up -d --wait elasticsearch
uv run --no-sync semanticpulse setup-model
uv run --no-sync semanticpulse prepare-scifact

export ELASTICSEARCH_INDEX=semanticpulse-scifact-v1
uv run --no-sync semanticpulse init-index
uv run --no-sync semanticpulse ingest datasets/generated/scifact/corpus.jsonl --dataset scifact --beir-source SciFact
mkdir -p artifacts
run_dir="$(mktemp -d artifacts/scifact-document.XXXXXX)"
uv run --no-sync semanticpulse evaluate datasets/generated/scifact --dataset scifact --output "$run_dir/summary.json"
EVALUATION_PATH="$run_dir/summary.json" uv run --no-sync semanticpulse serve
```

If the Compose app is already using port 8000, run the host app with `APP_PORT=8001`. Copy `.env.example` to `.env` if you want to persist overrides. Defaults support the sample and a standalone Elasticsearch on `127.0.0.1:9200`. With the dependencies, images and model already available, run the core with local files only. `HF_HUB_OFFLINE=1` also forces Hugging Face offline mode. The service loads the model on the first semantic request or readiness check and reuses it. `setup-model` is the explicit download command.

### Datasets and rights

The benchmark uses the BEIR SciFact distribution. The CLI downloads the archive over HTTPS and verifies BEIR's MD5 fingerprint `5f7d1de60b170fc8027bb7898e2efca1`. Its 5,183 documents are in `corpus.jsonl` and 1,109 queries are in `queries.jsonl`. Train and test qrels contain 809 and 300 distinct queries respectively. Qrels are TSV with `query-id`, `corpus-id` and integer `score` columns. [BEIR SciFact distribution](https://huggingface.co/datasets/BeIR/scifact)

Cite Wadden et al. (EMNLP 2020) for SciFact and Thakur et al. for BEIR. AllenAI's repository license lists CC BY 4.0 for claims and evidence annotations and ODC-BY 1.0 for S2ORC abstracts. AllenAI's dataset card lists different terms for its distribution. The project ships only the download manifest and original synthetic sample. Consult the terms of the distribution you use before redistribution and preserve attribution. [SciFact paper](https://aclanthology.org/2020.emnlp-main.609/), [BEIR paper](https://arxiv.org/abs/2104.08663), [repository license](https://github.com/allenai/scifact/blob/master/LICENSE.md), [AllenAI dataset card](https://huggingface.co/datasets/allenai/scifact)

The project source and original synthetic sample are separate from the third-party dependencies, Elasticsearch, the MiniLM model, and SciFact. Model weights are downloaded during explicit setup. Elasticsearch, the Python dependencies, and MiniLM have their own licensing terms. [Elasticsearch licensing](https://www.elastic.co/licensing/elastic-license) · [MiniLM model and license](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/c9745ed1d9f207416be6d2e6f8de32d1f16199bf)

For a custom collection, supply JSONL records with `title`, `text`, and `source`, plus optional `original_id`, HTTP(S) `source_url`, ISO `published` date, and `tags`. Run `semanticpulse ingest path/to/corpus.jsonl --dataset my-corpus` after index initialization.

## Search and evaluation

```sh
curl -fsS http://127.0.0.1:8000/api/v1/search -H 'Content-Type: application/json' -d '{"query":"What keeps streets cooler?","mode":"hybrid","top_k":5,"filters":{"dataset":"sample"}}'
```

- **Keyword** uses Elasticsearch BM25 over title and body with a title boost of 2. Its score measures lexical relevance.
- **Semantic** encodes the query with the same pinned revision used for ingestion and searches an HNSW cosine vector index. Elasticsearch returns cosine scaled as `(1 + cosine) / 2`.
- **Hybrid** retrieves an independent pool from both strategies and sums `1 / (rank_constant + rank)` for each branch in which a document appears. RRF avoids mixing score scales and discards score magnitude. Its results depend on branch rankings and candidate depth. Stable document IDs break fused score ties. ANN candidate selection remains approximate.

All strategies accept the same exact metadata filters and inclusive date ranges. Filters on approximate vector search apply inside candidate retrieval. The displayed count is the number of returned results. Scores have strategy-specific units.

Ingestion validates the full file before writes, up to 25,000 unique records and 64 MiB per file. Stable IDs use dataset plus source ID, or normalized content hash when no source ID exists. Separate source IDs preserve benchmark judgments even when texts match. Changed records overwrite their stable ID. A retry skips already written records with the same metadata/content/model fingerprint. Bulk writes can partially succeed and are visible as completed batches. The CLI reports rejected IDs and returns a nonzero exit code for item failures. Concurrent imports with different values for the same ID use Elasticsearch's last-write behavior. Run imports against a given dataset serially if the input versions differ. The compatibility check rejects a different schema or embedding revision. Use a new index name for changes that require reindexing.

MiniLM emits 384 dimensions. Its input limit is 256 tokens including special tokens. The model embeds the title and leading text when a document exceeds that limit. The `embedding_truncated` flag surfaces this in the API and preview, while BM25 and document detail retain the full text.

### Measured SciFact results

Run on **9 December 2026, 00:26 CET**, using the 300-query BEIR test split, 5,183 indexed documents, Python 3.12.16 on Apple Silicon (10 logical CPUs), Elasticsearch 8.19.1 in Docker Desktop, and the pinned MiniLM model on CPU. The evaluation used unmodified defaults, a 50-result pool per hybrid branch, 200 ANN candidates, RRF constant 60, and a disabled cache.

| Strategy | Precision@10 | Recall@10 | MRR@10 | nDCG@10 | Mean ms | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.0743 | 0.6777 | 0.5149 | 0.5494 | 4.34 | 3.87 | 7.21 |
| Semantic | 0.0883 | 0.7833 | 0.6047 | 0.6451 | 11.91 | 11.30 | 14.34 |
| Hybrid | 0.0873 | 0.7877 | 0.6332 | 0.6632 | 21.13 | 20.63 | 24.50 |

Hybrid achieved the highest nDCG@10, MRR@10 and recall@10. Semantic achieved the highest precision@10. The full import took 168.29 seconds at 30.80 documents/s including model load and batch refresh waits. The model truncated 3,681 document inputs.

Before warm-up, evaluation checks that every positive qrel for the selected queries resolves to a searchable document in the requested dataset. A missing positive aborts the run before writing a successful artifact. The check establishes judged-document presence. Exact identity and content equivalence for the entire corpus are outside its scope.

The evaluator deduplicates results before scoring, uses positive qrels as relevant for precision, recall and reciprocal rank, and uses exponential gains for graded nDCG. Unjudged hits receive zero gain. It takes macro averages across qrels queries, assigning zero to queries with only nonpositive judgments. Results are reported at 5 and 10. Three warm-up queries per mode exclude cold model loading from measured time. Search service latency includes compatibility validation, query embedding, Elasticsearch calls and result construction. It excludes the web request and rendering. The artifact includes the mean of Elasticsearch's reported retrieval time separately. Candidate depth and model truncation can materially affect these results. The test set was used for reporting with fixed parameters and should be held out for future comparisons.

`semanticpulse evaluate` writes `artifacts/latest.json` atomically. Use `--output` for a named, write-once run and `--per-query` for a separate JSON file with ranked document IDs, metrics, and latency. Each file omits source text and raw queries. The dashboard displays stored paired 95% bootstrap intervals with comparative deltas and marks intervals that include zero. It serves the summary at `EVALUATION_PATH` and identifies the dataset and split. Use `--limit N` to smoke-test the workflow.

### Passage experiment

The document index continues to hold full text, metadata, and the original vectors. An optional, separately versioned passage index stores one record per parent with nested passage vectors and excerpts. MiniLM tokenizes titles and bodies separately. Each window reserves space for up to 48 title tokens and the model's special tokens, then overlaps the body token IDs. The encoder receives those exact IDs, while tokenizer offsets provide the excerpt. Changed parents replace their nested passages together. Search verifies parent record hashes before returning passages, so old excerpts disappear as soon as the source parent changes.

Elasticsearch nested kNN gives each parent its maximum passage score and diversifies the candidate pool by parent. The service requests up to twice the branch depth, capped by the ANN setting, to help fill results when stale parents are removed. It applies the same indexed parent filters as document retrieval, uses stable document IDs for ranking ties, and fuses document ranks in hybrid mode. This limits candidate crowding from documents with many passages. Maximum scoring can still favor documents with more opportunities for a close match. [Elasticsearch nested kNN](https://www.elastic.co/docs/solutions/search/vector/knn/nested-knn-search)

From the host SciFact setup above, keep `ELASTICSEARCH_INDEX=semanticpulse-scifact-v1` and use new artifact paths for each run. After model setup, run the experiment offline:

```sh
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
mkdir -p artifacts
run_dir="$(mktemp -d artifacts/scifact-passage.XXXXXX)"
run_tag="$(date -u +%Y%m%d%H%M%S)-$$"
for spec in 256-32 192-24; do
  export PASSAGE_SIZE="${spec%-*}" PASSAGE_OVERLAP="${spec#*-}"
  export PASSAGE_INDEX="semanticpulse-scifact-passages-${spec}-${run_tag}" PASSAGE_ANN_CANDIDATES=200
  uv run --no-sync semanticpulse init-passages
  uv run --no-sync semanticpulse ingest-passages datasets/generated/scifact/corpus.jsonl --dataset scifact --beir-source SciFact > "$run_dir/ingest-${spec}.json"
  uv run --no-sync semanticpulse evaluate datasets/generated/scifact --dataset scifact --split train --compare-passages --passage-ingestion "$run_dir/ingest-${spec}.json" --output "$run_dir/train-${spec}.json"
done
```

The two preselected size/overlap pairs share 200 ANN candidates, a hybrid branch depth of 50 and RRF constant 60. Selection uses passage hybrid nDCG@10 across the 809 train queries, with lower p95 latency as the tie-breaker. The test comparison reruns all five strategies with identical qrels and cutoffs, caching disabled and three warm-ups per strategy. The test results already observed in iteration 001 make this a comparative experiment on a known test set.

The paired analysis counts nDCG@10 improvements, drops and ties by query. A fixed-seed percentile bootstrap with 2,000 resamples estimates uncertainty in the mean paired difference. Subsets classify a query by all its positive judgments. A query enters the “all truncated” or “none truncated” group only when every positive document has the corresponding original truncation flag. Queries with both kinds enter “mixed.” Missing parents and queries without positive judgments have separate groups. Each group reports whole-query nDCG@10.

| Train configuration | Passage semantic nDCG@10 | Passage hybrid nDCG@10 | Passage hybrid p95 |
| --- | ---: | ---: | ---: |
| **256 / 32** | 0.68107 | **0.67600** | 58.16 ms |
| 192 / 24 | 0.68144 | 0.67213 | 64.07 ms |

Compare the train summaries and freeze the selected configuration before testing. The historical winner was 256/32. This example continues in the same shell and uses that selection.

```sh
export PASSAGE_INDEX="semanticpulse-scifact-passages-256-32-${run_tag}"
export PASSAGE_SIZE=256 PASSAGE_OVERLAP=32 PASSAGE_ANN_CANDIDATES=200
uv run --no-sync semanticpulse evaluate datasets/generated/scifact --dataset scifact --split test --compare-passages --passage-ingestion "$run_dir/ingest-256-32.json" --output "$run_dir/test-summary.json" --per-query "$run_dir/test-per-query.json"
APP_PORT=8002 EVALUATION_PATH="$run_dir/test-summary.json" uv run --no-sync semanticpulse serve
```

#### SciFact test comparison

The comparison ran on 9 December 2026 using 300 test queries and all 5,183 parents. This run used MiniLM on CPU with `OMP_NUM_THREADS=4` and Elasticsearch 8.19.1 in Docker Desktop. The three document strategies reproduced the historical quality metrics. The table uses latency from the new comparison.

| Strategy | Precision@10 | Recall@10 | MRR@10 | nDCG@10 | Mean ms | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.0743 | 0.6777 | 0.5149 | 0.5494 | 4.14 | 3.95 | 5.44 |
| Document semantic | 0.0883 | 0.7833 | 0.6047 | 0.6451 | 9.30 | 9.01 | 10.83 |
| Document hybrid | 0.0873 | 0.7877 | 0.6332 | 0.6632 | 19.58 | 19.22 | 21.76 |
| Passage semantic | 0.0907 | 0.8083 | 0.6150 | 0.6593 | 16.55 | 16.29 | 18.61 |
| Passage hybrid | 0.0887 | 0.7983 | 0.6355 | 0.6698 | 49.97 | 49.63 | 56.05 |

Passage semantic gained 0.0142 nDCG@10 and 7.78 ms p95. Passage hybrid gained 0.0066 nDCG@10 and 34.29 ms p95. The paired 95% bootstrap intervals cross zero for both comparisons (semantic −0.0039 to +0.0323, hybrid −0.0053 to +0.0195). The mean nDCG@10 gain was larger for the 214 queries whose positive judgments were all truncated (semantic +0.0371, hybrid +0.0201). The 75 queries with exclusively untruncated positive judgments declined (semantic −0.0385, hybrid −0.0236). Document retrieval remains the default given the added latency and uncertainty in the overall gain.

The selected index added 9,887 passages with 2,020,668 encoded tokens, or about 204 tokens per passage. Its longest encoded passage was 256 tokens. Initial indexing took 87.92 seconds at 112.46 passages/s after the existing document index was prepared. At test time the passage store used 88.05 MB in addition to the 53.59 MB document store, bringing primary storage to 141.65 MB. Store size can vary as Elasticsearch merges segments.

The Docker sample still uses document retrieval. To enable the experiment in the app, set `PASSAGE_INDEX`, `PASSAGE_SIZE`, and `PASSAGE_OVERLAP` to match the index and start the host app. Clear `PASSAGE_INDEX` to return to the document configuration. Each passage index binds its tokenizer window configuration to a specific canonical document index name and UUID. Initialization and ingestion validate the configured total token budget against the locally prepared model before writes. Readiness also checks the budget. The pinned MiniLM supports 256 total input tokens. After changing source documents, update the document index and rerun `ingest-passages`. A passage group can temporarily be absent from results between those writes. Keep the two original indices while experimenting with new names.

### Recover a passage index after rebuilding or restoring a parent

Inspect the canonical document index UUID and the passage index metadata when Elasticsearch reuses the document index name after a rebuild or restore. A missing passage parent UUID means the passage index predates this release. Both legacy indices and UUID mismatches require a fresh passage index. Pause imports and remove `PASSAGE_INDEX` from the current service configuration to keep it in document mode while preparing the replacement. Use an available loopback port for the candidate process.

```sh
export ELASTICSEARCH_INDEX=semanticpulse-scifact-v1
export PASSAGE_SIZE=256 PASSAGE_OVERLAP=32
curl -fsS "http://127.0.0.1:9200/${ELASTICSEARCH_INDEX}/_settings/index.uuid?flat_settings=true"
curl -fsS http://127.0.0.1:9200/semanticpulse-scifact-passages-256-32-v1/_mapping

# Use an unused versioned name and ensure the canonical corpus is already indexed.
PASSAGE_INDEX=semanticpulse-scifact-passages-256-32-v2 uv run --no-sync semanticpulse init-passages
PASSAGE_INDEX=semanticpulse-scifact-passages-256-32-v2 uv run --no-sync semanticpulse ingest-passages datasets/generated/scifact/corpus.jsonl --dataset scifact --beir-source SciFact

# Check the replacement with a separate local process before switching your service.
PASSAGE_INDEX=semanticpulse-scifact-passages-256-32-v2 APP_PORT=8002 uv run --no-sync semanticpulse serve
```

From another shell, check the candidate process:

```sh
curl -fsS http://127.0.0.1:8002/api/v1/ready
curl -fsS http://127.0.0.1:8002/api/v1/search -H 'Content-Type: application/json' -d '{"query":"physical activity and heart health","mode":"semantic","filters":{"dataset":"scifact"}}'
```

Check for passage indexing and a best passage in the returned results. Then set the service's `PASSAGE_INDEX` to the verified replacement and restart it. Retain the old index until you explicitly decide to remove it. External versions still protect newer groups from delayed older writes within the same parent generation.

The full historical artifact, ingestion reports, train runs, test summary and query-level output are generated locally under `artifacts/` and ignored. This README's aggregate tables provide compact evidence suitable for future publication. Review repository and dataset terms before publishing any benchmark exports.

## Optional AI answers

Install the `llm` extra for a host runtime. The Compose image includes the SDKs. Set `LLM_ENABLED=true` and select `LLM_PROVIDER=openai` or `LLM_PROVIDER=anthropic` in `.env`. Set the corresponding `OPENAI_API_KEY` and `OPENAI_MODEL`, or `ANTHROPIC_API_KEY` and `ANTHROPIC_MODEL`. Restart the host app or recreate the Compose app after changing its environment. Answer generation stays disabled by default.

The **Generate Answer** action sends the question and at most five bounded document excerpts to the selected external provider. The provider receives instructions to treat document content as untrusted and cite supplied reference IDs. For passage results the provider receives the matched excerpt when the reloaded parent still has the same record hash. A changed parent supplies its current bounded prefix, and a missing parent is omitted. Document and keyword-only results also use bounded prefixes. The server validates that cited identifiers belong to the supplied source set. Citation validation establishes reference membership only. Model responses may contain factual errors or follow malicious text. Provider calls are mocked in tests and live provider acceptance remains unverified. Keep sensitive queries and documents in local retrieval.

## Operations and development

| Endpoint | Purpose |
| --- | --- |
| `GET /api/v1/health` | Application liveness |
| `GET /api/v1/ready` | Compatible Elasticsearch index and loadable local model |
| `GET /api/v1/stats` | Index count, model state and process metrics |
| `GET /api/v1/filters` | Indexed metadata values for filters |
| `POST /api/v1/search` | Ranked retrieval |
| `GET /api/v1/documents/{id}` | Document detail and source metadata |
| `GET /api/v1/evaluation/latest` | Latest evaluation or an empty state |
| `GET /api/v1/providers/status` | Provider configuration status |
| `POST /api/v1/answer` | Explicit grounded generation |

Readiness checks that the index and model are available. An empty index can still be ready. Only the CLI initializes and writes the index. The in-process bounded TTL/LRU cache keys by normalized query, result limit, mode, filters and Elasticsearch index generation counters. Refresh and write counters allow a separate ingestion process to invalidate earlier entries. Frequent writes or refreshes can reduce cache reuse. One response in flight during ingestion can reflect different refresh points. Run benchmarks on a quiet index. Counters and latency samples reset with the app, while evaluation JSON persists. Structured logs contain method, route template, duration and status. Query text, document bodies and credentials are omitted.

```sh
uv sync --locked --python 3.12 --extra llm
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest -m 'not real' --cov=semanticpulse --cov-report=term-missing

# After installing the model extra, caching MiniLM and starting Elasticsearch:
RUN_REAL=1 HF_HUB_OFFLINE=1 uv run --no-sync pytest -m real
```

Independent local release verification passed **41 tests**, including three real Elasticsearch and MiniLM integration tests against server 8.19.26, with **91.40% statement** and **79.53% branch coverage** in the combined run. The fresh-volume Docker quick start was also verified locally. GitHub-hosted CI and live LLM providers remain unverified.

CI defines independent lightweight checks and a container build, plus manually triggered real retrieval tests. The default tests require no Docker, weights or API keys. The real suite creates and deletes its own temporary index. Local checks do not establish that GitHub Actions has run.

### Deployment limits and next steps

The default configuration is for a trusted local single-user machine. Compose disables Elasticsearch authentication and binds host ports to loopback. The app has no production authentication, tenant isolation, distributed cache, high availability or production-grade secret management. Keep the ports private. The application escapes retrieved content, bounds API requests, applies network timeouts and exposes administration through the CLI. This setup has no public deployment guarantees or comprehensive prompt injection protection.

Passage retrieval uses more vectors and adds a parent lookup to semantic search. Its applicability depends on the measured relevance and latency for the target collection.
