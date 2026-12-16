# ScholarSearch

A search engine for malware-detection research papers, and a testbed for
comparing retrieval methods on the same 15,000 papers: BM25, SPECTER2 dense
vectors, HNSW, hybrid fusion, and ColBERT and cross-encoder reranking.

Papers come from OpenAlex, data lives in S3, and experiments run on temporary
EC2 workers that shut themselves down.

## Results

15,000 papers, 100 queries, run on a 2-vCPU EC2 worker in November 2026
(config: [`rerank-15k`](experiments/rerank-15k.json)).

| Method | NDCG@10 | MRR@10 | Median latency |
|---|---|---|---|
| BM25 | 0.713 | 0.713 | 32 ms |
| Dense (exact) | 0.528 | 0.592 | 14 ms |
| Dense (HNSW) | 0.524 | 0.587 | 0.5 ms |
| Hybrid | 0.695 | 0.746 | 46 ms |
| Hybrid (HNSW) | 0.696 | 0.752 | 33 ms |
| Hybrid + ColBERT | 0.841 | 0.847 | 111 ms |
| Hybrid + cross-encoder | **0.855** | **0.885** | 6,389 ms |

- **Reranking helps most.** Both rerankers reorder hybrid's results and beat
  every first-stage method.
- **ColBERT is the best trade-off.** It comes within 0.014 NDCG of the
  cross-encoder at about 1/58 of the latency.
- **HNSW costs almost no quality.** Dense search gets about 25 times faster
  and loses 0.003 NDCG.
- **Dense search alone is weakest.** Missing abstracts may be part of the
  reason, because the judge labels papers without enough information as
  irrelevant.

How to read these numbers:

- Relevance was judged by `gpt-4o-mini`, **not by people**, and only for papers
  that at least one method returned. MRR counts only papers labeled 2
  ("directly addresses the query").
- Latency covers search and reranking. It excludes encoding the query with
  SPECTER2, loading data and building indexes.
- ColBERT's latency assumes paper embeddings are already stored. Encoding 5,186
  papers took about 64 minutes.
- The committed
  [`comparison_report.json`](artifacts/evaluation/v1/comparison_report.json) is
  an earlier run of BM25, dense and hybrid only. Its NDCG is higher (0.753,
  0.550 and 0.731) because the rerankers later found more relevant papers,
  which raised the ideal score that NDCG is measured against.

## How it works

```mermaid
flowchart TD
    A[OpenAlex API] -->|ingest, curate| B[(S3: 15K papers)]
    B -->|SPECTER2| C[(S3: embeddings)]
    B --> D[BM25]
    C --> E[Dense: exact or HNSW]
    D --> F[Hybrid: reciprocal rank fusion]
    E --> F
    F -->|top candidates| G[ColBERT or cross-encoder]
    G --> H[LLM judge: new pairs only]
    H --> I[(S3: NDCG, MRR, latency report)]
```

There are two ways to search:

- **Experiments** (`run_experiments`) use an in-memory Python BM25 and Faiss.
  The results above come from here.
- **Interactive search** (`search`) uses an OpenSearch index and supports
  BM25, dense and hybrid. Reranking is not connected to it yet.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

### 1. Offline, with no AWS account or API keys

```bash
git clone https://github.com/vinayhpandya/search-algorithms.git
cd search-algorithms

# Run the tests
uv run python -m unittest discover -s tests

# Recompute BM25, dense and hybrid scores from the committed results
uv run python -m scholarsearch.eval_judge report \
  --retrieval artifacts/evaluation/v1/retrieval_results.json \
  --labels artifacts/evaluation/v1/llm_judgments.jsonl \
  --out /tmp/report.json
```

### 2. Local BM25 search

Needs Docker. OpenAlex may also require an API key, set as `OPENALEX_API_KEY`.

```bash
docker compose up -d opensearch

uv run python -m scholarsearch.ingest --root artifacts --query "malware detection" --max-pages 2
uv run python -m scholarsearch.curate --root artifacts --query "malware detection" --format parquet
uv run python -m scholarsearch.index  --root artifacts --query "malware detection"

uv run python -m scholarsearch.search --mode bm25 \
  --index scholarsearch-malware-v1 --query "graph neural network malware detection"
```

Dense and hybrid search also need SPECTER2 embeddings and a separate Python
environment. See [PR4_SETUP.md](PR4_SETUP.md) and [PR5_SETUP.md](PR5_SETUP.md).

> The Docker setup has OpenSearch security turned off. Never expose port 9200
> to the internet.

### 3. Full experiments on AWS

**This creates billable resources.** Read [infra/aws/README.md](infra/aws/README.md)
first.

```bash
./scripts/package_source.sh            # upload code, configs and eval inputs
cd infra/aws/experiment-worker
terraform init
terraform apply -var config_name=baseline-15k
terraform destroy                      # afterwards, remove the role and security group
```

`rerank-15k` also needs `install_ml=true` and an OpenAI key stored in SSM. That
run took about 1.5 hours and cost $0.05 in judging, plus EC2 time.

To use your own AWS account, replace the bucket name in
`scripts/package_source.sh`, `experiments/*.json` and the Terraform variables.

## AWS infrastructure

Terraform modules in [`infra/aws/`](infra/aws/), all defaulting to `us-west-2`:

| Module | Creates | When it finishes |
|---|---|---|
| `persistent` | Private, encrypted S3 bucket | Stays; protected from `terraform destroy` |
| `ephemeral` | EC2 instance running OpenSearch | Runs, and bills, until you destroy it |
| `embedding-worker` | EC2 instance that generates SPECTER2 embeddings | Stops, but its disk still bills until destroyed |
| `experiment-worker` | EC2 instance that runs one experiment config | Terminates itself |

No instance accepts inbound connections; access is through AWS Session Manager.
Both workers have a maximum-runtime cutoff, and their S3 data access is limited
to one experiment folder.

## Project layout

```
scholarsearch/    Current pipeline: ingest, embed, index, search, evaluate
experiments/      Experiment configs (JSON)
infra/aws/        Terraform modules
scripts/          Uploads code and inputs for the AWS workers
tests/            Offline tests for scholarsearch
artifacts/        Committed queries, judgments and results
docs/             Write-up of the original experiment
data/ index/ search/ eval/ rqvae/    Original experiment (v1)
```

## More documentation

- [STAGE1_STAGE2.md](STAGE1_STAGE2.md): ingestion and the first ANN benchmark
- [PR4_SETUP.md](PR4_SETUP.md): SPECTER2 embeddings
- [PR5_SETUP.md](PR5_SETUP.md): OpenSearch HNSW and hybrid search
- [PR6_SETUP.md](PR6_SETUP.md) and [PR6_EXPERIMENT_B.md](PR6_EXPERIMENT_B.md):
  Faiss benchmarks and the 15K corpus
- [SCHOLARSEARCH_EVALUATION_V1.md](SCHOLARSEARCH_EVALUATION_V1.md): a stricter
  evaluation process with human-reviewed judgments, not yet used for the
  results above
- [docs/malware-search-v1.md](docs/malware-search-v1.md): the original
  40-query experiment, including learning to rank and semantic IDs

## Limitations

- No human has checked the 15K relevance judgments.
- The corpus covers one topic, "malware detection", so results may not carry
  over to other fields.
- Some papers have no abstract, which hurts both search and judging.
- The rerank report is stored in S3 and is not yet committed here.

## Roadmap

- [ ] Commit the `rerank-15k` report
- [ ] Have people check a sample of the LLM judgments
- [ ] Store ColBERT paper embeddings so they can be reused
- [ ] Public website: a search API and page using hybrid + ColBERT
- [ ] Expand beyond malware to wider security research
