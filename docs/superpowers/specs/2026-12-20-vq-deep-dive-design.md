# Vector Quantization Deep-Dive — Design

**Date:** 2026-12-20
**Approach picked:** A + C (one master markdown, its HTML copy, plus a real benchmark that draws the graphs)

## Intent and the why

The owner is preparing for **senior AI engineer interviews**. They want to understand vector
quantization (VQ) well enough to **choose a scheme and a vector DB configuration in a real
system and explain why**, with the intuition behind each choice, not only the definitions.
They learn best from flowcharts, graphs and anything else visual.

The document builds on two things already in the repo:

- `01_vector_quantization_beginner.ipynb`: builds SQ, PQ and BQ by hand in NumPy, then
  compares them in four Qdrant collections (20k synthetic 128-D vectors) for RAM against recall.
- `vector-quantization-guide.md`: concepts, the maths, storage tables, PQ/RVQ/VQ-VAE, and a
  short table on choosing a method.

The deep-dive goes past both. They stay as they are.

## Goals

1. **One master markdown file**, `vector-quantization-deep-dive.md` in the repo root, that you
   can read top to bottom before an interview. Planned sections:
   1. Intuition first: why quantize (RAM is the bill), and the memory, latency and recall triangle.
   2. The maths, kept short: distortion, how quantization error affects inner products, and
      asymmetric vs symmetric distance computation (ADC vs SDC).
   3. The families, each with a mechanism flowchart, its compression ratio, and when it breaks:
      FP16/BF16, INT8 scalar, binary (1-bit, plus 1.5-bit and 2-bit as in Qdrant), PQ / OPQ,
      IVF-PQ, residual/additive quantization, ScaNN anisotropic quantization, RaBitQ, and
      Matryoshka truncation used together with quantization.
   4. The search pipeline in production: oversampling, rescoring with original vectors,
      where the originals live (RAM, disk or mmap), HNSW together with quantization, and
      filtering interactions.
   4b. **Reading real memory numbers**: the owner's own Qdrant Web UI screenshots
      (collections list of `fp32_exact/sq/pq/bq`, and the Memory tab in RAM and Disk views),
      saved to `assests/` and annotated. Teaches heap RAM vs page cache vs disk, why `fp32_exact`
      shows ~0 B of vector RAM (memory-mapped originals counted as cache) while "Expected cache"
      is the real working set, why payload files look large (preallocated storage), and how the
      quantized collections differ (quantized codes held in RAM, originals on mmap). Also points
      at the UI's "ANN Recall" tab as a quick eval tool.
   5. **Evaluation**: recall@k against exact search, nDCG/MRR on labelled qrels, the gap
      between ANN recall and end-task (RAG answer) quality, latency p50/p95/p99, QPS, RAM and
      disk, build time, and how to set up an evaluation harness and a regression gate.
      Mentions MTEB, BEIR and ann-benchmarks / VectorDBBench.
      **ANN Recall gets its own subsection** (requested by the owner): what ANN recall@k
      measures (overlap of ANN top-k with exact top-k), how Qdrant's Web UI "ANN Recall" tab
      computes it, the equivalent in code (`query_points` with
      `search_params=SearchParams(exact=True)` as ground truth vs the default HNSW and
      quantized search), how `hnsw_ef`, oversampling and rescoring move it, what recall target
      is "good enough" for RAG (and why 0.95 ANN recall can still hurt answers), and a recall
      flowchart. The benchmark reports ANN recall per collection so the numbers match what the
      UI tab shows.
   6. **Vector DB survey**: Pinecone, Qdrant, Weaviate, Milvus/Zilliz, pgvector,
      Elasticsearch/OpenSearch, Redis, LanceDB, Chroma, FAISS. One comparison table covering
      which quantization types each offers, rescoring, on-disk support, managed vs self-hosted,
      filtering and hybrid search. Then a short note per DB on what is unusual about it.
   7. **"Adapt the vector DB to the requirement"**: a large decision flowchart from the
      requirements (corpus size, dimension, recall target, latency SLO, budget, update rate,
      filtering, ops capacity) to a DB, an index and a quantization setting. **The owner's
      "my DB" is this repo's Docker Qdrant**, so the section is anchored on it: a requirement →
      Qdrant config map (`quantization_config` type, `always_ram`, `on_disk` for vectors and
      HNSW, `oversampling`/`rescore`, `hnsw_config` m/ef_construct, payload indexes,
      segments/shards), with concrete `qdrant-client` snippets tuned for each requirement
      profile, each tied to the benchmark numbers. Then 4–5 interview-style worked scenarios
      (10M-doc enterprise RAG, 1B-vector e-commerce, startup MVP, multi-tenant SaaS,
      edge/on-device), each answered first as "how I'd set up Qdrant" and then "when I'd pick a
      different DB instead".
   8. **Senior production Q&A**: about 25–35 interview-style questions, each with a concise
      model answer (trade-offs, numbers, failure modes, what they'd measure). Some are
      scenario or debugging style ("recall dropped after we turned on BQ, what do you check?").
   9. Cheat sheet and references (papers with links, official docs).
2. **Visuals everywhere**: Mermaid flowcharts inline; figures from papers and docs downloaded
   into `assests/` and embedded with relative links, each with a source caption; benchmark
   graphs (below) embedded.
3. **Benchmark (approach C)**: a Python script that runs against the Docker Qdrant
   (`localhost:6335`) and writes PNG charts into `assests/`. Charts planned:
   - recall@10 against memory per vector, for none / SQ / BQ / PQ
   - recall@10 against the oversampling factor, with and without rescoring (BQ and SQ)
   - latency p50/p95 per configuration
   - a bar chart of RAM footprint
   - the results table, also written as a markdown table into the doc
4. **HTML copy**: `vector-quantization-deep-dive.html`, generated from the same markdown, with
   Mermaid diagrams rendered, maths rendered, images embedded, and a clean readable design
   (frontend-design skill). The markdown stays the single source of truth.
5. **Research sourcing**: papers and figures found with the Firecrawl research index and web
   search (Hugging Face pages reached through Firecrawl, because the HF connector isn't
   authorized). Every claim with a number is either cited or comes from our own benchmark.

## Non-goals

- Not changing notebook 01 or the existing guide.
- Not a course notebook. No exercises.
- Not a vendor pricing comparison with exact dollar figures. Prices change; cost is covered
  in principle (RAM per vector and so on), with links.
- Not benchmarking DBs other than Qdrant. The other DBs are covered from their docs.

## Anti-goals (would make it a failure even if it works)

- Generic "it depends" answers without a decision rule or a number to anchor on.
- Unsourced or invented benchmark numbers, or vendor marketing claims presented as fact.
- Hot-linked images that break offline. All images must be local in `assests/`.
- A wall of text with no visuals, or visuals with no intuition explained.

## Constraints

- Windows, PowerShell, uv venv in `.venv`, Python ≥3.10.
- Docker Qdrant `qdrant/qdrant:v1.20.4` on `127.0.0.1:6335`; `qdrant-client==1.20.1`.
- `scripts/` is git-ignored (maintainer-only), so the benchmark lives in `benchmarks/`.
- The folder is named `assests/` (sic). Keep that name; the owner chose it.
- Image licensing (owner decision): the repo pushes to a **public** GitHub remote, so
  downloaded paper/vendor figures stay **local only**: saved in `assests/figures/`, which is
  added to `.gitignore`. Committed images are only our own: benchmark charts
  (`assests/charts/`) and the owner's Qdrant UI screenshots. Every external figure has a
  source caption, and the markdown also gives a link to the source so a fresh clone without
  the figures still points to them.

## Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| A. One master markdown plus a generated HTML copy | Long, but one place to study from; searchable | **Picked** |
| B. A chapter folder `docs/vq/` with per-chapter HTML | Easier to dip into; harder to read straight through; links between chapters drift | Rejected |
| C. A real benchmark producing graphs (add-on to A/B) | More work and needs Docker running; gives real curves and interview stories | **Picked together with A** |

## Decided by the owner

- Purpose: senior AI engineer interview prep, focused on how to choose in a real system and why.
- Format: markdown as the source, plus HTML. Images downloaded into `assests/` and embedded.
- Downloaded external figures are kept local only (git-ignored); only our own images are committed.
- "My vector DB" means this repo's Docker Qdrant setup.
- Content must include: detailed flowcharts, research (internet, papers, Hugging Face), senior
  production Q&A, evaluation, and a vector DB survey with guidance on adapting to requirements.
- Approach A + C.

## Builder's calls (made by Claude, open to correction)

- **Benchmark data:** real embeddings rather than synthetic. Synthetic clusters make binary
  quantization look unrealistically good or bad. Plan: a public pre-embedded dataset from
  Hugging Face (e.g. Qdrant's DBpedia OpenAI `text-embedding-3` 1536-D set), using a 50k
  subset plus 500 held-out queries. Ground truth comes from exact (full-precision) search. If
  the download is impossible, fall back to embedding a public text set with
  `sentence-transformers` (already a dependency).
- **Benchmark deps:** add `matplotlib`, `pandas` and `pyarrow` to a new `benchmark` dependency
  group in `pyproject.toml`, so the core notebook dependencies are untouched.
- **HTML generation:** a small Python build script (`benchmarks/build_html.py`, or in the same
  folder) that converts the markdown to a self-contained HTML page. Mermaid and KaTeX load
  from CDN, and images are referenced relatively from `assests/`.
- **Charts style:** matplotlib, one consistent palette, labelled axes and units, and a source
  note "measured on <date>, Qdrant v1.20.4, <hardware>".
- **Offline HTML:** the build script downloads Mermaid and KaTeX JS/CSS once into
  `assests/vendor/` (git-ignored, re-fetched by the build script on a fresh clone) and the HTML
  references them locally, so it works fully offline (no Node toolchain needed).
- **Maths syntax:** `$...$` and `$$...$$` throughout, which render on GitHub and in the VS Code
  preview; the HTML uses KaTeX auto-render with the same delimiters. Mermaid kept to syntax
  GitHub renders.
- **Length:** about 12–15k words (roughly 1.5–2 hours of reading), ~30 Q&As, each DB note
  ≤150 words. The cheat sheet gives a 10-minute pre-interview skim.
- **Owner's screenshots:** the three Qdrant UI screenshots shared in the conversation are copied
  into `assests/` as `qdrant-ui-collections.png`, `qdrant-ui-memory-ram.png`,
  `qdrant-ui-memory-disk.png`.
- **Commits:** the design doc gets committed. Deliverables get committed only if the owner asks.

## Left to the builder

- Exact section wording, question selection and ordering of the Q&A.
- Which specific paper figures to use (prefer: the PQ diagram from Jégou et al. 2011, the
  anisotropic loss figure from ScaNN (Guo et al. 2020), the RaBitQ figure, the Matryoshka
  figure, and Qdrant/Weaviate doc diagrams where licensing allows).
- Benchmark parameter grid (oversampling values, HNSW `ef`, PQ compression ratios), kept to a
  runtime under about 15 minutes.
