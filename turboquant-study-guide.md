# TurboQuant: Online Vector Quantization with Near-Optimal Distortion

Study notes on **TurboQuant** (Zandieh, Daliri, Hadian, Mirrokni — Google Research /
NYU / Google DeepMind, arXiv [2504.19874](https://arxiv.org/abs/2504.19874), April 2025).
They follow on from `vector-quantization-guide.md` and `01_vector_quantization_beginner.ipynb`.

> **One-line summary:** randomly rotate the vector so every coordinate has the
> *same known* bell-shaped distribution, then round each coordinate with a
> precomputed optimal codebook. For inner products, add a 1-bit correction on the
> leftover error so the estimate is **unbiased**. No training and no data-dependent
> codebooks, and it lands within about 2.7× of the theoretical best.

## 1. Why TurboQuant exists

High-dimensional vectors eat memory in two places that matter for RAG and LLMs:

| Where | What is stored | Why it hurts |
|---|---|---|
| **Vector database** | one embedding per chunk, e.g. 1,536 × float32 = 6 KiB | RAM grows with corpus size |
| **LLM KV cache** | key/value vectors for every past token, layer and head | grows with context length; long contexts run out of GPU memory |

Classic answers each have a catch:

| Method | Catch |
|---|---|
| Scalar quantization (INT8) | only 4× compression; uniform grid is not tuned to the value distribution |
| Product quantization (PQ) | **offline**: k-means training per dataset, codebooks to store, slow indexing |
| Binary quantization (BQ) | 32× compression but large error; needs rescoring |
| Grid/lattice methods | slow and hard to vectorize on GPUs |

TurboQuant aims for all of these at once:

- **Online / data-oblivious**: no training, so you can quantize each vector the moment it arrives (needed for the KV cache).
- **Near-optimal distortion** at *every* bit-width, with proofs.
- **Accelerator-friendly**: one matrix multiply plus a per-coordinate table lookup.
- **Unbiased inner products** (the `prod` variant), which is what nearest-neighbour search and attention actually compute.

```mermaid
flowchart LR
    subgraph OFF["Offline (data-dependent), e.g. PQ"]
        direction TB
        o1["collect dataset"] --> o2["train k-means codebooks"]
        o2 --> o3["store codebooks"]
        o3 --> o4["encode vectors"]
        o5["new data drifts?"] -.-> o2
    end
    subgraph ON["Online (data-oblivious): TurboQuant"]
        direction TB
        n1["fixed random rotation +<br/>precomputed codebook"] --> n2["encode each vector<br/>immediately on arrival"]
    end
```

## 2. The big picture

TurboQuant has **two variants**:

| Variant | Optimizes | Bits per coordinate | Use when |
|---|---|---|---|
| `TurboQuant_mse` | reconstruction error ‖x − x̃‖² | b | you need the vector back (compression, decoding) |
| `TurboQuant_prod` | inner-product error, **unbiased** | (b − 1) for MSE + 1 for QJL | search, attention scores, similarity |

```mermaid
flowchart TD
    X["input vector x ∈ R^d<br/>(store ‖x‖ separately, normalize to unit length)"] --> R["Stage 0: random rotation<br/>y = Π · x"]
    R --> Q["Stage 1: per-coordinate Lloyd-Max quantizer<br/>each y_j → nearest of 2^b centroids"]
    Q --> IDX["b-bit index per coordinate"]
    IDX --> MSEOUT["TurboQuant_mse output"]
    IDX --> DQ["dequantize → x̃_mse"]
    X --> RES["residual r = x − x̃_mse"]
    DQ --> RES
    RES --> QJL["Stage 2: QJL — sign(S · r)<br/>1 bit per coordinate + ‖r‖"]
    QJL --> PRODOUT["TurboQuant_prod output<br/>(idx at b−1 bits, qjl bits, ‖r‖)"]
    style MSEOUT fill:#e2f5e9,stroke:#27ae60
    style PRODOUT fill:#e3ecfb,stroke:#2e64c4
```

## 3. Stage 0: random rotation (the key trick)

**Problem:** real embeddings are lumpy. Some coordinates are large, some near zero,
and they are correlated. One fixed codebook can't fit every coordinate.

**Trick:** multiply by a random rotation matrix Π (orthogonal, so lengths and
inner products are preserved exactly). For a unit vector, every coordinate of
y = Πx then follows the *same* distribution, whatever x was:

- exactly a (scaled) **Beta distribution** on [−1, 1],
- for large d, approximately **Gaussian N(0, 1/d)**,
- distinct coordinates become nearly **independent**, not just uncorrelated.

Near-independence is what licenses the next step: quantize each coordinate *on its
own* with a scalar quantizer and still be close to optimal for the whole vector.

```mermaid
flowchart LR
    subgraph BEFORE["Before rotation"]
        direction TB
        b1["coord 1: large, skewed"]
        b2["coord 2: ~0"]
        b3["coord 3: correlated with 1"]
        b4["→ every coordinate needs<br/>its own codebook"]
    end
    ROT["× random<br/>orthogonal Π"]
    subgraph AFTER["After rotation"]
        direction TB
        a1["every coordinate ~ N(0, 1/d)"]
        a2["nearly independent"]
        a3["→ ONE shared, precomputed<br/>codebook works for all"]
    end
    BEFORE --> ROT --> AFTER
```

> Rotation also protects against **worst-case inputs**. An adversarial vector
> with all its energy in one coordinate gets spread evenly across all coordinates.
> This is why TurboQuant's guarantees hold for *any* input vector, not only for
> "typical" data.

**How to get Π:** QR-decompose a matrix of i.i.d. Gaussians. Fast variants use
structured rotations (e.g. randomized Hadamard), which cost O(d log d) instead of O(d²).

## 4. Stage 1: Lloyd-Max scalar quantizer (optimal codebook, computed once)

Because the distribution of each coordinate is known in advance, the best
b-bit codebook can be **precomputed once** by solving a 1-D continuous k-means
problem (the Lloyd-Max algorithm) and reused forever.

```mermaid
flowchart TD
    S["start: 2^b initial centroids<br/>(e.g. quantiles of N(0, 1/d))"] --> B["boundaries = midpoints<br/>between neighbouring centroids"]
    B --> C["each centroid = mean of the density<br/>inside its interval"]
    C --> V{"centroids still moving?"}
    V -- "yes" --> B
    V -- "no" --> T["store table: 2^b centroids per b<br/>(done once, offline, data-independent)"]
```

Optimal centroids (scaled by √d) and the resulting distortion for unit vectors:

| Bits b | Centroids × √d | MSE distortion D_mse (paper) | Our NumPy check (d = 512) |
|---:|---|---:|---:|
| 1 | ±0.798 (= √(2/π)) | ≈ 0.36 | 0.363 |
| 2 | ±0.453, ±1.51 | ≈ 0.117 | 0.117 |
| 3 | 8 levels | ≈ 0.03 | 0.035 |
| 4 | 16 levels | ≈ 0.009 | 0.0095 |

Each extra bit cuts the error by about **4×**: D_mse ≤ (√3·π/2) · 4^(−b).

### `TurboQuant_mse`: encode and decode

```mermaid
flowchart LR
    subgraph ENC["Quant_mse(x)"]
        direction TB
        e1["x (unit vector)"] --> e2["y = Π · x"]
        e2 --> e3["for each j:<br/>idx_j = argmin_k |y_j − c_k|"]
        e3 --> e4["store idx: b bits × d"]
    end
    subgraph DEC["DeQuant_mse(idx)"]
        direction TB
        d1["idx"] --> d2["ỹ_j = c[idx_j]<br/>(table lookup)"]
        d2 --> d3["x̃ = Πᵀ · ỹ<br/>(rotate back)"]
    end
    ENC --> DEC
```

**Non-unit vectors:** store ‖x‖ as one float, quantize x/‖x‖, and multiply back after decoding.

## 5. The bias problem: MSE-optimal ≠ good for inner products

Search and attention need ⟨query, x⟩, not x itself. An MSE-optimal quantizer
**shrinks** inner products systematically:

- at b = 1, `TurboQuant_mse` reduces to x̃ ∝ sign(Πx), and
  E[⟨y, x̃⟩] = **(2/π)·⟨y, x⟩ ≈ 0.64·⟨y, x⟩**, a 36% underestimate;
- the bias fades as b grows (our check: slope 0.63 at b = 1, 0.97 at b = 3).

```mermaid
flowchart LR
    T["true score ⟨y, x⟩"] --> M["MSE-only estimate"]
    M --> B1["b = 1: × 0.64 (biased)"]
    M --> B3["b = 3: × 0.97 (still biased)"]
    T --> P["TurboQuant_prod estimate"]
    P --> U["any b: × 1.00 on average (unbiased)"]
    style B1 fill:#fde2e2,stroke:#c0392b
    style U fill:#e2f5e9,stroke:#27ae60
```

Why bias matters: a consistent underestimate can still rank correctly, but it
breaks anything that needs calibrated scores. Attention softmax, score
thresholds, and mixing quantized with exact scores all go wrong.

## 6. Stage 2: QJL on the residual (`TurboQuant_prod`)

**Idea:** spend b − 1 bits on the MSE quantizer, then spend the **last bit** on a
1-bit *Quantized Johnson-Lindenstrauss* (QJL) sketch of the leftover error.

```mermaid
flowchart TD
    X["x"] --> M["Quant_mse with b − 1 bits → idx"]
    M --> D["x̃_mse = DeQuant_mse(idx)"]
    X --> R["residual r = x − x̃_mse<br/>(small: its norm is what MSE minimized)"]
    D --> R
    R --> G["γ = ‖r‖ (one float)"]
    R --> S["qjl = sign(S · r)<br/>S: d×d i.i.d. N(0,1)"]
    M --> OUT["store (idx, qjl, γ)"]
    S --> OUT
    G --> OUT
    OUT --> DEQ["decode:<br/>x̃ = x̃_mse + (√(π/2) / d) · γ · Sᵀ · qjl"]
    style OUT fill:#e3ecfb,stroke:#2e64c4
```

Why it works:

1. **QJL is unbiased:** E[⟨y, Q⁻¹_qjl(Q_qjl(r))⟩] = ⟨y, r⟩, with variance ≤ (π / 2d)·‖y‖²·‖r‖².
2. ⟨y, x⟩ = ⟨y, x̃_mse⟩ + ⟨y, r⟩. The first term is exact given the code, and
   the second is estimated without bias, so the **sum is unbiased**.
3. The MSE stage made ‖r‖ small, so the QJL noise is small too.

### What gets stored per vector

| Field | Size | Purpose |
|---|---|---|
| `idx` | (b − 1) bits × d | coarse MSE reconstruction |
| `qjl` | 1 bit × d | unbiased residual correction |
| γ = ‖r‖ | 1 float | residual scale |
| ‖x‖ (optional) | 1 float | rescale non-unit vectors |
| Π, S, codebook | shared once | not per vector |

## 7. Guarantees: how close to perfect?

For any unit vector x and bit-width b:

| Quantity | TurboQuant upper bound | Lower bound (any algorithm) | Gap |
|---|---|---|---|
| MSE distortion | (√3·π/2) · 4^(−b) | 4^(−b) | ≤ **≈ 2.7×** (≈ 1.45× at b = 1) |
| Inner-product error | (√3·π²·‖y‖²/d) · 4^(−b) | (‖y‖²/d) · 4^(−b) | constant factor |
| Inner-product bias (`prod`) | **0** | — | — |

Refined inner-product distortion for small b: ≈ 1.57/d, 0.56/d, 0.18/d, 0.047/d (b = 1…4).

```mermaid
flowchart LR
    SLB["Shannon lower bound<br/>(lossy source coding)"] --> HS["uniform points on the sphere:<br/>D ≥ 2^(−2B/d)"]
    HS --> YAO["Yao's minimax principle:<br/>random inputs → worst-case lower bound"]
    YAO --> LB["no b-bit quantizer beats 4^(−b)"]
    TQ["TurboQuant achieves<br/>≤ 2.7 × 4^(−b)"] --> CMP["within a small constant<br/>of optimal at every b"]
    LB --> CMP
```

**Bonus:** codeword indices are not equally likely (the middle buckets are more
common), so entropy-coding them saves a little more space.

## 8. Reported results

### KV cache (LongBench-V1, Llama-3.1-8B-Instruct, average score)

| Method | Bits per channel | Average |
|---|---:|---:|
| Full cache | 16 | 50.06 |
| KIVI | 3 | 48.50 |
| PolarQuant | 3.9 | 49.78 |
| **TurboQuant** | **2.5** | 49.44 |
| **TurboQuant** | **3.5** | **50.06** (same as full cache) |

The paper calls this **quality neutral at 3.5 bits** and *marginal degradation at
2.5 bits*. It also reports perfect needle-in-a-haystack retrieval at over 5× KV
compression.

### Nearest-neighbour search: indexing time (4-bit)

| Approach | d = 200 | d = 1536 | d = 3072 |
|---|---:|---:|---:|
| Product Quantization | 37.04 s | 239.75 s | 494.42 s |
| RaBitQ | 597.25 s | 2267.59 s | 3957.19 s |
| **TurboQuant** | **0.0007 s** | **0.0013 s** | **0.0021 s** |

On DBpedia (OpenAI embeddings, 1536-d and 3072-d) and GloVe, the paper reports
**higher recall than PQ** at matched bit budgets, with "virtually zero" indexing time.

## 9. Where it sits in a RAG system

```mermaid
flowchart TB
    subgraph INGEST["Ingestion"]
        direction LR
        DOC["chunk"] --> EMB["embed → x (1536-d float32)"]
        EMB --> NORM["store ‖x‖"]
        EMB --> TQ["TurboQuant encode<br/>(no training step)"]
        TQ --> IDX[("compressed index<br/>~b bits per dim")]
    end
    subgraph QUERY["Query"]
        direction LR
        Q["query → q (full precision)"] --> SCORE["estimate ⟨q, x⟩ from codes<br/>(unbiased with prod variant)"]
        IDX --> SCORE
        SCORE --> TOPK["top-k candidates"]
        TOPK --> RESC["optional: rescore with full vectors"]
        RESC --> LLM["LLM answer"]
    end
    subgraph SERVE["LLM serving"]
        direction LR
        TOK["new token K/V"] --> TQK["TurboQuant encode online"]
        TQK --> KV[("KV cache at 2.5–3.5 bits")]
        KV --> ATT["attention scores ⟨q, k⟩"]
    end
```

## 10. Comparing with methods from notebook 01

| | Scalar (INT8) | Product (PQ) | Binary (BQ) | **TurboQuant** |
|---|---|---|---|---|
| Training | min/max calibration | k-means per dataset | none | **none** |
| Online-friendly | yes | no | yes | **yes** |
| Typical bits/dim | 8 | ~0.5–2 | 1 | **1–4** |
| Rotation | no | optional (OPQ) | no | **yes, random** |
| Codebook | uniform grid | learned, stored | sign | **precomputed Lloyd-Max** |
| Inner products | slightly biased | biased | biased (2/π-type) | **unbiased (`prod`)** |
| Guarantee | none for worst case | none | none | **within ≈ 2.7× of optimal** |

```mermaid
flowchart TD
    START["need to compress vectors"] --> ONL{"data arrives continuously /<br/>no time to train?"}
    ONL -- "no, static corpus" --> PQ["PQ / OPQ still fine<br/>(compare recall)"]
    ONL -- "yes (KV cache, streaming)" --> BITS{"bit budget?"}
    BITS -- "8 bits, simplicity first" --> SQ["scalar INT8"]
    BITS -- "1–4 bits" --> NEED{"need calibrated<br/>inner products?"}
    NEED -- "yes" --> TQP["TurboQuant_prod"]
    NEED -- "no, need reconstruction" --> TQM["TurboQuant_mse"]
    BITS -- "1 bit + rescoring OK" --> BQ["binary quantization"]
```

## 11. Reference implementation (NumPy, verified)

A short sketch of both algorithms. Running it reproduces the paper's MSE values
and the 2/π bias (outputs shown below).

```python
import numpy as np
rng = np.random.default_rng(0)
d = 512
Pi, _ = np.linalg.qr(rng.standard_normal((d, d)))        # random rotation

def lloyd_max(bits, n=200_000, iters=100):              # codebook for N(0, 1/d), once
    s = rng.standard_normal(n) / np.sqrt(d)
    c = np.quantile(s, (np.arange(2**bits) + 0.5) / 2**bits)
    for _ in range(iters):
        idx = np.abs(s[:, None] - c[None, :]).argmin(1)
        c = np.array([s[idx == k].mean() for k in range(2**bits)])
    return np.sort(c)

def quant_mse(x, c):   return np.abs((x @ Pi.T)[..., None] - c).argmin(-1)
def dequant_mse(i, c): return c[i] @ Pi

S = rng.standard_normal((d, d))                          # QJL projection
def quant_prod(x, c_small):                              # c_small = (b-1)-bit codebook
    idx = quant_mse(x, c_small)
    r = x - dequant_mse(idx, c_small)
    return idx, np.sign(r @ S.T), np.linalg.norm(r, axis=-1)

def dequant_prod(idx, qjl, gamma, c_small):
    return dequant_mse(idx, c_small) + (np.sqrt(np.pi/2) / d) * gamma[..., None] * (qjl @ S)
```

Output on 2,000 random unit vectors, d = 512:

```text
b=1  MSE=0.3628        b=2  MSE=0.1171        b=3  MSE=0.0345        b=4  MSE=0.0095
b=1 centroids*sqrt(d): [-0.798  0.796]   b=2: [-1.505 -0.45  0.457  1.517]
b=3 slope MSE-only=0.971  prod=1.019     (1.0 = unbiased)
b=1 MSE-only slope=0.630                 (theory 2/pi = 0.637)
```

> A dense d×d rotation and projection cost O(d²) per vector. Production code uses
> structured (Hadamard-style) transforms and packs the bits.

## 12. Debate and follow-up work

TurboQuant is influential, and other researchers have responded to it. Read these too:

- **"A Note on TurboQuant and the Earlier DRIVE/EDEN Line of Work"** (Ben-Basat et al., arXiv 2604.18555):
  argues that `TurboQuant_mse` is a special case of the earlier DRIVE (NeurIPS 2021) and
  EDEN (ICML 2022) rotate-then-quantize schemes.
- **"Revisiting RaBitQ and TurboQuant: A Symmetric Comparison"** (Gao et al., arXiv 2604.19528):
  re-runs both methods under one reproducible setup and compares theory and experiments.
- **"Fast-TurboQuant: A Multiplier-Free Online Vector Quantization Approach"** (Pereira et al., arXiv 2606.21448):
  replaces the dense random rotation with a cheaper, multiplier-free transform.

**Takeaway:** "random rotation + scalar quantization" is an established family
(DRIVE/EDEN, RaBitQ, TurboQuant). TurboQuant's distinct contributions are the
Lloyd-Max codebook for the rotated distribution, the residual QJL stage for
unbiased inner products, the matching lower bounds, and the KV-cache and ANN results.

## 13. Common pitfalls

1. **Forgetting the norm.** The guarantees assume unit vectors, so store ‖x‖ in float.
2. **Using `mse` for search at low bits.** Scores shrink by up to 2/π. Use `prod` when scores must be calibrated.
3. **Comparing bits unfairly.** `prod` at b bits spends b − 1 on MSE plus 1 on QJL. Compare equal total budgets.
4. **Dense rotation in production.** O(d²) is slow for big d. Use structured rotations.
5. **Same seed everywhere?** Π and S must be identical at encode and decode time (and for queries). Store the seed.
6. **Reading "near-optimal" as "lossless".** At 2 bits the MSE is still about 0.12 of the vector's energy.

## 14. Self-check questions

1. What does "online / data-oblivious" mean, and why does the KV cache need it?
2. Why does a random rotation let us use one shared scalar codebook for every coordinate?
3. What distribution does each rotated coordinate follow, approximately, for large d?
4. How is the Lloyd-Max codebook computed, and why only once?
5. By roughly what factor does each extra bit reduce MSE?
6. Why is an MSE-optimal quantizer biased for inner products? What is the bias at b = 1?
7. Describe the two stages of `TurboQuant_prod`. Why is the result unbiased?
8. How far is TurboQuant from the information-theoretic lower bound?
9. Why is TurboQuant's indexing time orders of magnitude lower than PQ's?
10. Name one earlier line of work that is closely related to TurboQuant.

<details>
<summary>Answers</summary>

1. It needs no training or calibration on the data, so each vector is quantized the
   moment it arrives. KV vectors are produced token by token during generation.
2. After rotation every coordinate has the same known distribution, and the
   coordinates are nearly independent, so per-coordinate quantization is near-optimal.
3. N(0, 1/d) (exactly a scaled Beta distribution).
4. 1-D continuous k-means (Lloyd-Max) on the known coordinate distribution. The
   distribution doesn't depend on the data, so the table is reusable.
5. About 4× (D_mse ∝ 4^(−b)).
6. Rounding pulls values toward centroids, which shrinks projections on average.
   At b = 1 the expected score is (2/π) ≈ 0.64 times the true score.
7. (b − 1)-bit MSE quantization, then 1-bit QJL (sign of a Gaussian projection) on the
   residual plus its norm. The MSE part is known exactly and QJL estimates the
   residual's contribution without bias, so the sum is unbiased.
8. Within a factor of about 2.7 for MSE (about 1.45 at b = 1).
9. Nothing to train. Encoding is one rotation plus table lookups, with no k-means.
10. DRIVE / EDEN (also RaBitQ, which uses random rotation as well).

</details>

## 15. Further reading

- Zandieh et al., *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*, arXiv 2504.19874 (2025)
- Zandieh et al., *QJL: 1-Bit Quantized JL Transform for KV Cache Quantization* (the residual stage)
- Gao & Long, *RaBitQ* (rotation + binary codes with error bounds)
- Vargaftik et al., *DRIVE* (NeurIPS 2021) and *EDEN* (ICML 2022)
- In this repo: `vector-quantization-guide.md`, `01_vector_quantization_beginner.ipynb`
