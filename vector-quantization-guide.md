# Vector Quantization (VQ): Concepts, Math, Compression, and Types

## 1. The basic idea

A vector is a list of numbers, such as an embedding \(x \in \mathbb{R}^d\). Vector quantization (VQ) replaces that vector with a compact code that points to one or more representative vectors called **codewords**. The set of codewords is the **codebook**.

Instead of storing every coordinate, store an index (or several indices). At retrieval or decode time, look up the codeword to obtain an approximation \(\hat{x}\). Quantization is usually lossy: \(\hat{x}\) is not exactly \(x\).

### Scalar quantization vs vector quantization

| Method | What gets quantized together? | Example |
|---|---|---|
| Scalar quantization | Each coordinate independently | Round each value to FP16, INT8, or a scalar level |
| Vector quantization | A group of coordinates as one vector | Map a 8D subvector to its nearest codeword |
| Product quantization (PQ) | Several subvectors, each with its own codebook | Split a 1536D vector into 128 groups of 12 dimensions |
| Binary quantization | Each coordinate's sign becomes one bit | Positive → 1, negative → 0 (define zero handling) |

Scalar and vector quantization are not mutually exclusive product labels: PQ is a form of VQ, and scalar quantization can be applied to the values in a codebook.

## 2. Standard VQ workflow

```mermaid
flowchart TD
    A[Training or representative vectors] --> B[Learn codebook]
    C[Input vector x] --> D[Split into subvectors if using PQ]
    B --> E[Compare with candidate codewords]
    D --> E
    E --> F[Choose nearest codeword per group]
    F --> G[Store compact codeword index or indices]
    G --> H[Optional entropy coding]
    H --> I[Compressed representation]
    I --> J[Decode indices using codebook]
    J --> K[Reconstructed approximation x-hat]
```

The codebook can be learned using K-means or another training method. Encoding chooses codeword IDs; decoding looks those IDs up. With squared Euclidean distance, a common objective is:

\[
Q(x)=c_{i^*},\qquad i^*=\arg\min_i \|x-c_i\|_2^2
\]

For a dataset \(x_1,\dots,x_N\), average squared distortion is:

\[
D=\frac{1}{N}\sum_{n=1}^{N}\|x_n-\hat{x}_n\|_2^2
\]

Lower distortion means closer numeric reconstruction under this metric. It does not automatically mean better search results or downstream model quality; measure the metric that matters for the application.

## 3. Float formats and quantization

| Representation | Bits/value | Bytes/value | 1,536-value vector (payload only) | Notes |
|---|---:|---:|---:|---|
| FP32 | 32 | 4 | 6,144 B = 6 KiB | High precision, common baseline |
| FP16 | 16 | 2 | 3,072 B = 3 KiB | Half the FP32 storage; narrower range and precision |
| BF16 | 16 | 2 | 3,072 B = 3 KiB | FP32-like exponent range, fewer fraction bits than FP16 |
| INT16 | 16 | 2 | 3,072 B = 3 KiB | Needs scale/zero-point or another mapping to represent floats |
| INT8 | 8 | 1 | 1,536 B = 1.5 KiB | 4× smaller than FP32 before metadata; calibration affects error |
| 1-bit binary | 1 | 1/8 | 192 B = 0.1875 KiB | 32× smaller than FP32 when bits are packed; metadata may be needed |

These are raw vector payload sizes using decimal bytes and binary KiB (1 KiB = 1,024 bytes). Actual index storage also includes IDs, codebooks, scales, alignment, graph/index structures, and database overhead. FP16/BF16 are reduced-precision floating-point formats; INT8 and INT16 are integer quantization formats and normally require a mapping from real values to integer levels.

### Binary rule and zero

A common sign rule is:

\[
b_j=\begin{cases}1 & x_j\ge 0\\0 & x_j<0\end{cases}
\]

Some systems choose the opposite bit convention. The value at exactly zero must be specified; it is not both greater than and less than zero. A bit is 1/8 of a byte, so 1,536 one-bit coordinates occupy 1,536 bits = 192 bytes when packed. Storing each 0/1 in a full byte would use 1,536 bytes and lose the expected storage benefit.

## 4. Product Quantization (PQ)

PQ divides a vector into \(m\) subvectors. Each subvector is quantized using its own codebook. With \(k\) entries per codebook, each subvector index needs \(\lceil\log_2 k\rceil\) bits, so the code per vector takes approximately \(m\lceil\log_2 k\rceil\) bits, plus shared codebook storage and metadata.

For example, split a 1,536D vector into \(m=128\) subvectors of 12 dimensions, and use \(k=256\) codewords per subvector. Each index is 8 bits, so the vector code is 128 bytes. This is a 48× reduction against the 6,144-byte FP32 payload, before shared codebook and index overhead. It is not the same as retaining all 1,536 coordinates at INT8 (1,536 bytes).

```mermaid
flowchart LR
    X[1536D vector] --> S[Split into 128 subvectors of 12D]
    S --> C1[Codebook 1: nearest of 256]
    S --> C2[Codebook 2: nearest of 256]
    S --> CN[... codebook 128]
    C1 --> I[128 indices × 8 bits = 128 bytes]
    C2 --> I
    CN --> I
    I --> R[Look up codewords to reconstruct approximate vector]
```

For approximate nearest-neighbor search, PQ can compare a query against compressed database vectors using precomputed distances, avoiding full reconstruction for every candidate. It trades exactness for lower memory and often faster search. Search speed depends on the index, hardware, candidate count, and implementation; compression alone does not guarantee lower end-to-end latency.

## 5. Other VQ families

| Type | Main idea | Typical benefit | Main tradeoff |
|---|---|---|---|
| Full-search VQ | Compare with every codeword | Exact nearest codeword for the chosen metric | Search cost grows with codebook size and dimension |
| Tree-structured VQ | Search hierarchically through codebook partitions | Fewer comparisons | May not reach the globally nearest codeword |
| Product VQ (PQ) | Quantize subvectors independently | Compact codes and efficient ANN search | Subvector independence can lose cross-dimension relationships |
| Residual VQ (RVQ) | Quantize the remaining error in successive stages | More code bits can refine reconstruction progressively | More stages increase compute and code length |
| Learned VQ / VQ-VAE | Encoder maps inputs to learned discrete codebook entries; decoder reconstructs | Learns useful discrete latent representations | Training complexity and reconstruction/task tradeoffs |

“Product quantization” in your notes is the standard term (not “production quantization”). In PQ, the subvector is represented by its centroid/codeword **index**; the full centroid values are shared in the codebook rather than repeated in every stored vector.

A simple VQ-VAE view:

```mermaid
flowchart LR
    X[Input x] --> E[Encoder]
    E --> Z[Continuous latent z-e]
    Z --> Q[Nearest codebook entry]
    Q --> ZQ[Quantized latent z-q]
    ZQ --> D[Decoder]
    D --> XHAT[Reconstruction x-hat]
```

## 6. Information loss, accuracy, compression, speed, and cost

| Term | Meaning in this context | How to assess it |
|---|---|---|
| Information loss | Difference between original vector and its quantized representation; some distinctions collapse to the same code | Reconstruction error, cosine similarity, or task-specific evaluation |
| Accuracy | Quality of the result after compression; for search this can mean recall@k or ranking agreement | Compare against an uncompressed baseline on representative data |
| Compression | Original payload bytes divided by compressed payload bytes | Include codebook, scale, ID, and index overhead for real systems |
| Latency | Time to encode, search, or decode | Benchmark the complete workload on target hardware |
| Cadence | How often vectors are generated, quantized, or refreshed | At fixed bytes/vector, storage bandwidth is bytes/vector × vectors/second; more frequent updates raise compute and write traffic |
| Cost | Storage and compute resources used | Measure total index size, throughput, hardware, and rebuild/update cost |

Quantization can reduce memory traffic, which may improve latency and lower storage cost, especially when a workload is memory-bound. It can also add encoding work or increase candidate checks. There is no universal accuracy, speed, or cost number for a quantizer: results depend on data, dimension, codebook training, search settings, hardware, and task. Treat numbers such as “0.95 accuracy” or “35× faster” as benchmark-specific, not guaranteed properties.

## 7. Choosing a method

| Need | Starting point |
|---|---|
| Keep values close with a simple representation | FP16/BF16 or calibrated INT8 scalar quantization |
| Compress a large embedding collection for approximate search | PQ or a hybrid ANN index with PQ-compressed vectors |
| Very small codes and hardware that supports efficient bit operations | Binary quantization, validated with recall tests |
| Progressively improve a compact reconstruction | Residual VQ |
| Learn discrete latent codes for a generative model | VQ-VAE or another learned VQ method |

For embeddings such as `text-embedding-3-small`, verify the dimension returned by the API and the configured `dimensions` setting instead of assuming every vector has the same length. The storage arithmetic above uses 1,536 dimensions as an example. Whatever method you choose, evaluate recall/quality and latency on your actual workload before adopting it.
