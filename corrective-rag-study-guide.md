# Corrective RAG (CRAG): Evaluating Retrieved Documents Before You Trust Them

Companion study notes for `04_corrective_rag_beginner.ipynb`, based on the paper
*Corrective Retrieval Augmented Generation* (Yan et al., 2024, arXiv:2401.15884v3,
saved as `docs/corrective_rag.pdf`).

## 1. Summary

Vector search always returns *something*. The closest documents may still be
irrelevant, and plain RAG passes them to the LLM anyway.

**CRAG adds an evaluation step between retrieval and generation.** A small model
scores each retrieved document against the question, and the scores trigger one of
three actions:

| Action | When | What the generator receives |
|---|---|---|
| **Correct** | At least one document scores above the upper threshold | Refined internal knowledge, `k_in` |
| **Incorrect** | Every document scores below the lower threshold | Web knowledge, `k_ex` (retrieved documents are discarded) |
| **Ambiguous** | Anything else | Both, `k_in + k_ex` |

The generator needs no retraining, so CRAG can be added to an existing RAG pipeline.

**The paper's example.** For "Who was the screenwriter for *Death of a Batman*?", the
retriever returns a passage about the 1989 film *Batman*, which mentions a writer
named Hamm. Plain RAG answers "Hamm": wrong, but plausible, because the passage
shares words with the question.

## 2. The full flow

```mermaid
flowchart TD
    X["Question x"] --> R["Retriever"]
    R --> D["Retrieved documents d1 ... dk"]
    D --> E["Retrieval evaluator<br/>scores each document"]
    E --> T{"Retrieval<br/>confidence?"}

    T -- "Correct" --> KR["Knowledge refinement"]

    T -- "Incorrect" --> DIS["Discard retrieved knowledge"]
    DIS --> QR["Query rewriting"]
    QR --> WS["Web search"]
    WS --> ER["External knowledge refinement"]

    T -- "Ambiguous" --> BOTH["Use both knowledge sources"]
    BOTH --> IR["Internal knowledge refinement"]
    BOTH --> QW["Query rewriting + web search"]
    QW --> ER2["External knowledge refinement"]
    IR --> CK["Combine knowledge"]
    ER2 --> CK

    KR -- "x + k_in" --> GEN["Generator"]
    ER -- "x + k_ex" --> GEN
    CK -- "x + k_in + k_ex" --> GEN
    GEN --> Y["Answer y"]

    style T fill:#fff2cc,stroke:#d68910,color:#000
    style KR fill:#e2f5e9,stroke:#27ae60,color:#000
    style DIS fill:#fde2e2,stroke:#c0392b,color:#000
    style BOTH fill:#fff2cc,stroke:#d68910,color:#000
    style CK fill:#efe6fd,stroke:#7d3cde,color:#000
```

| Symbol | Meaning |
|---|---|
| `x` | The user's question |
| `d1 ... dk` | Retrieved documents |
| `k_in` | Internal knowledge: the useful parts of the retrieved documents |
| `k_ex` | External knowledge: the useful parts of web pages |

## 3. Evaluating the retrieved documents

This is the core of CRAG: every later step depends on this judgment.

### 3.1 The evaluator model

| Property | Paper's choice |
|---|---|
| Model | T5-large (0.77B parameters), fine-tuned |
| Input | The question joined with **one** document at a time |
| Output | A relevance score from -1 to 1 |
| Documents per question | Generally 10 |
| Positive examples (label 1) | Passages from the known correct Wikipedia page for a PopQA question |
| Negative examples (label -1) | Passages sampled from the retrieval results that look similar but are not relevant |

The negatives matter. They teach the model to separate *similar to the question* from
*relevant to the question*, which is where vector search fails.

### 3.2 From scores to one action

Documents are scored individually, but the action is chosen **once for the whole set**.

```mermaid
flowchart TD
    S["Scores s1 ... sk"] --> Q1{"Is the highest score<br/>above the upper threshold?"}
    Q1 -- "yes" --> C["CORRECT<br/>at least one good document"]
    Q1 -- "no" --> Q2{"Is the highest score<br/>below the lower threshold?"}
    Q2 -- "yes" --> I["INCORRECT<br/>every document is bad"]
    Q2 -- "no" --> A["AMBIGUOUS<br/>evaluator is not sure"]

    style C fill:#e2f0d9,stroke:#27ae60,color:#000
    style A fill:#fff2cc,stroke:#b7950b,color:#000
    style I fill:#f8cecc,stroke:#c0392b,color:#000
```

Only the **highest** score matters: if the best document is below the lower
threshold, so are all the others.

```python
def choose_action(scores, upper, lower):
    if not scores:
        return "incorrect"      # our addition: nothing retrieved, so search the web
    best = max(scores)
    if best > upper:
        return "correct"
    if best < lower:
        return "incorrect"
    return "ambiguous"
```

### 3.3 The thresholds

The authors set these empirically for each dataset:

| Dataset | Upper | Lower |
|---|---|---|
| PopQA | 0.59 | -0.99 |
| PubHealth, Arc-Challenge | 0.5 | -0.91 |
| Biography | 0.95 | -0.91 |

The lower thresholds sit close to -1, so CRAG throws documents away only when the
evaluator is almost certain. Doubtful cases go to Ambiguous.

### 3.4 Worked examples

The scores below are made up for illustration.

| Scores | Thresholds | Action | Why |
|---|---|---|---|
| 0.72, -0.40, -0.995 | PopQA | Correct | 0.72 is above 0.59; one good document is enough |
| 0.30, -0.80, -0.995 | PopQA | Ambiguous | 0.30 falls between the thresholds |
| -0.992, -0.995, -1.0 | PopQA | Incorrect | Even the best score is below -0.99 |
| -0.95, -0.97, -0.98 | PopQA | Ambiguous | -0.95 is still above -0.99 |
| -0.95, -0.97, -0.98 | PubHealth | Incorrect | The same scores, but -0.95 is below -0.91 |

The last two rows show that thresholds belong to a particular evaluator and dataset.
Do not copy the paper's numbers into a system that uses a different scorer.

### 3.5 Why have an Ambiguous action?

With only Correct and Incorrect, each evaluator mistake sends the question fully down
the wrong path. The authors saw this in early experiments. Ambiguous keeps both
sources when the evaluator is unsure, so a single misjudgment costs less.

### 3.6 How accurate is the evaluator?

Accuracy at judging retrieval results on PopQA (paper, Table 4):

| Evaluator | Accuracy (%) |
|---|---|
| **Fine-tuned T5-large** | **84.3** |
| ChatGPT, few-shot | 64.7 |
| ChatGPT, chain of thought | 62.4 |
| ChatGPT, direct prompt | 58.0 |

A small fine-tuned model beat a much larger prompted one here. The comparison used
GPT-3.5 Turbo and the dataset T5 was fine-tuned on (with separate test questions), so
it does not show that current LLMs make poor graders. Measure yours on your own data.

## 4. What happens after the evaluation

### 4.1 Knowledge refinement (Correct and Ambiguous)

Even a relevant document contains sentences that do not help. Refinement keeps only
the useful pieces:

```mermaid
flowchart LR
    D["Documents"] --> DE["Decompose<br/>split into strips of<br/>a few sentences"]
    DE --> F["Filter<br/>score each strip with<br/>the same evaluator"]
    F -- "low score" --> X["Drop"]
    F -- "high score" --> RE["Recompose<br/>join strips in<br/>original order"]
    RE --> K["k_in"]
```

- A document of one or two sentences is kept as a single strip.
- The paper keeps at most 5 strips and uses a filter threshold of -0.5.

So the evaluator works at two levels: whole documents to **choose the action**, then
strips to **choose the content**.

### 4.2 Knowledge searching (Incorrect and Ambiguous)

1. **Rewrite** the question as at most three search keywords, using ChatGPT.
   For example: "What is Henry Feilden's occupation?" becomes `Henry Feilden, occupation`.
2. **Search** the web (Google Search API, top 5), preferring Wikipedia pages.
3. **Select** relevant paragraphs with the same evaluator. The result is `k_ex`.

Step 3 matters because web results can be irrelevant too.

### 4.3 Citing and grounding the answer (our addition)

The paper stops once the answer is generated. Our notebook adds a check, because web
pages are less trustworthy than your own documents:

```mermaid
flowchart LR
    K["Refined knowledge<br/>each sentence has a source ID"] --> G["Generate<br/>claims with source IDs"]
    G --> Q1{"Does the cited<br/>source exist?"}
    Q1 -- "no" --> X["Drop claim"]
    Q1 -- "yes" --> Q2{"Does its text<br/>support the claim?"}
    Q2 -- "no" --> X
    Q2 -- "yes" --> A["Answer with [IDs],<br/>titles and links"]
```

The first check is plain Python. The second is a zero-shot prompt that sees only the
claim and the text it cites. The finished answer has this form:

```text
<claim> [L02] <claim> [WEB1]
Sources:
  [L02] mission notes
  [WEB1] <page title> - <page link>
```

Grounded means "supported by the cited source", not "true". A wrong web page still
gives a wrong answer, but the link lets the reader check it.

## 5. Does it work?

### 5.1 Main results

Paper, Table 1. Biography uses FactScore; the others use accuracy (%).

| Generator | Method | PopQA | Biography | PubHealth | Arc-Challenge |
|---|---|---|---|---|---|
| LLaMA2-hf-7b | RAG | 50.5 | 44.9 | 48.9 | 43.4 |
| LLaMA2-hf-7b | **CRAG** | **54.9** | **47.7** | **59.5** | **53.7** |
| SelfRAG-LLaMA2-7b | RAG | 52.8 | 59.2 | 39.0 | 53.2 |
| SelfRAG-LLaMA2-7b | **CRAG** | **59.8** | **74.1** | **75.6** | **68.6** |

CRAG beats plain RAG in all eight comparisons. **Self-CRAG**, which adds CRAG to
Self-RAG, beats Self-RAG in six of eight; the two exceptions are 0.1-point drops.

### 5.2 Is the gain just from web search?

Mostly not. The authors gave plain RAG the same web access (PopQA accuracy, Table 5):

| Method | LLaMA2-hf-7b | SelfRAG-LLaMA2-7b |
|---|---|---|
| RAG | 50.5 | 52.8 |
| RAG + web for every question | 52.2 | 53.8 |
| **CRAG** | **54.9** | **59.8** |

Adding web results helps a little. Evaluating and filtering them helps more.

### 5.3 Which parts matter?

PopQA accuracy with one part removed (SelfRAG-LLaMA2-7b, Tables 2 and 3):

| Version | Accuracy (%) | Change |
|---|---|---|
| Full CRAG | 59.8 | |
| Without refinement | 54.2 | -5.6 |
| Without query rewriting | 56.2 | -3.6 |
| Without the Correct action | 58.3 | -1.5 |
| Without web knowledge selection | 58.6 | -1.2 |
| Without the Ambiguous action | 59.0 | -0.8 |
| Without the Incorrect action | 59.5 | -0.3 |

Refinement contributes the most, and it is the step beginner versions usually skip.
Removing Correct or Incorrect merges those cases into Ambiguous, which partly explains
the small drops.

### 5.4 Cost

Average time per PopQA question rose from 0.363 s (RAG) to 0.512 s (CRAG), about 41%
more (Table 6). These are rough estimates that **exclude retrieval and data
processing**, so expect web search to add further delay.

## 6. The paper vs our notebook

The notebook builds CRAG twice: a **simple** version (sections 3 and 4) and a **full**
version with all three routes and cited answers (section 5). Both are **zero-shot**: they use
plain prompts, with no fine-tuning and no worked examples. The simple one looks like this:

```mermaid
flowchart LR
    S((START)) --> R["retrieve<br/>2 notes"]
    R --> G{"grade<br/>LLM, one word"}
    G -- "relevant" --> GEN["generate"]
    G -- "irrelevant" --> W["web_search<br/>Tavily"]
    W --> GEN
    GEN --> E((END))
```

The full version follows the flowchart in section 2 of this guide, then adds the
grounding step from section 4.3.

| Part | Paper | Notebook: simple | Notebook: full |
|---|---|---|---|
| Evaluator | Fine-tuned T5-large | `gpt-4o-mini` with a prompt | `gpt-4o-mini` with a prompt |
| What is graded | Each document separately | Both notes in one call | Each note separately |
| Output | Score from -1 to 1 | `relevant` or `irrelevant` | Score from 0 to 1 |
| Thresholds | Set for each dataset | None | 0.7 and 0.3, not tuned |
| Actions | Correct, Ambiguous, Incorrect | Generate or search the web | Correct, Ambiguous, Incorrect |
| Refinement | Strips of a few sentences | None | Single sentences |
| Query rewriting | Yes | None | Yes |
| Web result filtering | Yes | None | Yes, with the same grader |
| Citations | None | None | Source ID for every claim, plus links for web pages |
| Answer check | None | None | Unsupported claims are dropped |

**Watch the plain RAG demo closely.** The notebook asks when the Huygens probe landed
on Titan. Neither retrieved note mentions it, yet plain RAG answers "January 14, 2005",
which is right. The model used its training knowledge, not the documents. A correct
answer therefore does not prove that retrieval worked, which is a good reason to
evaluate the two separately.

### Next steps

1. **Tune the thresholds** on questions you have labeled (section 7).
2. **Prefer trusted websites** in the web search, as the paper does with Wikipedia.
3. **Cut the number of LLM calls.** The full version grades every sentence in its own
   call and then checks every claim, so a small local grading model would be cheaper.

## 7. Testing your own evaluator

Label a set of question and document pairs by hand, run the evaluator, and compare.
The two kinds of mistake have different costs:

| Mistake | What happens | How to reduce it |
|---|---|---|
| Bad document judged relevant | The LLM may answer from wrong material | Raise the upper threshold |
| Good document judged irrelevant | A good source is discarded; the web search adds time and cost | Lower the lower threshold |

Both changes send more questions to Ambiguous, which means more web searches. Track:

- **Precision:** of the documents judged relevant, how many really are?
- **Recall:** of the truly relevant documents, how many did the evaluator find?
- **Action mix:** what share of questions goes to each action? A sudden rise in
  Incorrect can mean that your document collection is out of date.

### Could you train your own evaluator?

Yes. The paper fine-tunes T5-Large, and our notebook uses an LLM prompt instead. There are
two other options, both described for routers in `adaptive-rag-study-guide.md`:

| Option | What you need | Difference from a router |
|---|---|---|
| A small trained classifier (section 8.3 there) | Labeled pairs, marked relevant or not | The input is the question **and** the document, not the question alone |
| Jev, a hosted decision model (section 8.5 there) | An API key and a clear instruction | Ask "Does this document help answer the question?" and read the probability |

Jev returns a probability from 0 to 1, while the paper's evaluator scores from -1 to 1. The
paper's thresholds therefore do not carry over. Choose new ones using your labeled pairs.
TypeSafe has a worked example of
[scoring retrieved passages](https://docs.typesafe.ai/cookbooks/classifying_rag_passages).

A router and an evaluator can work together: the router decides *whether* to search, and
the evaluator decides whether to *trust* what came back.

## 8. Limitations

- **The evaluator can be wrong.** At 84.3% accuracy, roughly one judgment in six fails.
- **It needs training data.** The authors list the separate fine-tuned evaluator as a
  limitation. A prompted LLM avoids training but costs more per call.
- **Thresholds need tuning** for each dataset and evaluator.
- **The web can be unreliable**, and searching sends queries to an outside service. For
  private data, use a second internal source or decline to answer.
- **The paper does not check the final answer.** CRAG evaluates the input to the
  generator, not its output. Self-RAG's reflection covers that gap, and so does the
  grounding step in our notebook. That step relies on an LLM, so it can also be wrong.

| | CRAG | Self-RAG |
|---|---|---|
| Main question | Are the retrieved documents good enough? | Should I retrieve, and is my answer supported? |
| Checks happen | Before generation | Before, during and after generation |
| If retrieval is bad | Searches the web | Avoids the poor passages, with no new source |
| Generator training | Not needed | Needed in the paper |

## 9. Quick self-check

<details>
<summary>1. Ten documents are retrieved, and one scores above the upper threshold. Which action fires?</summary>

Correct. One good document is enough, and refinement removes the noise.
</details>

<details>
<summary>2. Why does CRAG not simply search the web for every question?</summary>

It adds time and cost, and it helps less: 53.8% against CRAG's 59.8% on PopQA with
SelfRAG-LLaMA2-7b.
</details>

<details>
<summary>3. Where is the evaluator used, apart from choosing the action?</summary>

In filtering: it scores document strips during refinement and paragraphs from web pages.
</details>

<details>
<summary>4. A RAG system gives the right answer. Does that prove retrieval worked?</summary>

No. The model may have answered from training knowledge, as in the Huygens example.
</details>
