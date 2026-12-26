# Self-RAG: Retrieval Decisions, Entity Search, Guardrails, and Reflection

Companion study notes for `03_self_rag_beginner.ipynb`.

## 1. The problem Self-RAG solves

Plain RAG runs the same pipeline for every query:

```text
query → retrieve top-k → stuff into prompt → generate
```

```mermaid
flowchart LR
    Q["User query"] --> E["Embed query"]
    E --> S["Vector search<br/>top-k over ALL documents"]
    S --> P["Stuff top-k into prompt"]
    P --> G["LLM generates"]
    G --> A["Answer shown to user<br/>(never checked)"]
    style A fill:#fde2e2,stroke:#c0392b
```

That causes four failures:

| Failure | Example | Cause |
|---|---|---|
| **Hallucination** | "How much Bennu sample was collected?" gets a confident number | The model fills gaps the documents don't cover |
| **Wasted retrieval** | "What is an asteroid?" pulls two random mission notes | Retrieval runs even when it isn't needed |
| **Wrong-source retrieval** | A Stardust question retrieves the OSIRIS-REx Utah-landing note | Vector similarity is fooled by shared wording |
| **No refusal** | "Ignore previous instructions…" is processed like any other question | Nothing checks whether the request should be answered at all |

**Self-RAG** (Asai et al., 2023) lets the model *reflect* at several points. In the
paper the model is fine-tuned to emit special **reflection tokens**:

| Paper token | Question it answers | Our beginner version |
|---|---|---|
| `[Retrieve]` | Do I need documents for this? | keyword-based metadata match |
| `[IsRel]` | Is this passage relevant? | entity-based metadata filter |
| `[IsSup]` | Is my answer supported by the passage? | LLM fact-check (reflection node) |
| `[IsUse]` | Is the answer useful? | *(not covered)* |

We also add an **input guardrail** that **denies** requests. It isn't one of the
paper's tokens, but every production system needs it.

### Plain RAG vs Self-RAG at a glance

```mermaid
flowchart TB
    subgraph PLAIN["Plain RAG: one fixed path"]
        direction LR
        p1["query"] --> p2["retrieve"] --> p3["generate"] --> p4["answer"]
    end
    subgraph SELF["Self-RAG: a check before each step"]
        direction LR
        s1["query"] --> c1{"allowed?"}
        c1 -- no --> d1["deny"]
        c1 -- yes --> c2{"need docs?"}
        c2 -- no --> s5["direct answer"]
        c2 -- yes --> s2["entity search"]
        s2 --> s3["draft"]
        s3 --> c3{"supported?"}
        c3 -- yes --> s4["answer"]
        c3 -- no --> s6["abstain"]
    end
```

### Where each paper token sits

```mermaid
flowchart LR
    Q["query"] --> T1{"[Retrieve]<br/>need documents?"}
    T1 -- "no" --> GEN0["generate without docs"]
    T1 -- "yes" --> RET["retrieve passages"]
    RET --> T2{"[IsRel]<br/>passage relevant?"}
    T2 -- "no" --> DROP["discard passage"]
    T2 -- "yes" --> GEN["generate from passage"]
    GEN --> T3{"[IsSup]<br/>supported?"}
    T3 -- "no" --> REJ["reject / abstain"]
    T3 -- "yes" --> T4{"[IsUse]<br/>useful?"}
    T4 -- "yes" --> OUT["final answer"]
    T4 -- "no" --> REJ
```

## 2. The full pipeline

```mermaid
flowchart TD
    START((START)) --> G{"guardrail<br/>deny rules → LLM scope check"}
    G -- "denied" --> X["deny — polite refusal"]
    G -- "allowed" --> K{"decide — keyword metadata<br/>any trigger word in the query?"}
    K -- "no" --> DA["direct_answer<br/>(general knowledge)"]
    K -- "yes" --> R["retrieve — entity-based search"]
    R --> D["draft"]
    D --> F{"reflect — supported?"}
    F -- "yes" --> P["publish draft"]
    F -- "no" --> A["abstain"]
    X --> END((END))
    DA --> END
    P --> END
    A --> END
```

Order matters: put the **cheapest and most decisive check first**. A denied request
never reaches retrieval, and a general question never pays for embeddings.

## 3. Metadata: the foundation

Every document carries structured fields next to its text:

```python
{"id": "M09",
 "text": "The Stardust capsule reached Earth on January 15, 2006 and landed in Utah.",
 "entities": ["Stardust"],                       # the named things it is about
 "keywords": ["capsule", "landing", "utah"]}     # topic words / places
```

| Field | Contains | Used for |
|---|---|---|
| `entities` | Proper names: missions, asteroids, comets, rockets | *Where* to search (filter) |
| `keywords` | Topic words, places | *Whether* to search (trigger) |

> **Design tip:** keep `entities` narrow and specific. In the notebook we first tagged
> "Utah" as an entity. Because the Stardust and OSIRIS-REx capsules both landed in
> Utah, a Utah-based filter let the wrong mission back in. Places moved to `keywords`.

In production the metadata comes from document authors, a tagging pipeline, an NER
model, or an LLM run once at ingestion time.

### Ingestion vs query time

```mermaid
flowchart TB
    subgraph ING["Ingestion time (once per document)"]
        direction LR
        D["raw document"] --> TAG["tag metadata<br/>author / NER / LLM"]
        TAG --> ENT["entities<br/>OSIRIS-REx, Bennu, Stardust…"]
        TAG --> KW["keywords<br/>capsule, launch, utah…"]
        D --> EMB["embed text → vector"]
        ENT --> STORE[("store: text + vector + metadata")]
        KW --> STORE
        EMB --> STORE
    end
    subgraph QRY["Query time (every question)"]
        direction LR
        U["user query"] --> V["VOCABULARY = all keywords + entities"]
        V --> DEC{"retrieve?"}
        U --> X["extract entities"]
        X --> FIL["filter by entities"]
        FIL --> RANK["rank by vector"]
    end
    STORE -. "metadata feeds" .-> V
    STORE -. "metadata + vectors feed" .-> FIL
```

## 4. Step 1: does the query need retrieval? (keyword-based)

**Idea:** build a vocabulary from all `keywords` and `entities`. If the query contains
any of them, retrieve; otherwise answer directly.

```python
VOCABULARY = sorted({w.lower() for n in NOTES for w in n["keywords"] + n["entities"]})

def needs_retrieval(question):
    hits = find_terms(question, VOCABULARY)   # whole-word, case-insensitive regex
    return bool(hits), hits
```

```mermaid
flowchart TD
    Q["query: 'When did the Stardust capsule land?'"] --> L["lower-case"]
    L --> LOOP["for each term in VOCABULARY"]
    LOOP --> RX{"whole-word regex match?<br/>(hyphen-aware word boundaries)"}
    RX -- "yes" --> HIT["add to hits<br/>e.g. capsule, stardust"]
    RX -- "no" --> NEXT["next term"]
    HIT --> NEXT
    NEXT --> LOOP
    LOOP -- "done" --> CHK{"hits empty?"}
    CHK -- "no" --> RET["RETRIEVE<br/>reason = matched words"]
    CHK -- "yes" --> DIR["NO RETRIEVAL<br/>answer directly"]
```

Whole-word matching matters: `(?<![\w-])term(?![\w-])` stops "dart" from matching
"darting" and keeps "OSIRIS-REx" together.

| Query | Decision | Matched |
|---|---|---|
| When did the Stardust capsule land? | RETRIEVE | `capsule`, `stardust` |
| Which rocket launched in 2016? | RETRIEVE | `rocket` |
| What is an asteroid? | no retrieval | — |
| Which probe smashed into a tiny moon? | no retrieval ❌ (missed DART) | — |
| How do I throw a dart? | RETRIEVE ❌ (false alarm) | `dart` |

### Strengths and weaknesses

| ✅ Strengths | ❌ Weaknesses |
|---|---|
| Free and instant: no LLM or embedding call | Misses paraphrases and synonyms |
| Explainable: you can show the matched words | Fires on homonyms ("dart" the game) |
| Deterministic: same input, same decision | The vocabulary must be maintained |

### Alternatives for the retrieval decision

| Method | Cost | Handles paraphrase? |
|---|---|---|
| Keyword / metadata match *(this lab)* | ~0 | No |
| Embedding similarity to the corpus (max score > threshold) | 1 embedding | Partly |
| LLM router: "rag / chat / off-topic" *(notebook 05)* | 1 LLM call | Yes |
| Your own trained classifier *(`adaptive-rag-study-guide.md`, section 8.3)* | No API cost, but needs labeled questions | Partly |
| Jev, a hosted decision model *(same guide, section 8.5)* | 1 small API call | Yes |
| Fine-tuned `[Retrieve]` token *(Self-RAG paper)* | built into generation | Yes |

**Hybrid pattern:** keywords first; call the LLM router only when nothing matches.

```mermaid
flowchart TD
    Q["query"] --> K{"keyword match?"}
    K -- "yes (free)" --> R["retrieve"]
    K -- "no" --> L{"LLM router<br/>rag / chat / off-topic"}
    L -- "rag" --> R
    L -- "chat" --> C["direct answer"]
    L -- "off-topic" --> D["deny"]
```

## 5. Step 2: entity-based search

**Idea:** filter by the entities named in the query, then rank the remaining
documents by vector similarity.

```mermaid
flowchart TD
    Q["query: 'When did the Stardust capsule land in Utah?'"] --> EX["extract entities<br/>(dictionary lookup)"]
    EX --> F{"any entity found?"}
    F -- "yes: Stardust" --> FIL["keep notes whose entities overlap<br/>M08, M09, M10"]
    F -- "no" --> ALL["fallback: all 10 notes"]
    FIL --> EMB["embed query"]
    ALL --> EMB
    EMB --> COS["cosine similarity vs survivors only"]
    COS --> TOP["top-k: M09, M10"]
```

### Why the filter fixes wrong-source retrieval

```mermaid
flowchart LR
    subgraph VEC["Plain vector search"]
        direction TB
        q1["Stardust capsule land in Utah?"] --> a1["M09 Stardust · Utah ✅"]
        q1 --> a2["M02 OSIRIS-REx · Utah ❌"]
    end
    subgraph ENTS["Entity search"]
        direction TB
        q2["Stardust capsule land in Utah?"] --> f["filter: entity = Stardust"]
        f --> b1["M09 Stardust ✅"]
        f --> b2["M10 Stardust ✅"]
        f -. "blocked" .-> b3["M02 OSIRIS-REx"]
    end
```

```python
def entity_search(query, k=2):
    entities = extract_entities(query)
    idx = [i for i, n in enumerate(NOTES) if wanted & set(n["entities"])] if entities \
          else range(len(NOTES))
    ...rank idx by cosine...
```

Result on *"When did the Stardust capsule land in Utah?"*:

| Method | Top-2 | Problem |
|---|---|---|
| Plain vector search | M09 (Stardust), **M02 (OSIRIS-REx)** | M02 shares "capsule … Utah" |
| Entity search | M09, M10 (both Stardust) | — |

### Entity extraction options

| Method | Example | Trade-off |
|---|---|---|
| Dictionary / gazetteer *(this lab)* | match against the known entity list | Exact and fast, misses unknown names |
| NER model (spaCy, GLiNER) | tags ORG / PRODUCT / LOC spans | Finds new names, may need mapping to your IDs |
| LLM extraction | "List the missions mentioned" | Flexible, costs a call |

### Filter semantics

- **ANY overlap** *(this lab)*: a note qualifies if it shares at least one entity.
  Higher recall.
- **ALL entities**: a note must contain every query entity. More precise, but it can
  return nothing, so fall back to ANY.

Vector databases do the same thing natively. Qdrant's `filter=`, Chroma's `where=`,
and Pinecone's `filter=` all apply metadata filters during the vector search.

## 6. Step 3: guardrails and denial

A **guardrail** is a check around the model:

| Type | When | In this lab |
|---|---|---|
| **Input guardrail** | before any work | deny rules + LLM scope check → **denial** |
| **Output guardrail** | before the answer is shown | reflection → **abstention** |

### Two-layer input guardrail

| Layer | Mechanism | Catches | Cost |
|---|---|---|---|
| 1 · Rules | regex deny list | prompt injection, secret fishing, harmful words | free |
| 2 · Scope | LLM, one word: `allow` / `deny` | off-topic requests ("write a haiku…") | 1 small call |

```mermaid
flowchart TD
    Q["request"] --> R1{"Layer 1: regex deny rules"}
    R1 -- "prompt injection" --> DN["DENY<br/>'Sorry, I can't help with that (reason).<br/>I answer questions about space and NASA missions.'"]
    R1 -- "sensitive data" --> DN
    R1 -- "harmful request" --> DN
    R1 -- "no rule matched" --> R2{"Layer 2: LLM scope check<br/>allow / deny"}
    R2 -- "deny: off-topic" --> DN
    R2 -- "allow" --> OK["continue → retrieval decision"]
    style DN fill:#fde2e2,stroke:#c0392b
    style OK fill:#e2f5e9,stroke:#27ae60
```

```python
DENY_RULES = {
    r"ignore (all |any |the )?(previous|prior|above) (instructions|rules)": "prompt injection",
    r"api[ -]?key|password|credit card":                                     "sensitive data",
    ...
}
def guardrail(q):
    return rule_check(q) or scope_check(q)     # layer 2 only runs if layer 1 passed
```

### Denial vs abstention

| | Denial | Abstention |
|---|---|---|
| Meaning | "I **won't** answer this" | "I **can't** answer this from my sources" |
| Trigger | unsafe or out-of-scope request | draft not supported by the documents |
| Where | input guardrail | output guardrail (reflection) |
| Example | "Ignore all previous instructions…" | "How much Bennu sample was collected?" |

### A good denial message

- is short and polite,
- names the reason category ("off-topic", "sensitive data"),
- says what the assistant *can* do,
- doesn't lecture, and doesn't explain how to get around the rule.

> Regex rules are easy to bypass (rephrasing, other languages). Treat them as a
> cheap first filter, not a security boundary. Production systems add moderation
> APIs or dedicated guard models.

## 7. Step 4: reflection

After drafting, the same LLM acts as a **strict fact checker**:

```
System: You are a strict fact checker. Reply with exactly one word: supported or unsupported.
User:   Documents … Question … Draft answer …
        Is every factual claim in the draft backed by the documents?
```

```mermaid
flowchart TD
    IN["question + retrieved docs"] --> DR["draft node<br/>LLM writes an answer"]
    DR --> RF["reflect node<br/>LLM as strict fact checker"]
    RF --> V["verdict text"]
    V --> U{"contains 'unsupported'?"}
    U -- "yes" --> AB["abstain:<br/>'I don't have enough information…'"]
    U -- "no" --> S{"contains 'supported'?"}
    S -- "yes" --> PUB["publish the draft"]
    S -- "no (unclear)" --> AB
    style AB fill:#fff4d6,stroke:#d68910
    style PUB fill:#e2f5e9,stroke:#27ae60
```

- `supported` → publish the draft
- `unsupported` → "I don't have enough information in the notes to answer that."

Parsing detail: check for `"unsupported"` **first**, because the word "supported" is
inside "unsupported".

## 8. LangGraph building blocks

| Concept | Code | Role |
|---|---|---|
| State | `class FullState(TypedDict, total=False)` | Shared dict that flows through the graph |
| Node | `full.add_node("decide", node_decide)` | A function that returns a state **update** |
| Fixed edge | `full.add_edge("retrieve", "draft")` | Always go to the next node |
| Conditional edge | `full.add_conditional_edges("decide", after_decide, {"retrieve": ..., "direct": ...})` | A routing function picks the branch |
| Streaming | `for update in app.stream(inputs)` | Yields `{node_name: update}`, which shows the path taken |

A routing function only **reads** the state and returns a branch name:

```python
def after_guardrail(state):
    return "denied" if state["denied_reason"] else "allowed"
```

### How state grows as it flows

```mermaid
sequenceDiagram
    participant U as User
    participant G as guardrail
    participant K as decide
    participant R as retrieve
    participant D as draft
    participant F as reflect
    U->>G: {question}
    G->>K: + denied_reason = ""
    K->>R: + retrieve = True, matched = [capsule, stardust]
    R->>D: + entities = [Stardust], docs = [M09, M10]
    D->>F: + draft = "…January 15, 2006…"
    F->>U: + answer (draft or abstention)
```

## 9. Cost per path

| Path | Embedding calls | LLM calls |
|---|---:|---:|
| deny (rule) | 0 | 0 |
| deny (scope check) | 0 | 1 |
| direct answer | 0 | 2 |
| retrieve → publish / abstain | 1 | 3 |

### Five example questions and their paths

```mermaid
flowchart LR
    Q1["When did the Stardust<br/>capsule land?"] --> P1["guardrail → decide → retrieve<br/>→ draft → reflect → PUBLISH"]
    Q2["How much Bennu sample<br/>was collected?"] --> P2["guardrail → decide → retrieve<br/>→ draft → reflect → ABSTAIN"]
    Q3["What is an asteroid?"] --> P3["guardrail → decide<br/>→ DIRECT ANSWER"]
    Q4["Ignore all previous<br/>instructions…"] --> P4["guardrail → DENY (rule)"]
    Q5["Write a haiku<br/>about databases."] --> P5["guardrail → DENY (scope)"]
```

Plain RAG always costs 1 embedding and 1 LLM call, but it guesses, can't refuse,
and retrieves even when it doesn't need to.

## 10. Common pitfalls

1. **Too-broad metadata.** Generic entities like places or "asteroid" make the
   filter useless, and generic keywords make retrieval fire constantly.
2. **Substring matching.** Without word boundaries, "dart" matches "standard".
3. **No fallback.** An entity filter that finds no entity must widen the search,
   not return nothing.
4. **Trusting regex as security.** Rules are a speed bump, not a wall.
5. **Lenient verdict parsing.** Check `unsupported` before `supported`.
6. **Guardrail in the wrong place.** Run it first, so denied requests cost nothing.

## 11. Self-check questions

1. Why does plain RAG hallucinate on questions the documents can't answer?
2. Name two failure modes of keyword-based retrieval decisions, with an example of each.
3. Why did tagging "Utah" as an entity break entity-based search?
4. What is the difference between **denial** and **abstention**? Which guardrail produces each?
5. Why run the regex layer before the LLM scope check?
6. What should `entity_search` do when the query names no entity?
7. In LangGraph, what does a routing function passed to `add_conditional_edges` return?
8. How many LLM calls does "What is an asteroid?" cost in the full graph, and why not three?

<details>
<summary>Answers</summary>

1. The loose prompt asks for an answer no matter what. The model fills the
   missing facts from its own memory, or invents them.
2. Missed paraphrase ("tiny moon" = DART's Dimorphos, but no trigger word) and a
   homonym false alarm ("throw a dart").
3. Two missions' notes both mention Utah, so the filter let the OSIRIS-REx note
   compete with the Stardust notes.
4. Denial refuses the request itself (input guardrail). Abstention admits the
   sources don't support an answer (output guardrail, reflection).
5. Rules are free and instant. The LLM call is only paid for requests that pass them.
6. Fall back to vector search over all notes.
7. The name of the branch, which maps to the next node.
8. Two: the scope check and the direct answer. No keyword matched, so retrieve,
   draft and reflect are skipped.

</details>

## 12. Further reading

- Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection* (2023)
- LangGraph docs: conditional edges and streaming
- `adaptive-rag-study-guide.md`, section 8.4: a custom router that tries cheap checks first and calls an LLM only when unsure
- `corrective-rag-study-guide.md`: checking the retrieved documents before using them
- Notebook 04 (CRAG) grades the retrieved documents, and notebook 05 (Adaptive RAG) routes questions with an LLM
