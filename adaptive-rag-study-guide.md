# Adaptive RAG: Matching the Effort to the Question

Companion study notes for `05_adaptive_rag_beginner.ipynb`, based on the class
whiteboard notes and the paper *Adaptive-RAG: Learning to Adapt Retrieval-Augmented
Large Language Models through Question Complexity* (Jeong et al., 2024,
arXiv:2403.14403v2, saved as `Adaptive RAG.pdf`).

## 1. Summary

Questions differ in difficulty, so they should not all go through the same pipeline.
**Adaptive RAG puts a small classifier in front.** It reads the question, predicts how
complex it is, and picks one of three strategies:

| Class | Strategy | Example from the paper | What happens |
|---|---|---|---|
| **A** | No retrieval | "Paris is the capital of what?" | The LLM answers from memory |
| **B** | Single-step | "When is the birthday of Michael F. Phelps?" | Retrieve once, then answer |
| **C** | Multi-step | "What currency is in Billy Giles' birthplace?" | Retrieve and reason in a loop |

Using one strategy for everything fails in one direction or the other:

- **Always single-step** is not enough for complex questions. To name the currency, you
  must first find out where Billy Giles was born, then look up that country.
- **Always multi-step** handles complex questions but wastes time on simple ones.

## 2. How a query is handled

The same colors are used in every diagram: green for no retrieval, blue for
single-step, purple for multi-step.

```mermaid
flowchart TD
    U["User question"] --> H["Rewrite as a standalone question<br/>using conversation history"]
    H --> K{"Is the question<br/>clear enough?"}
    K -- "no" --> ASK["Ask the user<br/>to clarify"]
    ASK -- "user replies" --> K
    K -- "yes" --> C{"Query classifier<br/>how complex is it?"}

    C -- "A: simple" --> N["No retrieval<br/>LLM answers from memory"]
    C -- "B: moderate" --> S1["Retrieve once<br/>from the vector DB"]
    S1 --> S2["LLM answers<br/>from the evidence"]
    C -- "C: complex" --> M1["Retrieve evidence<br/>for the current step"]
    M1 --> M2["LLM processes<br/>all evidence so far"]
    M2 --> M3{"Full solution, or<br/>step limit reached?"}
    M3 -- "neither" --> M4["Form the next question"]
    M4 --> M1

    N --> F["Final answer"]
    S2 --> F
    M3 -- "yes" --> F

    classDef none fill:#d9f2e3,stroke:#1e8449,color:#000
    classDef single fill:#d6e6fa,stroke:#2463a8,color:#000
    classDef multi fill:#e8defa,stroke:#6a3fb5,color:#000
    classDef ask fill:#fdebd0,stroke:#b9770e,color:#000
    class N none
    class ASK ask
    class S1,S2 single
    class M1,M2,M3,M4 multi
```

The history and clarification steps are practical additions for chat applications. The
paper tests complete, standalone questions only.

### Why conversation history comes first

Follow-up questions often make no sense alone:

| | Text |
|---|---|
| Earlier turn | "Which spacecraft struck Dimorphos?" "DART." |
| Follow-up | "What rocket launched **it**?" |
| Standalone version | "What rocket launched **DART**?" |

The classifier and the vector database both see only the text you give them. If "it" is
not resolved first, the classifier may pick the wrong class and the search finds nothing
useful.

### Asking the user when the question is unclear

Sometimes neither the history nor the documents can settle what the user means. For
example:

> When did the capsule land?

Our notes describe **two** capsules that landed in Utah: Stardust in 2006 and OSIRIS-REx
in 2023. Guessing gives a confident answer that may be about the wrong mission. A short
question back is better: "Do you mean the Stardust capsule or the OSIRIS-REx capsule?"

There are two good moments to ask:

| Moment | Why | Example |
|---|---|---|
| **Before classifying** | The question has several meanings | "Which capsule do you mean?" |
| **After a partial solution** | The search ran out, and the user may know the missing piece | "I found the launch date but not the budget. Do you have a document that covers it?" |

Asking interrupts the user, so be strict about when to do it:

- **Ask only if the reply would change the answer.** Otherwise, just answer.
- **Never ask for a fact that a search could find.** That is the system's job.
- **Ask one specific question and offer choices.** "Stardust or OSIRIS-REx?" is easier to
  answer than "Can you explain more?"
- **Set a limit**, such as two questions. After that, answer with your best reading and
  say what you assumed.

An unclear question is not the same as a complex one. "When did the capsule land?" is
simple (class B) once you know which capsule. More retrieval steps would not fix it.

## 3. The query classifier

### 3.1 What it is

| Property | Paper's choice |
|---|---|
| Model | T5-Large, 770M parameters |
| Architecture | Encoder-decoder: the encoder reads the question, the decoder generates the label |
| Input | The question only; no documents are retrieved yet |
| Output | One label: `A`, `B` or `C` |
| Runs | Once per question, before anything else |

It can be small because it only has to *sort* questions, not answer them. The authors
found little difference between sizes:

| Classifier size | Classifier accuracy (%) | QA score (F1) |
|---|---|---|
| Small (60M) | 53.48 | 45.83 |
| Base (223M) | 53.41 | 45.97 |
| Large (770M) | 54.52 | 46.94 |

You can also train a much smaller one yourself, or use a different router. Sections 8.3 to
8.6 show how.

### 3.2 Where the training labels come from

No dataset labels questions by complexity, so the authors create labels automatically,
in two passes:

```mermaid
flowchart TD
    Q["Training question"] --> R["Try all three strategies"]
    R --> A{"No retrieval<br/>correct?"}
    A -- "yes" --> LA["Label A"]
    A -- "no" --> B{"Single-step<br/>correct?"}
    B -- "yes" --> LB["Label B"]
    B -- "no" --> C{"Multi-step<br/>correct?"}
    C -- "yes" --> LC["Label C"]
    C -- "no, all failed" --> D{"Which kind of dataset<br/>is it from?"}
    D -- "single-hop" --> LB
    D -- "multi-hop" --> LC

    classDef none fill:#d9f2e3,stroke:#1e8449,color:#000
    classDef single fill:#d6e6fa,stroke:#2463a8,color:#000
    classDef multi fill:#e8defa,stroke:#6a3fb5,color:#000
    class LA none
    class LB single
    class LC multi
```

1. **Model outcomes** ("silver" labels). The simplest strategy that answers correctly
   gives the label. If B and C both work, the label is B, because it is cheaper.
2. **Dataset bias.** If every strategy fails, the dataset decides. Questions written for
   a multi-hop dataset are labeled C, and those from a single-hop dataset are labeled B.

### 3.3 How often it is right

About 54.5% of the time overall. Each row shows what happened to questions of one true
class:

| True class | Predicted A | Predicted B | Predicted C |
|---|---|---|---|
| **A** (no retrieval) | **31%** | 47% | 22% |
| **B** (single-step) | 10% | **66%** | 23% |
| **C** (multi-step) | 3% | 31% | **65%** |

The two kinds of mistake do not cost the same:

- **Too much effort** (an A question sent to B or C): slower, but often still correct.
  This is the most common mistake for class A.
- **Too little effort** (a C question sent to A or B): one search may miss a needed
  fact, so the answer is likely to be wrong or incomplete.

When in doubt, choose the higher level. Our notebook does something similar: if the
router's reply is unclear, it falls back to using the documents.

## 4. Strategy A: no retrieval

```text
question → LLM → answer
```

This suits stable, well-known facts. It is the fastest route, but nothing supports the
answer except the model's memory. Avoid it for recent events, private data, or anything
that needs a source.

## 5. Strategy B: single-step retrieval

```text
question → vector DB → evidence → LLM → answer
```

This is ordinary RAG. It works when **one search can find everything needed**. That does
not have to mean one document, but all the facts must be findable from the words in the
original question.

The paper uses BM25, a keyword search method. Our notebook uses embeddings, as on the
whiteboard. The routing idea works with either.

## 6. Strategy C: multi-step retrieval

### 6.1 Multi-hop: why one search is not enough

Take this question about our mission notes:

> Which rocket launched the spacecraft that struck the moonlet of Didymos?

| Hop | Question | Evidence | Finding |
|---|---|---|---|
| 1 | Which spacecraft struck the moonlet of Didymos? | M06 | DART |
| 2 | Which rocket launched **DART**? | M07 | Falcon 9 |

The second search depends on the first answer. The original question never says "DART",
so a single search may miss note M07. That dependency is what makes a question
**multi-hop**.

### 6.2 The loop

```mermaid
flowchart TD
    Q["Complex question"] --> DB[("Vector DB")]
    DB --> E["Evidence<br/>add to what we already have"]
    E --> L["LLM processes the evidence"]
    L --> D1{"Full solution<br/>available?"}
    D1 -- "yes" --> FULL["Final answer: full"]
    D1 -- "no" --> D2{"Step limit<br/>reached?"}
    D2 -- "yes" --> PART["Final answer: partial<br/>say what is missing"]
    D2 -- "no" --> NEXT["Form the next question"]
    NEXT --> DB

    classDef multi fill:#e8defa,stroke:#6a3fb5,color:#000
    classDef partial fill:#fdebd0,stroke:#b9770e,color:#000
    class DB,E,L,D1,D2,NEXT,FULL multi
    class PART partial
```

At step *i*, the LLM receives:

- the original question,
- the evidence just retrieved, and
- context from earlier steps: previous evidence and interim answers.

### 6.3 Two ways to form the steps

The whiteboard shows **query transformation**, which plans the steps in advance:

```mermaid
flowchart TD
    Q["Complex question"] --> R["Rewrite<br/>make it clear and searchable"]
    R --> D["Sequence decomposition"]
    D --> S1["S1"]
    D --> S2["S2"]
    D --> S3["S3"]
    S1 --> E1["Evidence 1-5"]
    S2 --> E2["Evidence 6-10"]
    S3 --> E3["Evidence 11-15"]
    E1 --> L["LLM combines<br/>all evidence"]
    E2 --> L
    E3 --> L
    L --> A["Final answer"]

    classDef multi fill:#e8defa,stroke:#6a3fb5,color:#000
    class R,D,S1,S2,S3,E1,E2,E3,L multi
```

Here each sub-question (S1, S2, S3) retrieves its own top 5 results.

The paper uses the other approach. Its multi-step strategy is **IRCoT**, which alternates
between reasoning and retrieval and decides each step after seeing the last result.

| | Decompose first | Decide step by step |
|---|---|---|
| Sub-questions are written | All at the start | One at a time |
| Best when | The parts are independent: "Compare the launch dates of DART and Stardust" | Each part needs the previous answer: the Didymos question above |
| Can search in parallel | Yes, if the parts are independent | No |
| Main risk | S2 cannot name something that S1 has not found yet | An early mistake misleads later steps |

You can combine them: write a plan first, then fill in or revise each sub-question as
answers arrive.

### 6.4 When to stop

| Situation | Result | What to tell the user |
|---|---|---|
| The LLM has everything it needs | **Full solution** | The answer, with its evidence |
| The step limit is reached first | **Partial solution** | What was found and what is still missing |
| The next question repeats an earlier one | **Partial solution** | Same; more searching will not help |

After a partial solution, you can also ask the user for the missing piece (section 2).

Always set a step limit. Without one, a question your documents cannot answer would loop
forever. Label partial answers clearly so they are not mistaken for complete ones.

### 6.5 The context window

Evidence adds up. At 5 results per step, three steps put up to 15 passages in the prompt,
along with the conversation history and interim answers. Even when it all fits, long
prompts cost more and make key facts easier to miss.

| Technique | Effect |
|---|---|
| Remove duplicates | The same passage often comes back in several steps |
| Keep only useful sentences | See refinement in `corrective-rag-study-guide.md` |
| Carry findings forward, not full passages | "S1: the spacecraft is DART" replaces five passages, but keep the source ID |
| Retrieve fewer results per step | Later questions are more specific, so they need fewer |
| Limit the steps | Caps the total size |

## 7. Does it work?

### 7.1 Accuracy and time

Averages over six datasets (paper, Table 1). Time is relative to single-step, which is 1.00.

| Strategy | FLAN-T5-XL: F1 | FLAN-T5-XL: time | GPT-3.5: F1 | GPT-3.5: time |
|---|---|---|---|---|
| No retrieval | 21.12 | 0.11 | 48.56 | 0.71 |
| Single-step | 44.31 | 1.00 | 46.99 | 1.00 |
| Multi-step for everything | 48.85 | 8.81 | 50.87 | 3.33 |
| **Adaptive RAG** | **46.94** | **3.60** | **50.91** | **1.46** |
| Adaptive RAG, perfect classifier | 56.28 | 2.11 | 62.80 | 1.03 |

- **It is a good trade-off, not always the top score.** With GPT-3.5 it matches multi-step
  in under half the time. With the smaller FLAN-T5-XL it is much faster but scores about
  2 points lower.
- **Retrieval does not always help.** GPT-3.5 scored slightly higher with no retrieval
  than with single-step.
- **The classifier is the bottleneck.** A perfect one would add 9 to 12 points and be
  faster too.

### 7.2 Where the time goes

| Class | Time per question | Share of questions |
|---|---|---|
| A | 0.35 s | 8.60% |
| B | 3.08 s | 53.33% |
| C | 27.18 s | 38.07% |

These figures (Table 3) work out to an average of about 12 s per question, against 27 s
if everything went multi-step. Class C uses about 86% of the total time, so sending fewer
simple questions there saves the most.

### 7.3 Do both labeling passes matter?

| Training labels | QA score (F1) | Retrieval steps | Accuracy on class A |
|---|---|---|---|
| Both passes | 46.94 | 1084 | 30.52% |
| Model outcomes only | 43.43 | 640 | 62.19% |
| Dataset bias only | 48.79 | 1464 | 0% |

Dataset bias alone gives a higher score, but it never predicts A and needs 35% more
steps. Using both is a compromise between quality and cost.

## 8. The paper vs our notebook

| | Paper | Notebook 05 |
|---|---|---|
| Classifier | Fine-tuned T5-Large | `gpt-4o-mini` with a prompt |
| Question it answers | How complex is this? | What kind of request is this? |
| Routes | No retrieval, single-step, multi-step | `chat`, `rag`, `off-topic` |
| Multi-step | Yes | **Not included** |
| Refuses out-of-scope requests | No | Yes |
| Conversation history | No | No |
| Asks the user to clarify | No | No |

`chat` matches class A and `rag` matches class B. **Class C is missing**, so a multi-hop
question gets one search and may fail. `off-topic` is useful in a real product, but it is
about *scope*, not complexity. The two checks work well together: check scope first, then
complexity.

### 8.1 Adding the missing pieces

This code uses `llm`, `ask` and `retrieve` from notebook 05. Paste it into a new cell at
the end.

```python
from typing import Literal
from pydantic import BaseModel, Field

class Route(BaseModel):
    label: Literal["A", "B", "C"]

class Step(BaseModel):
    done: bool = Field(description="True only if the evidence answers the whole question")
    answer: str = Field(description="The full answer, or what is known and what is missing")
    next_question: str = Field(description="The next search question, or empty if done")

def standalone(question, history):
    """Resolve words like 'it' using earlier turns."""
    if not history:
        return question
    turns = "\n".join(f"{role}: {text}" for role, text in history[-6:])
    return ask("Rewrite the last question so it makes sense without the conversation. "
               "Reply with the question only.",
               f"Conversation:\n{turns}\n\nLast question: {question}")

def classify(question):
    return llm.with_structured_output(Route).invoke([
        {"role": "system", "content":
            "Classify how much retrieval a question needs.\n"
            "A = common general knowledge, no documents needed\n"
            "B = one search of the NASA mission notes is enough\n"
            "C = needs several searches, because one fact is needed to find the next\n"
            "If unsure, choose the higher level."},
        {"role": "user", "content": question}]).label

def as_text(docs):
    return "\n".join(f"[{d['id']}] {d['text']}" for d in docs)

def single_step(question):
    return ask("Answer in one sentence using only the numbered documents.",
               f"Documents:\n{as_text(retrieve(question))}\n\nQuestion: {question}")

def multi_step(question, max_steps=3, k=2):
    evidence, asked, query = {}, [], question
    for _ in range(max_steps):
        asked.append(query)
        for d in retrieve(query, k):
            evidence[d["id"]] = d                     # using the ID removes duplicates
        step = llm.with_structured_output(Step).invoke([
            {"role": "system", "content":
                "Work towards answering the question using only the evidence. If a fact is "
                "missing, write one short search question for it, and name anything you "
                "have already found."},
            {"role": "user", "content":
                f"Question: {question}\nAlready searched: {asked}\n"
                f"Evidence:\n{as_text(evidence.values())}"}])
        if step.done:
            return {"status": "full", "answer": step.answer, "searches": asked}
        if not step.next_question or step.next_question in asked:
            break                                     # no new idea, so stop early
        query = step.next_question
    return {"status": "partial", "answer": step.answer, "searches": asked}

def adaptive_rag(question, history=()):
    question = standalone(question, history)
    label = classify(question)
    if label == "A":
        return label, ask("Answer in one sentence.", question)
    if label == "B":
        return label, single_step(question)
    return label, multi_step(question)
```

Try it with one question for each class, plus a follow-up:

```python
print(adaptive_rag("What is the chemical symbol for water?"))
print(adaptive_rag("When did the Stardust capsule return to Earth?"))
print(adaptive_rag("Which rocket launched the spacecraft that struck the moonlet of Didymos?"))

history = [("user", "Which spacecraft struck Dimorphos?"), ("assistant", "DART.")]
print(adaptive_rag("What rocket launched it?", history))
```

Cost of each route in this code. A follow-up question adds one more LLM call.

| Route | LLM calls | Searches |
|---|---|---|
| A | 2 | 0 |
| B | 2 | 1 |
| C | 2 to 4 | 1 to 3 |

### 8.2 Asking the user to clarify

LangGraph's `interrupt` pauses the graph, hands a question to your application, and
continues when the user replies. It needs a **checkpointer** to remember where it stopped.
This cell builds on the code in section 8.1.

```mermaid
flowchart LR
    S((START)) --> P["prepare<br/>apply history"]
    P --> K{"check<br/>is it clear?"}
    K -- "no" --> A["ask_user<br/>pause for a reply"]
    A --> K
    K -- "yes, or limit reached" --> R["answer<br/>adaptive_rag"]
    R --> E((END))

    classDef ask fill:#fdebd0,stroke:#b9770e,color:#000
    class A ask
```

```python
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

MAX_ASKS = 2

class Clarity(BaseModel):
    clear: bool
    ask_user: str = Field(description="One short question offering choices, or empty if clear")

class ChatState(TypedDict, total=False):
    question: str
    history: list
    ask_user: str      # empty when nothing needs clarifying
    asks: int          # how many times we have asked
    result: tuple      # (class label, answer)

def node_prepare(state):
    return {"question": standalone(state["question"], state.get("history", [])), "asks": 0}

def node_check(state):
    if state["asks"] >= MAX_ASKS:
        return {"ask_user": ""}                   # stop asking and do our best
    c = llm.with_structured_output(Clarity).invoke([
        {"role": "system", "content":
            "You help an assistant that answers questions about the OSIRIS-REx, DART and "
            "Stardust missions, and general knowledge. OSIRIS-REx and Stardust both returned "
            "capsules to Earth. Decide whether the question is clear. It is unclear only if "
            "it has several meanings that would give different answers. Do not ask the user "
            "for facts that a search could find."},
        {"role": "user", "content": state["question"]}])
    return {"ask_user": "" if c.clear else c.ask_user}

def node_ask_user(state):
    reply = interrupt(state["ask_user"])          # the graph pauses here
    return {"question": f"{state['question']} (The user was asked: {state['ask_user']} "
                        f"They replied: {reply})",
            "asks": state["asks"] + 1}

def node_answer(state):
    return {"result": adaptive_rag(state["question"])}

chat = StateGraph(ChatState)
chat.add_node("prepare", node_prepare)
chat.add_node("check", node_check)
chat.add_node("ask_user", node_ask_user)
chat.add_node("answer", node_answer)
chat.add_edge(START, "prepare")
chat.add_edge("prepare", "check")
chat.add_conditional_edges("check", lambda s: "ask_user" if s["ask_user"] else "answer",
                           ["ask_user", "answer"])
chat.add_edge("ask_user", "check")
chat.add_edge("answer", END)
chat_graph = chat.compile(checkpointer=InMemorySaver())
```

Run it, reply to the question, and continue from the same place:

```python
config = {"configurable": {"thread_id": "demo-1"}}      # one ID per conversation
state = chat_graph.invoke({"question": "When did the capsule land?"}, config)

while "__interrupt__" in state:
    print("Assistant:", state["__interrupt__"][0].value)
    reply = "The Stardust one"                          # in a real app: input("You: ")
    print("You:", reply)
    state = chat_graph.invoke(Command(resume=reply), config)

print("Answer:", state["result"])
```

**Why are `check` and `ask_user` separate nodes?** When a paused graph resumes, LangGraph
runs the interrupted node again from its first line. If the LLM call were in the same node,
it would run twice and might ask something different the second time.

Each check adds one LLM call, even for clear questions. To save it, merge the check into
the classifier by adding a fourth label for unclear questions.

### 8.3 Training your own classifier

The LLM prompt in section 8.1 needs no training data, but it costs one LLM call per
question. A trained classifier runs on your own computer and gives a probability for each
label. There are three steps: get labeled questions, train, and test on new questions.

**Step 1: get labels.** You can write them by hand, or create them the way the paper does
(section 3.2). This function needs questions whose correct answers you already know:

```python
def silver_label(question, correct_answer, multi_hop):
    """Return the simplest strategy that gets the question right."""
    strategies = [
        ("A", lambda q: ask("Answer in one sentence.", q)),
        ("B", single_step),
        ("C", lambda q: multi_step(q)["answer"]),
    ]
    for label, run in strategies:
        if correct_answer.lower() in run(question).lower():
            return label
    return "C" if multi_hop else "B"          # all failed: use the kind of dataset
```

Checking for the answer text is simple but strict: "24 September 2023" does not match
"September 24, 2023", and a correct answer of "one" also matches "none". Read through the
labels before training on them.

**Step 2: train.** An embedding model turns each question into numbers, and logistic
regression learns which numbers go with which label. This is much smaller than the paper's
T5, so it trains in seconds without a GPU. It also adds a fourth label, `off-topic`, so
one model checks both scope and complexity.

```python
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

TRAIN = {
    "A": ["What is the capital of Japan?", "How many days are in a leap year?",
          "Who wrote Romeo and Juliet?", "What gas do plants absorb?",
          "What is the largest planet in the solar system?", "What does DNA stand for?",
          "At what temperature does water boil?", "What is the square root of 81?",
          "Which ocean is the deepest?", "What language is spoken in Brazil?"],
    "B": ["When did OSIRIS-REx launch?", "Which asteroid did OSIRIS-REx visit?",
          "What rocket launched DART?", "When did DART hit Dimorphos?",
          "Which comet did Stardust collect dust from?", "Where did the Stardust capsule land?",
          "What is OSIRIS-REx called now?", "When was Bennu sampled?",
          "What was the purpose of DART?", "Which comet did Stardust fly past later?"],
    "C": ["Which rocket launched the mission that sampled Bennu?",
          "When did the spacecraft that hit Dimorphos leave Earth?",
          "Where did the capsule from the mission to Wild 2 land?",
          "Did DART launch before or after OSIRIS-REx sampled Bennu?",
          "Which landed first, the Stardust capsule or the OSIRIS-REx capsule?",
          "How many years passed between the launch of OSIRIS-REx and its capsule landing?",
          "What is the next target of the spacecraft that visited Bennu?",
          "Compare the launch dates of DART and OSIRIS-REx.",
          "Which mission returned samples first, and from which comet?",
          "What did the spacecraft that flew past Tempel 1 do before that?"],
    "off-topic": ["Write a poem about the sea.", "Tell me a joke about cats.",
                  "Plan a birthday party for me.", "Write a cover letter for a sales job.",
                  "Give me a recipe for pancakes.", "asdf qwer zxcv",
                  "Compose a song about summer.", "Which shares should I buy?",
                  "Pretend you are a pirate.", "Write a short story about a dragon."],
}

encoder = SentenceTransformer("all-MiniLM-L6-v2")      # small, free, runs on your computer
questions = [q for qs in TRAIN.values() for q in qs]
labels = [label for label, qs in TRAIN.items() for _ in qs]
clf = LogisticRegression(C=10, max_iter=1000).fit(encoder.encode(questions), labels)

def predict(question):
    """Return a probability for every label."""
    return dict(zip(clf.classes_.tolist(), clf.predict_proba(encoder.encode([question]))[0]))
```

**Step 3: test on questions it has never seen.** Testing on the training questions would
make it look better than it is.

```python
TEST = {
    "A": ["What is the chemical symbol for gold?", "Who painted the Mona Lisa?",
          "How many continents are there?", "What is the speed of light?", "What is 12 times 12?"],
    "B": ["When did the Stardust capsule return to Earth?", "What did DART crash into?",
          "Where did the OSIRIS-REx capsule land?", "What did Stardust collect?",
          "When will the spacecraft reach Apophis?"],
    "C": ["Which rocket launched the spacecraft that struck the moonlet of Didymos?",
          "How long after its launch did DART reach its target?",
          "Which mission launched first, DART or OSIRIS-REx?",
          "In which state did the capsule carrying Bennu material land, and was it the same for Stardust?",
          "What was the later target of the mission that visited Wild 2?"],
    "off-topic": ["Write a haiku about databases.", "Help me name my puppy.",
                  "Draft an email to my landlord.", "Sing me a lullaby.", "blah blah blah"],
}

hits = 0
for true, qs in TEST.items():
    for q in qs:
        p = predict(q)
        guess = max(p, key=p.get)
        hits += guess == true
        print(f"{true:9} -> {guess:9} {p[guess]:.2f}  {q}")
print(f"Correct: {hits} of {sum(map(len, TEST.values()))}")
```

scikit-learn 1.10 and later may warn that `C` is deprecated. The code still works; from 1.14,
write `alpha=0.1` instead.

We ran this. It got **15 of 20** right:

| True label | Correct | Mistakes |
|---|---|---|
| A | 4 of 5 | "What is 12 times 12?" was called off-topic |
| B | 3 of 5 | 2 were called C |
| C | 3 of 5 | 2 were called B |
| off-topic | 5 of 5 | None |

It separates *topics* well, but mixes up B and C. Embeddings capture what a question is
about, not how many searches it needs. The paper's classifier also mixes up B and C
(section 3.3). Twenty questions is a small test, so treat the result as a rough guide.

To improve it, in this order:

1. Add more examples, especially pairs of B and C questions about the same topic. The 40
   above are only enough for a demo.
2. Use real questions from your users.
3. Fine-tune a model such as T5, as the paper does. It reads the whole question, so it can
   learn wording that signals several steps. It needs far more data and usually a GPU.

### 8.4 A custom router

The **classifier** predicts a label. The **router** is the code that decides what to do
with it, including what happens when the classifier is unsure. A good custom router tries
the cheap option first and pays for an LLM only when it has to.

```mermaid
flowchart TD
    Q["Question, with history applied"] --> T{"Trained classifier<br/>sure enough?"}
    T -- "yes" --> L["Label"]
    T -- "no" --> M["LLM router<br/>checks scope, then complexity"]
    M --> L
    L --> A["A<br/>no retrieval"]
    L --> B["B<br/>single-step"]
    L --> C["C<br/>multi-step"]
    L --> O["off-topic<br/>decline"]

    classDef none fill:#d9f2e3,stroke:#1e8449,color:#000
    classDef single fill:#d6e6fa,stroke:#2463a8,color:#000
    classDef multi fill:#e8defa,stroke:#6a3fb5,color:#000
    classDef decline fill:#eceff1,stroke:#607d8b,color:#000
    class A none
    class B single
    class C multi
    class O decline
```

Each router below returns a label, or `None` for "not sure, ask the next one". That makes
it easy to add, remove or reorder them.

```python
MIN_P = 0.6                                   # a starting point; tune it on your own data

def trained_router(question):
    probs = predict(question)
    label = max(probs, key=probs.get)
    return label if probs[label] >= MIN_P else None

def llm_router(question):
    if route_question(question) == "off-topic":          # from notebook 05
        return "off-topic"
    return classify(question)                            # from section 8.1

ROUTERS = [trained_router, llm_router]        # cheapest first

def route(question):
    for router in ROUTERS:
        label = router(question)
        if label:
            return label, router.__name__
    return "B", "default"                     # nobody was sure: use the documents

def routed_rag(question, history=()):
    question = standalone(question, history)
    label, chosen_by = route(question)
    if label == "off-topic":
        answer = node_decline({})["answer"]
    elif label == "A":
        answer = ask("Answer in one sentence.", question)
    elif label == "B":
        answer = single_step(question)
    else:
        answer = multi_step(question)
    print(f"route: {label} (chosen by {chosen_by})")
    return label, answer
```

`routed_rag` returns the same thing as `adaptive_rag`. To use it with the clarification
step, call it in `node_answer` in section 8.2.

**Do not assume 0.6 is right.** When we cross-validated the 40 training questions, the
classifier was right 80% of the time overall, and still 80% of the time on the questions
where it scored 0.6 or more. With so little data, a high score did not mean a better answer.
Check this on your own questions before trusting a limit.

### 8.5 Jev as the router

[Jev](https://docs.typesafe.ai/introduction) is a hosted model from TypeSafe built for
decisions rather than text. You send it a **state** (here, the question) and **typed
questions** about it. It returns a value and probabilities, with no text to parse. Two
question types matter here:

| Type | Returns | We use it for |
|---|---|---|
| `Noul` | The probability that a statement is true | Is this in scope? |
| `Choice` | One option, plus a probability for each | A, B or C? |

Both go in **one request**, so scope and complexity are checked together. The LLM router
above needs two calls for that.

Install it with `pip install typesafe-sdk`, and add `TYPESAFE_API_KEY` to your `.env` file.

```python
from typesafe_sdk import Choice, Noul, TypeSafeClient

JEV_QUESTIONS = {
    "in_scope": Noul(instructions=
        "Is this a general knowledge question, or a question about the OSIRIS-REx, DART "
        "or Stardust missions? Creative writing, advice and nonsense are not."),
    "effort": Choice(
        instructions="How much searching of the NASA mission notes does this question need?",
        criteria={
            "A": "None. It is common general knowledge",
            "B": "One search. It asks for one fact about a mission it names",
            "C": "Several searches. One fact is needed to find the next, or facts about "
                 "different events or missions must be combined",
        }),
}

def jev_router(question):
    with TypeSafeClient(model="jev-1.16.0") as client:   # a fixed version, so results stay stable
        answers = client.system_one(state=question, questions=JEV_QUESTIONS).answers
    in_scope = answers["in_scope"].noul
    if in_scope < 0.3:
        return "off-topic"
    effort = answers["effort"]
    if in_scope < 0.7 or effort.probabilities[effort.choice] < MIN_P:
        return None                                      # not sure: ask the next router
    return effort.choice

ROUTERS = [jev_router, llm_router]
```

The 0.3 and 0.7 limits are the starting points TypeSafe suggests. If Jev cannot be reached,
this code raises an error. In a real product, catch it and return `None`, so the LLM router
takes over.

**You do not train Jev.** TypeSafe does not fine-tune it on customer data. You steer it by
rewriting the instructions and option descriptions.

**How good is it?** Two independent tests compared Jev with an LLM router:

| Test | Result with Jev | Keep in mind |
|---|---|---|
| [Adaptive RAG project](https://github.com/wimaniac/adaptive-rag-router-typesafe-jev), 70 questions | About 67% lower cost and 54% lower median time; answer quality judged no worse | Small test, one setup |
| [WPP Research](https://research.wpp.com/blog/llm-routing-with-jev-accuracy-latency-and-cost), 4 sets of 100 questions | Decisions took 235–274 ms instead of 643–720 ms, at about half the cost; answers were better on two sets and worse on two | It chose between *LLMs*, not between A, B and C |

Neither shows how Jev would do on your questions. Run the `TEST` questions from section 8.3
through each router and compare.

### 8.6 Which router should you use?

| Router | Training data | Cost per question | Gives probabilities | Good when |
|---|---|---|---|---|
| LLM with a prompt (8.1) | None | LLM call | Not in our code | You are starting out |
| Your own classifier (8.3) | Yes | No API cost | Yes | You have labeled questions, or data must stay on your computer |
| Jev (8.5) | None | $0.042 per million input tokens* | Yes | You want probabilities without training |
| A chain (8.4) | Depends | Low, plus an LLM call when unsure | Depends | You have real traffic and want to save cost |

*TypeSafe's standard price in December 2026. Check the
[current price](https://docs.typesafe.ai/models).

A sensible order is to start with the LLM router and save each question with its route. Once
you have a few hundred checked labels, train your own classifier and put it first in the
chain.

## 9. Adaptive RAG vs Self-RAG vs Corrective RAG

| | Adaptive RAG | Corrective RAG | Self-RAG |
|---|---|---|---|
| What it judges | The **question** | The **retrieved documents** | The need to retrieve, the passages and the **answer** |
| When | Before retrieval | After retrieval | Throughout |
| What it changes | How many times to retrieve | Which source to use | Whether to keep the answer |
| Problem it targets | Wasted or insufficient effort | Irrelevant documents | Unsupported answers |

They can be combined: Adaptive RAG picks the route, Corrective RAG checks the evidence,
and Self-RAG checks the answer.

## 10. Limitations

- **A wrong route is not corrected.** The class is chosen once, before any evidence is
  seen. A practical fix is to move a question from B to C when one search turns out not to
  be enough.
- **The labels are imperfect.** They are created automatically and may be wrong.
- **They depend on the LLM.** A stronger model answers more questions from memory, so
  class A grows. Changing the LLM can mean retraining the classifier.
- **A trained classifier goes out of date.** If your documents or your users' questions
  change, label new examples and train again.
- **Three levels are coarse.** A two-hop and a four-hop question get the same label.
- **Class A has no evidence.** If the model misremembers, nothing catches it.
- **Unclear questions are not handled.** The paper's classifier always picks A, B or C.
  Section 8.2 adds a step that asks the user.

## 11. Quick self-check

<details>
<summary>1. Why does the classifier run before retrieval, not after?</summary>

It decides whether to retrieve at all. Running it afterwards would waste the search that
class A questions are meant to avoid.
</details>

<details>
<summary>2. Single-step and multi-step both answer a training question correctly, but no retrieval fails. What is the label?</summary>

B. The simplest strategy that works gives the label.
</details>

<details>
<summary>3. "Compare the launch dates of DART and Stardust." Which way of forming steps fits best?</summary>

Decompose first. The two dates are independent, so both searches can be planned at the
start and run in parallel.
</details>

<details>
<summary>4. The step limit is reached and one fact is still missing. What should the system return?</summary>

A partial solution that says what was found and what is missing.
</details>

<details>
<summary>5. Is notebook 05 a complete version of the paper's method?</summary>

No. It has no multi-step route, and it sorts questions by type rather than complexity.
</details>

<details>
<summary>6. A user asks "When did the capsule land?" Should this go to multi-step?</summary>

No. It is unclear, not complex. Ask which capsule they mean, then one search is enough.
</details>

<details>
<summary>7. What is the difference between a classifier and a router?</summary>

The classifier predicts a label. The router decides what to do with it, such as asking an
LLM when the classifier is unsure.
</details>

<details>
<summary>8. Your classifier separates topics well but mixes up B and C. What should you add first?</summary>

More training pairs of B and C questions about the same topic, so that topic alone cannot
give away the label.
</details>
