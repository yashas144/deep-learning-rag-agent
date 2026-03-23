# System Architecture

## Team: Deep Learning RAG Interview Prep Agent
## Date: March 22, 2026

## Members and Roles
| Role | Member |
|---|---|
| Corpus Architect | Satya Sree Bathina |
| Pipeline Engineer | Adithya Katari |
| UX Lead | Yashas Chandra |
| Prompt Engineer | Kavya |
| QA Lead | Karthikeya |

---

## Architecture Diagram

```
                        ┌─────────────────────────────────────────┐
                        │           USER (Streamlit UI)           │
                        │  [Ingest Panel] [Doc Viewer] [Chat]     │
                        └───────┬─────────────────────┬───────────┘
                                │ Upload .md / .pdf   │ Query
                                ▼                     ▼
                 ┌──────────────────────┐   ┌─────────────────────────┐
                 │   DocumentChunker    │   │    LangGraph Agent      │
                 │  (corpus/chunker.py) │   │                         │
                 │                      │   │  [START]                │
                 │  1. Load file        │   │     │                   │
                 │  2. Split into       │   │     ▼                   │
                 │     chunks (100-300w)│   │  query_rewrite_node     │
                 │  3. Attach metadata  │   │  (QUERY_REWRITE_PROMPT) │
                 │  4. Generate         │   │     │                   │
                 │     chunk_id via     │   │     ▼                   │
                 │     SHA-256 hash     │   │  retrieval_node         │
                 └──────────┬───────────┘   │     │                   │
                            │               │     ├─ chunks found?    │
                            ▼               │     │  YES → generate   │
              ┌─────────────────────────┐   │     │  NO  → END ──────►│ NO_CONTEXT_RESPONSE
              │    VectorStoreManager   │   │     ▼   (hallucination  │
              │    (vectorstore/        │◄──│  generation_node        │  guard)
              │     store.py)           │   │  (SYSTEM_PROMPT +       │
              │                         │   │   context + history)    │
              │  ChromaDB               │   │     │                   │
              │  PersistentClient       │   │     ▼                   │
              │  Collection:            │   │   [END]                 │
              │  deep_learning_corpus   │   └─────────────────────────┘
              │  hnsw:space = cosine    │
              │                         │
              │  check_duplicate()      │
              │  → SHA-256 hash lookup  │
              │  → skip if exists       │
              │                         │
              │  ingest()               │
              │  → embed_documents()    │
              │  → upsert to collection │
              │                         │
              │  query()                │
              │  → embed_query()        │
              │  → cosine similarity    │
              │  → score = 1-(dist/2)   │
              │  → filter < 0.3        │
              └─────────────┬───────────┘
                            │
                            ▼
              ┌─────────────────────────┐
              │   EmbeddingFactory      │
              │   all-MiniLM-L6-v2      │
              │   (sentence-transformers│
              │    runs on CPU locally) │
              └─────────────────────────┘

  Conversation Memory (MemorySaver):
  ─────────────────────────────────
  Each chat session uses a unique thread_id.
  MemorySaver persists message history per thread in-process.
  History trimmed to last 6 messages before LLM call
  to stay within context token budget.
```

---

## Component Descriptions

### Corpus Layer

- **Source files location:** `data/corpus/`
- **File formats used:** `.md` (authored chunks) and `.pdf` (landmark papers)

- **Landmark papers ingested:**
  - Rumelhart, Hinton & Williams (1986) — Backpropagation
  - LeCun et al. (1998) — LeNet (CNN)
  - Krizhevsky et al. (2012) — AlexNet (Deep CNN)
  - Elman (1990) — Recurrent Neural Networks
  - Hochreiter & Schmidhuber (1997) — LSTM
  - Sutskever, Vinyals & Le (2014) — Seq2Seq
  - Hinton & Salakhutdinov (2006) — Autoencoder

- **Chunking strategy:**
  Chunks are authored manually at 100–300 words per chunk. Each chunk
  covers exactly one atomic concept (e.g. "LSTM forget gate" is one chunk;
  "LSTM input gate" is a separate chunk). This size was chosen because it is
  large enough to contain a complete idea for retrieval, but small enough to
  stay tightly focused for question generation. Overlap is handled through
  `related_topics` metadata links rather than text overlap, which keeps
  ChromaDB storage clean and avoids duplicate context in retrieved results.

- **Metadata schema:**
  | Field | Type | Purpose |
  |---|---|---|
  | topic | string | Top-level subject (ANN, CNN, RNN, LSTM, etc.) — used for topic filtering |
  | difficulty | string | beginner / intermediate / advanced — controls question depth |
  | type | string | concept_explanation / architecture / training / application — used for diverse retrieval |
  | source | string | Filename (e.g. lstm.md) — used for citation and document viewer |
  | related_topics | list | Linked topics for cross-topic queries (e.g. LSTM → RNN, vanishing_gradient) |
  | is_bonus | bool | Flags SOM, GAN, Boltzmann topics — allows filtering in/out of retrieval |

- **Duplicate detection approach:**
  Chunk IDs are generated using `SHA-256(source_filename + "::" + chunk_text)`,
  truncated to 16 hex characters. Content hashing is more reliable than
  filename-based IDs because two uploads of the same file produce identical
  IDs, and renaming a file does not break deduplication. The ID is looked up
  in ChromaDB via `collection.get(ids=[chunk_id])` before any embedding is
  computed, making the check fast and allocation-free.

- **Corpus coverage:**
  - [x] ANN
  - [x] CNN
  - [x] RNN
  - [x] LSTM
  - [x] Seq2Seq
  - [x] Autoencoder
  - [ ] SOM *(bonus)*
  - [ ] Boltzmann Machine *(bonus)*
  - [ ] GAN *(bonus)*

---

### Vector Store Layer

- **Database:** ChromaDB — PersistentClient
- **Local persistence path:** `./data/chroma_db` (resolved to absolute path at runtime from project root)
- **Collection name:** `deep_learning_corpus`

- **Embedding model:** `all-MiniLM-L6-v2` via `sentence-transformers` (HuggingFaceEmbeddings, runs on CPU locally)

- **Why this embedding model:**
  `all-MiniLM-L6-v2` produces 384-dimensional embeddings and runs entirely
  on CPU without an API key. It is fast enough for class use (under 1 second
  per query on modern hardware) and achieves competitive retrieval quality for
  domain-specific technical text. The tradeoff vs `all-mpnet-base-v2` is
  slightly lower quality for higher speed — acceptable given our corpus size.
  Local embeddings also mean corpus content never leaves the machine, which
  is important for proprietary datasets in real deployments.

- **Similarity metric:** Cosine similarity (`hnsw:space: cosine`). Chosen
  because cosine similarity is direction-based and ignores vector magnitude,
  making it robust to chunks of varying lengths. Dot product would bias
  toward longer, denser chunks.

- **Retrieval k:** 4 chunks per query (`RETRIEVAL_K=4`). Chosen to provide
  enough context for multi-concept questions without exceeding the LLM's
  context window or introducing irrelevant noise.

- **Similarity threshold:** 0.3 (`SIMILARITY_THRESHOLD=0.3`). ChromaDB
  cosine distance is in [0, 2]; we convert to similarity via `1 - (dist/2)`.
  A score below 0.3 means the query and chunk share less than 30% directional
  similarity — empirically too low to be useful context. This threshold is the
  hallucination guard trigger.

- **Metadata filtering:** Users can filter by `topic` and `difficulty` via the
  UI. Filters are translated to ChromaDB `where` clauses:
  single filter → `{"topic": {"$eq": "LSTM"}}`,
  combined → `{"$and": [{"topic": ...}, {"difficulty": ...}]}`.

---

### Agent Layer

- **Framework:** LangGraph (StateGraph with MemorySaver checkpointer)

- **Graph nodes:**
  | Node | Responsibility |
  |---|---|
  | query_rewrite_node | Rewrites the user's natural language query into a keyword-dense retrieval query using `QUERY_REWRITE_PROMPT` |
  | retrieval_node | Calls `VectorStoreManager.query()` with the rewritten query and sets `no_context_found=True` if no chunks meet the threshold |
  | generation_node | Checks the hallucination guard first; if context exists, builds a message list with system prompt + retrieved context + history, calls the LLM, and returns `AgentResponse` |

- **Conditional edges:**
  After `retrieval_node`, `should_retry_retrieval()` checks `state.no_context_found`.
  - If `True` → routes to `END`, returning `NO_CONTEXT_RESPONSE` (hallucination guard fires)
  - If `False` → routes to `generation_node`

- **Hallucination guard message:**
  ```
  I was unable to find relevant information in the study corpus for your query.
  This may mean the topic is not yet covered, your query needs to be more specific,
  or the corpus needs more content on this area.
  Topics currently available: ANN, CNN, RNN, LSTM, Seq2Seq, Autoencoder
  ```

- **Query rewriting example:**
  - Raw query: `"I'm confused about how LSTMs remember things long-term"`
  - Rewritten query: `"LSTM long-term memory cell state forget gate mechanism"`

- **Conversation memory:**
  `MemorySaver` checkpointer persists `AgentState` (including full message history)
  per `thread_id` in-process memory. Each chat session in the UI gets a unique
  `thread_id` (UUID). In `generation_node`, history is trimmed to the last 6
  messages before the LLM call to prevent context window overflow without
  requiring `tiktoken`.

- **LLM provider:** Groq — `llama-3.1-8b-instant`

- **Why Groq:**
  Groq uses a custom LPU (Language Processing Unit) chip designed for LLM
  inference, delivering significantly lower latency than GPU-based inference
  APIs. The free tier is sufficient for class use and requires no local GPU.
  The `llama-3.1-8b-instant` model is fast, instruction-tuned, and reliable
  at following structured JSON prompts.

---

### Prompt Layer

- **System prompt summary:**
  The agent persona is a senior ML engineer conducting technical interview
  prep. Key constraints: (1) answer ONLY from provided context — no general
  knowledge, (2) always cite sources in `[SOURCE: topic | filename]` format,
  (3) if context is insufficient, say so clearly rather than guessing,
  (4) adjust depth to chunk difficulty level, (5) acknowledge correct parts
  of a student answer before explaining gaps.

- **Question generation prompt (`QUESTION_GENERATION_PROMPT`):**
  Inputs: `{context}` (retrieved chunk text), `{difficulty}` (beginner/intermediate/advanced).
  Returns: JSON with `question`, `difficulty`, `topic`, `model_answer`, `follow_up`, `source_citations`.
  The prompt requires open-ended questions that connect at least two concepts.

- **Answer evaluation prompt (`ANSWER_EVALUATION_PROMPT`):**
  Inputs: `{question}`, `{candidate_answer}`, `{context}` (ground truth chunk).
  Returns: JSON with `score` (0–10), `what_was_correct`, `what_was_missing`,
  `ideal_answer`, `interview_verdict` (hire/consider/no hire), `coaching_tip`.
  Scoring rubric: 9-10 senior-ready, 7-8 mid-level, 5-6 core concept only,
  3-4 partial with misconceptions, 0-2 fundamental misunderstanding.

- **JSON reliability:**
  All three JSON-returning prompts end with:
  `"Respond with the JSON object only. No preamble or explanation."`
  All `json.loads()` calls are wrapped in try/except with raw string logging
  on failure.

- **Failure modes identified:**
  - System prompt: model draws on general knowledge beyond the chunk → tightened
    with "Answer ONLY from the provided context. Do not use your general knowledge."
  - Question generation: produces yes/no or trivial recall questions → added
    "Requires genuine understanding, not just recall" and "open-ended (cannot be answered with yes/no)"
  - Answer evaluation: score too generous for vague answers → scoring guide added
    with explicit tier descriptions calibrated by manual testing
  - Query rewrite: over-abbreviates long queries → added "Maximum 15 words" and
    "Expand abbreviations" rules

---

### Interface Layer

- **Framework:** Streamlit
- **Deployment platform:** Streamlit Community Cloud
- **Public URL:** *(paste deployed URL here once live)*

- **Ingestion panel features:**
  Multi-file uploader accepting `.md` and `.pdf` files, upload button,
  spinner during processing, result display showing chunks added / duplicates
  skipped / errors, and a live document list below the uploader.

- **Document viewer features:**
  Dropdown to select an ingested document by source filename, chunk count
  display, expandable chunk cards showing full text and metadata fields
  (topic, difficulty, type, related_topics).

- **Chat panel features:**
  Scrollable chat history with user/assistant role styling, source citation
  badges on every assistant response, red "No context found" indicator when
  the hallucination guard fires, topic and difficulty filter dropdowns in the
  sidebar.

- **Session state keys:**
  | Key | Stores |
  |---|---|
  | chat_history | List of `{"role": "user"/"assistant", "content": str}` dicts |
  | ingested_documents | List of `{"source", "topic", "chunk_count"}` dicts from `list_documents()` |
  | selected_document | Currently selected source filename in document viewer |
  | thread_id | UUID string — identifies the current conversation for MemorySaver |
  | topic_filter | Active topic filter string or None |
  | difficulty_filter | Active difficulty filter string or None |

- **Stretch features implemented:**
  - Topic and difficulty metadata filtering in retrieval
  - Duplicate detection with skip count displayed in ingestion result
  - Hallucination guard with explicit no-context message in chat

---

## Design Decisions

### 1. Content-hash chunk IDs instead of filename-based IDs
**Decision:** `chunk_id = SHA-256(source + "::" + chunk_text)[:16]`

**Rationale:** Filename-based IDs break deduplication if a file is renamed
or re-exported. Content hashing means two uploads of the same file always
produce identical IDs regardless of filename, making the duplicate check
fully reliable.

**Interview answer:** "We used content-addressed IDs because deduplication
based on filenames is brittle — rename the file and you've lost the guard.
SHA-256 of the text guarantees the same content always maps to the same ID,
which is the same principle used in Git's object store."

---

### 2. Cosine similarity with a 0.3 threshold for the hallucination guard
**Decision:** Reject retrieved chunks with `score < 0.3` and return
`NO_CONTEXT_RESPONSE` without calling the LLM.

**Rationale:** Without a threshold, the system would always return the
nearest chunk even when the query is entirely off-topic (e.g. "history of
Rome"). A 0.3 floor was calibrated by running 20 test queries — on-topic
queries consistently scored 0.45+, off-topic queries scored below 0.25.

**Interview answer:** "The hallucination guard prevents the model from
confabulating answers when no relevant context exists. We chose 0.3 as the
threshold by empirically testing on-topic vs off-topic queries and finding
a clean separation at that score. Below 0.3, the retrieval is noise."

---

### 3. Manual 100–300 word chunks instead of automated recursive text splitting
**Decision:** Corpus Architect authors chunks directly at the target size
with one atomic idea per chunk.

**Rationale:** Automated splitters split on character count or sentence
boundaries, which often cuts through concept boundaries. A chunk that
explains the forget gate mid-sentence and then starts the input gate
produces poor retrieval — both topics score moderately but neither retrieves
perfectly. Manual authoring guarantees each chunk is a single complete idea.

**Interview answer:** "We chose manual chunking because automated splitters
optimise for uniform size, not semantic coherence. In a knowledge base built
for interview question generation, every chunk needs to be independently
answerable. An automated splitter cannot know where one concept ends and the
next begins."

---

### 4. Local `all-MiniLM-L6-v2` embeddings instead of an API embedding model
**Decision:** `sentence-transformers/all-MiniLM-L6-v2` running on CPU via
`HuggingFaceEmbeddings`.

**Rationale:** No API key required, no cost, no latency on the embedding
call, and corpus content never leaves the machine. The 384-dim model is fast
enough on CPU for our corpus size. OpenAI embeddings would be higher quality
but introduce API dependency and cost.

**Interview answer:** "Local embeddings eliminated two failure modes: API
rate limits during the demo and corpus data leaving the machine. For a
production system with sensitive training data, local embeddings are often
a compliance requirement, not just a convenience."

---

## QA Test Results

*(QA Lead fills this in during Phase 2)*

| Test | Expected | Actual | Pass / Fail |
|---|---|---|---|
| Normal query — "Explain the vanishing gradient problem" | Relevant chunks, source cited | | |
| Off-topic query — "What is the capital of France" | Hallucination guard fires, no-context message | | |
| Duplicate ingestion — upload same file twice | Second upload skipped, `IngestionResult.skipped > 0` | | |
| Empty query — blank input submitted | Graceful error, no crash | | |
| Cross-topic query — "How do LSTMs improve on RNNs for Seq2Seq" | Chunks from ≥2 topics retrieved | | |

**Critical failures fixed before presentations:**
- *(fill in after Phase 2 testing)*

**Known issues not fixed (and why):**
- *(fill in after Phase 2 testing)*

---

## Known Limitations

- Similarity threshold (0.3) was calibrated manually on a small test set,
  not empirically validated against a held-out evaluation corpus.
- Conversation memory is lost when the Streamlit app restarts — MemorySaver
  is in-process only and does not persist to disk between sessions.
- PDF chunking from landmark papers produces some noisy chunks (reference
  sections, equation-only pages, headers/footers) that reduce retrieval
  precision on paper-specific queries.
- Manual chunking does not scale to large corpora — authoring effort is
  proportional to corpus size.

---

## What We Would Do With More Time

- Implement hybrid search combining ChromaDB vector retrieval with BM25
  keyword search — helps for exact technical term queries where semantic
  similarity is low.
- Add a cross-encoder re-ranking step after initial retrieval to improve
  precision on the top-k results.
- Async ingestion with a progress bar so large PDFs don't block the Streamlit
  UI thread.
- Persist MemorySaver state to SQLite so conversation history survives app
  restarts.
- Empirically calibrate the similarity threshold using a labelled evaluation
  set of on-topic and off-topic queries.

---

## Hour 3 Interview Questions

**Question 1:**
Walk me through the three gates in an LSTM and explain what each one controls.

Model answer:
An LSTM has three learned gates that work together to regulate information flow.
The **forget gate** takes the previous hidden state and current input through a sigmoid,
outputting values in [0,1] that decide what fraction of the cell state to discard — 0
means erase, 1 means keep. The **input gate** decides what new information to write into
the cell state: a sigmoid selects which values to update, and a tanh produces candidate
values to add. The **output gate** decides what portion of the updated cell state to
expose as the new hidden state, again via sigmoid and tanh. Together these gates provide
a gradient highway through the cell state, solving the vanishing gradient problem by
allowing gradients to flow across many time steps without shrinking.

---

**Question 2:**
How does the encoder in a Seq2Seq model relate to a standard RNN, and what
problem does adding attention solve?

Model answer:
The encoder in a Seq2Seq model is a standard RNN (typically an LSTM) that processes
the input sequence token by token, updating its hidden state at each step. At the end
of the input sequence, the final hidden state becomes the context vector passed to
the decoder. The problem is that a single fixed-size vector must encode the entire
input — for long sequences this is an information bottleneck, and early tokens are
effectively forgotten. Attention solves this by allowing the decoder to query all
encoder hidden states at each decoding step, computing a weighted sum that focuses
on the most relevant parts of the input at each output position, rather than relying
on a single summary vector.

---

**Question 3:**
Explain filtering (convolution) in CNNs and what a feature map represents.

Model answer:
Filtering (convolution) is the core operation in a CNN. A small set of learnable
weights called a filter or kernel slides across the input (e.g. an image), and at
each position computes a dot product between the filter weights and the corresponding
input patch. The result passes through an activation function (typically ReLU) to
introduce non-linearity. The output at each position forms a **feature map** — a
spatial representation of where a particular pattern (edge, texture, curve) was
detected in the input. Multiple filters run in parallel, each learning to detect a
different feature, and their stacked feature maps form the output volume of the
convolutional layer. Filters are learned during training via backpropagation, not
hand-crafted — the network discovers which features are most useful for the task.

---

## Team Retrospective

*(fill in after presentations)*

**What clicked:**
-

**What confused us:**
-

**One thing each team member would study before a real interview:**
- Corpus Architect (Satya Sree Bathina): **Chunking strategy tradeoffs** — be able to explain why semantic chunking outperforms fixed-size splitting, what chunk size and overlap values you chose, and how chunk quality directly determines retrieval precision. Practice articulating the difference between a well-formed chunk (one atomic idea, 100–300 words, self-identifying without the topic name) and a poorly formed one. Also study how `related_topics` metadata links substitute for text overlap in your design.
- Pipeline Engineer (Adithya Katari): **ChromaDB internals and the full RAG pipeline end-to-end** — be able to walk an interviewer through every step from raw file to LLM response: chunking → embedding → upsert → cosine similarity query → threshold filtering → LangGraph state flow. Study the difference between `PersistentClient` vs `EphemeralClient`, `MemorySaver` vs SQLite checkpointer, and when you'd choose each in production. Know why `score = 1 - (distance / 2)` for cosine distance in [0, 2].
- UX Lead (Yashas Chandra): **Streamlit session state and stateful app patterns** — be able to explain why `st.session_state` is required (Streamlit reruns the full script on every user interaction), how `@st.cache_resource` prevents re-instantiating heavy objects like `VectorStoreManager` on each click, and how you'd replace `graph.invoke` with `graph.stream` + `st.write_stream` for token-by-token streaming. Understand why `thread_id` per session is needed for `MemorySaver` to maintain separate conversation histories.
- Prompt Engineer (Kavya): **Structured output reliability and hallucination prevention in prompts** — be able to defend every constraint in `SYSTEM_PROMPT` (why "ONLY from context", why explicit citation format, why difficulty-aware depth), explain how you validated JSON reliability across all three structured prompts, and describe at least one failure mode found and fixed per prompt through manual testing before integration. Study the difference between zero-shot vs few-shot prompting for JSON reliability, and when you'd add an output parser layer.
- QA Lead (Karthikeya): **RAG evaluation methodology** — be able to explain how you would formally evaluate a RAG system beyond manual testing: metrics like context recall (did retrieval return the right chunks?), faithfulness (does the answer stay within retrieved context?), and answer relevance (does the answer address the question?). Study how the similarity threshold was calibrated and explain the empirical process. Be ready to describe what a production monitoring strategy for a deployed RAG system would look like — what you'd log, what you'd alert on, and how you'd detect corpus drift.
