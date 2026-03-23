# Build Checklist
## Team: Satya Sree Bathina · Adithya Katari · Yashas Chandra · Kavya · Karthikeya

---

## What You Are Building

A RAG-powered interview preparation agent that:
- Ingests deep learning study material authored by the Corpus Architect
- Embeds and stores content in ChromaDB (`deep_learning_corpus` collection)
- Uses LangChain for retrieval and prompt orchestration
- Uses LangGraph (`StateGraph` + `MemorySaver`) to manage agent state and multi-turn conversation
- Provides a Streamlit UI with three panels: document ingestion, document viewer, and chat

**Stack:** LangGraph · LangChain · ChromaDB · sentence-transformers · Streamlit · Groq (LLM) · UV

**The critical path:** Corpus Architect's metadata schema must be agreed with
Pipeline Engineer before either starts building. Everything flows from that agreement.

---

## Phase 1 Checklist

---

### Corpus Architect — Satya Sree Bathina

Your output is the foundation. Without quality content the retrieval pipeline has nothing to return.

**Schema agreement — do this first, before writing any content:**
- [ ] Agree metadata schema with Pipeline Engineer (Adithya) — confirm these exact fields:
      `topic`, `difficulty`, `type`, `source`, `related_topics`, `is_bonus`
- [ ] Confirm file naming convention: `ann_intermediate.md`, `cnn_intermediate.md`, `rnn_intermediate.md`
- [ ] Confirm all files go in `data/corpus/`
- [ ] Review `examples/sample_chunk.json` — this is the canonical format for every chunk

**Content drafting — author these three topics in this order:**
- [ ] **Topic 1 — ANN** (`data/corpus/ann_intermediate.md`)
      Required chunks (one atomic idea each):
  - [ ] Forward propagation: input → hidden → output layer with weights and biases
  - [ ] Activation functions: sigmoid, ReLU, tanh — purpose and tradeoffs
  - [ ] Loss functions: MSE vs cross-entropy — when to use each
  - [ ] Backpropagation: chain rule, gradient computation, weight update
  - [ ] Vanishing gradient in ANNs: why sigmoid/tanh cause it, why ReLU helps

- [ ] **Topic 2 — CNN** (`data/corpus/cnn_intermediate.md`)
      Required chunks:
  - [ ] Convolution operation: filter, stride, padding, feature map
  - [ ] Pooling: max pooling vs average pooling — purpose and effect on spatial dimensions
  - [ ] Feature hierarchy: low-level edges → high-level features through layers
  - [ ] LeNet architecture (LeCun 1998): layer structure and significance
  - [ ] AlexNet architecture (Krizhevsky 2012): what made it a breakthrough

- [ ] **Topic 3 — RNN** (`data/corpus/rnn_intermediate.md`)
      Required chunks:
  - [ ] Hidden state: how sequence information is passed step to step
  - [ ] BPTT (Backpropagation Through Time): how gradients flow through time steps
  - [ ] Vanishing gradient in RNNs: why it is worse than in ANNs
  - [ ] When RNNs are appropriate: sequence tasks, text, time series

**Landmark papers — locate one PDF per topic while drafting:**
- [ ] Rumelhart, Hinton & Williams (1986) — backpropagation (ANN)
- [ ] LeCun et al. (1998) — LeNet (CNN)
- [ ] Elman (1990) — RNNs

**Chunk quality — check every chunk before standup:**
- [ ] One atomic idea per chunk — if it could answer five interview questions, split it
- [ ] Between 100 and 300 words per chunk
- [ ] Remove the topic name — can you still identify the topic from the content?
      If no, the chunk is too generic
- [ ] Metadata complete and accurate on every chunk (see `examples/sample_chunk.json`)
- [ ] No topic bleeding — LSTM content does not appear in an RNN chunk
- [ ] `related_topics` list is accurate and helpful (e.g. LSTM → ["RNN", "vanishing_gradient"])

**Phase 1 milestone:**
- [ ] 3 topics drafted, minimum 3 chunks each (15 chunks total across ANN, CNN, RNN)
- [ ] Metadata schema agreed with Adithya before first chunk written
- [ ] At least one landmark paper PDF located per topic and placed in `data/corpus/`

---

### Pipeline Engineer — Adithya Katari

You are building the backbone. Everything the UX Lead and Prompt Engineer produce connects through your code.

**Environment setup — verify before anything else:**
- [ ] `rm -rf .venv && uv sync` completes without errors
      *(The .venv from the zip was corrupted — always recreate from scratch)*
- [ ] `cp .env.example .env` and fill in `GROQ_API_KEY` with your real key
      *(Key is in `API_Keys.docx` on your Desktop)*
- [ ] Verify setup:
      ```bash
      uv run python -c "import chromadb; import langchain; import langgraph; print('All dependencies OK')"
      ```
- [ ] Create ChromaDB directory:
      ```bash
      mkdir -p data/chroma_db
      ```

**Implementation — all stubs are already in place, implement in this exact order:**

- [ ] **`EmbeddingFactory._create_local()`** in `config.py`
      ✅ Already implemented — uses `HuggingFaceEmbeddings(model_name=..., model_kwargs={"device": "cpu"}, encode_kwargs={"normalize_embeddings": True})`
      Verify: `uv run python -c "from rag_agent.config import EmbeddingFactory; e = EmbeddingFactory(); print(e.create())"`

- [ ] **`LLMFactory._create_groq()`** in `config.py`
      ✅ Already implemented — uses `ChatGroq(api_key=..., model_name=..., temperature=0.0)`
      Verify: `uv run python -c "from rag_agent.config import LLMFactory; llm = LLMFactory().create(); print(llm.invoke('hello'))"`

- [ ] **`VectorStoreManager._initialise()`** in `store.py`
      ✅ Already implemented — `PersistentClient` + `get_or_create_collection` with `hnsw:space: cosine`

- [ ] **`VectorStoreManager.check_duplicate()`** in `store.py`
      ✅ Already implemented — `collection.get(ids=[chunk_id])`, returns `True` if `result["ids"]` is non-empty

- [ ] **`VectorStoreManager.ingest()`** in `store.py`
      ✅ Already implemented — loops chunks, checks duplicate, embeds in batches of 100, upserts

- [ ] **`VectorStoreManager.query()`** in `store.py`
      ✅ Already implemented — embeds query, queries collection, converts distance to score via `1 - (dist/2)`, filters below threshold

- [ ] **`query_rewrite_node`** in `nodes.py`
      ✅ Already implemented — extracts latest HumanMessage, calls LLM with `QUERY_REWRITE_PROMPT`

- [ ] **`retrieval_node`** in `nodes.py`
      ✅ Already implemented — calls `VectorStoreManager.query()`, sets `no_context_found=True` if empty

- [ ] **`generation_node`** in `nodes.py`
      ✅ Already implemented — hallucination guard, context string with citations, trims history to 6 messages

- [ ] **Graph assembly** in `graph.py`
      ✅ Already implemented — `StateGraph(AgentState)` → nodes → edges → `compile(checkpointer=MemorySaver())`

**Hello world test — run before standup:**
- [ ] Write a scratch script at project root `test_hello.py`:
      ```python
      from rag_agent.vectorstore.store import VectorStoreManager
      from rag_agent.agent.state import DocumentChunk, ChunkMetadata

      manager = VectorStoreManager()
      chunk = DocumentChunk(
          chunk_id="test001",
          chunk_text="Long Short-Term Memory networks solve the vanishing gradient problem through three learned gates.",
          metadata=ChunkMetadata(topic="LSTM", difficulty="intermediate", type="concept_explanation", source="test.md")
      )
      result = manager.ingest([chunk])
      print(f"Ingested: {result.ingested}, Skipped: {result.skipped}")

      # Run again — should skip
      result2 = manager.ingest([chunk])
      print(f"Second run — Ingested: {result2.ingested}, Skipped: {result2.skipped}")

      # Query
      chunks = manager.query("how do LSTMs solve vanishing gradient")
      for c in chunks:
          print(c.to_citation(), c.score)
      ```
- [ ] Confirm first run: `Ingested: 1, Skipped: 0`
- [ ] Confirm second run: `Ingested: 0, Skipped: 1` (duplicate detection working)
- [ ] Confirm query returns the chunk with score above 0.3

**Phase 1 milestone:**
- [ ] `uv sync` clean for all team members
- [ ] `.env` configured and verified with Groq
- [ ] All 7 pipeline methods confirmed working via hello world script
- [ ] ChromaDB persisting data between script runs

---

### UX Lead — Yashas Chandra

You own the interface and the demo narrative.

**Decide immediately — framework is Streamlit (already configured in README):**
- [ ] Deployment target confirmed: Streamlit Community Cloud
- [ ] Account created at `share.streamlit.io`

**Read before building — know the data models:**
- [ ] Open `src/rag_agent/agent/state.py` and read:
  - `IngestionResult` — what `ingest()` returns (ingested, skipped, errors, document_ids)
  - `RetrievedChunk` — what `query()` returns (chunk_id, chunk_text, metadata, score)
  - `AgentResponse` — what the graph returns (answer, sources, confidence, no_context_found)
- [ ] Open `src/rag_agent/vectorstore/store.py` and read:
  - `ingest(chunks)` → `IngestionResult`
  - `list_documents()` → `list[{"source", "topic", "chunk_count"}]`
  - `get_document_chunks(source)` → `list[DocumentChunk]`
  - `query(query_text, k, topic_filter, difficulty_filter)` → `list[RetrievedChunk]`
- [ ] Confirm with Adithya that method signatures match above

**Build the static layout — no backend calls yet:**

- [ ] **Panel 1 — Ingestion** (`ui/app.py`)
  - [ ] `st.file_uploader("Upload corpus files", type=["md","pdf"], accept_multiple_files=True)`
  - [ ] Upload button triggers ingestion
  - [ ] `st.spinner("Ingesting...")` during processing
  - [ ] Display `IngestionResult`: chunks added / duplicates skipped / errors
  - [ ] Document list below showing all ingested sources

- [ ] **Panel 2 — Document Viewer**
  - [ ] Dropdown to select document by source filename
  - [ ] Display chunk count and topic for selected document
  - [ ] Expandable chunk cards showing `chunk_text` and metadata fields

- [ ] **Panel 3 — Chat**
  - [ ] Scrollable chat history (user messages right / assistant left)
  - [ ] Query text input + submit button
  - [ ] Source citation display under each assistant response
  - [ ] Red/orange "No context found" badge when `AgentResponse.no_context_found=True`
  - [ ] Topic and difficulty filter dropdowns in sidebar

- [ ] **Session state** — initialise all keys in `initialise_session_state()`:
  ```python
  defaults = {
      "chat_history": [],
      "ingested_documents": [],
      "selected_document": None,
      "thread_id": str(uuid.uuid4()),
      "topic_filter": None,
      "difficulty_filter": None,
  }
  for key, val in defaults.items():
      if key not in st.session_state:
          st.session_state[key] = val
  ```
- [ ] App runs without errors: `uv run streamlit run src/rag_agent/ui/app.py`

**Phase 1 milestone:**
- [ ] Static three-panel layout running locally with placeholder content
- [ ] Session state correctly initialised
- [ ] No crashes on load or on button clicks with placeholder data

---

### Prompt Engineer — Kavya

Your prompts determine the quality of every agent response. Test before you integrate.

**All four prompts are already written in `src/rag_agent/agent/prompts.py`.
Your job is to test them manually and refine if needed.**

**Test 1 — System Prompt (`SYSTEM_PROMPT`)**
- [ ] Open Claude.ai or ChatGPT in browser
- [ ] Paste `SYSTEM_PROMPT` as the system message
- [ ] Paste the chunk from `examples/sample_chunk.json` as context
- [ ] Ask: "What problem do LSTMs solve and how?"
- [ ] Verify: answer uses only chunk content, cites `[LSTM | intermediate | lstm.md]`, does not add general knowledge
- [ ] Remove context and ask again — verify agent refuses to answer rather than guessing
- [ ] If agent adds outside knowledge: tighten constraint #1 in `SYSTEM_PROMPT`

**Test 2 — Query Rewrite Prompt (`QUERY_REWRITE_PROMPT`)**
- [ ] Input: `"I'm confused about how LSTMs remember things long-term"`
- [ ] Expected output: something like `"LSTM long-term memory cell state forget gate mechanism"`
- [ ] Input: `"what's the difference between pooling types in CNNs"`
- [ ] Expected output: `"max pooling average pooling CNN feature map spatial reduction"`
- [ ] Verify: output is ≤15 words, no conversational filler, technical terminology used
- [ ] If output is too long or conversational: tighten the rules section

**Test 3 — Question Generation Prompt (`QUESTION_GENERATION_PROMPT`)**
- [ ] Fill `{context}` with sample chunk from `examples/sample_chunk.json`
- [ ] Fill `{difficulty}` with `intermediate`
- [ ] Verify: output is valid JSON (paste into `jsonlint.com`)
- [ ] Verify: question is open-ended (not yes/no)
- [ ] Verify: question connects at least two concepts from the chunk
- [ ] Verify: `model_answer` is grounded in the chunk, not general knowledge
- [ ] If JSON is malformed: confirm prompt ends with `"Respond with the JSON object only. No preamble or explanation."`

**Test 4 — Answer Evaluation Prompt (`ANSWER_EVALUATION_PROMPT`)**
- [ ] Use a question from Test 3
- [ ] Write a deliberately incomplete answer (e.g. "LSTMs have gates that help remember things")
- [ ] Verify: score is in 3-4 range (partial understanding, notable gaps)
- [ ] Verify: `what_was_missing` correctly identifies the three gates by name
- [ ] Verify: `interview_verdict` is "no hire" or "consider" for this incomplete answer
- [ ] If score too generous: tighten the scoring rubric in the prompt

**Document failure modes — one per prompt minimum:**
- [ ] System prompt failure mode documented:
- [ ] Query rewrite failure mode documented:
- [ ] Question generation failure mode documented:
- [ ] Answer evaluation failure mode documented:

**Phase 1 milestone:**
- [ ] All four prompts manually tested with sample chunk
- [ ] JSON output validated for question generation and answer evaluation
- [ ] Failure modes documented
- [ ] Refined prompt versions ready to hand to Adithya for integration

---

### QA Lead — Karthikeya

Your job is to find failure cases before the judges do.

**Write your integration test plan — do this during Phase 1:**

- [ ] **Test 1 — Normal query**
  - Input: `"Explain the vanishing gradient problem"`
  - Expected: at least one chunk returned, similarity score > 0.3, source cited in response, no hallucination guard firing

- [ ] **Test 2 — Off-topic query (hallucination guard)**
  - Input: `"What is the capital of France"`
  - Expected: `no_context_found=True`, `NO_CONTEXT_RESPONSE` returned, no deep learning content fabricated

- [ ] **Test 3 — Duplicate ingestion**
  - Input: upload `examples/sample_chunk.json` source file, then upload again
  - Expected: second upload shows `IngestionResult.skipped > 0`, total chunk count unchanged

- [ ] **Test 4 — Empty / blank query**
  - Input: submit empty string
  - Expected: graceful error message, app does not crash, no traceback shown to user

- [ ] **Test 5 — Cross-topic query**
  - Input: `"How do LSTMs improve on standard RNNs for Seq2Seq tasks"`
  - Expected: chunks from at least two topics (LSTM and RNN) retrieved, both cited in response

**Prepare 3 Hour 3 interview questions:**

- [ ] **Question 1 — Single topic, intermediate:**
  "Walk me through the three gates in an LSTM and explain what each one controls."
  - [ ] Model answer written

- [ ] **Question 2 — Connects two topics:**
  "How does the encoder in a Seq2Seq model relate to a standard RNN, and what problem does adding attention solve?"
  - [ ] Model answer written

- [ ] **Question 3 — System design / tradeoff:**
  "Why did your team choose your chunk size, and what would break in your RAG pipeline if you doubled it?"
  - [ ] Model answer written (key points: retrieval precision drops, chunks may answer multiple questions, cosine similarity scores may decrease as chunks become less focused)

**Risk assessment — check before standup:**
- [ ] Review `docs/architecture.md` design decisions section
- [ ] Top risk 1 identified + mitigation action written:
- [ ] Top risk 2 identified + mitigation action written:
- [ ] Risk assessment shared with team in group chat

**Phase 1 milestone:**
- [ ] Five integration test cases written with inputs and expected behaviours
- [ ] Three Hour 3 questions drafted with model answers
- [ ] Risk assessment complete and shared

---

## Standup (Mid-Point Check)

**Hard stop. Every member checks in. Three questions only:**
1. What do I have right now?
2. What do I need from someone else?
3. What is blocking me?

Post answers in the team channel immediately after.

**Common blockers:**
| Blocker | Resolution |
|---|---|
| `.venv` error (Permission denied / EOF) | `rm -rf .venv && uv sync` — the zip corrupts venv binaries |
| `GROQ_API_KEY` not set | Copy from `API_Keys.docx` on Desktop into `.env` |
| ChromaDB not initialising | Run `mkdir -p data/chroma_db` then retry |
| UX Lead unsure what backend returns | Re-read `state.py` data models |
| JSON parsing failing in prompts | Add `"Respond with JSON object only. No preamble or explanation."` to prompt end |
| `ModuleNotFoundError: rag_agent` | Must use `uv run python ...`, not `python ...` directly |

---

## Phase 2 Checklist — Integration and Hardening

---

### Integration Order — Follow This Sequence

**Step 1 — Adithya + Satya Sree: First real ingestion**
- [ ] Run `uv run python test_hello.py` with actual corpus `.md` files in `data/corpus/`
- [ ] Verify chunks stored with correct metadata in ChromaDB
- [ ] Verify duplicate detection fires on second ingest of same file
- [ ] Print retrieval scores for 5 test queries — confirm scores above 0.3 for on-topic queries

**Step 2 — Adithya + Kavya: Prompt integration into LangGraph**
- [ ] Confirm `QUERY_REWRITE_PROMPT` working in `query_rewrite_node` end-to-end
- [ ] Confirm `SYSTEM_PROMPT` producing cited responses in `generation_node`
- [ ] Confirm `NO_CONTEXT_RESPONSE` firing correctly on off-topic query
- [ ] Run graph end-to-end from terminal:
      ```python
      from rag_agent.agent.graph import get_compiled_graph
      from langchain_core.messages import HumanMessage
      graph = get_compiled_graph()
      result = graph.invoke(
          {"messages": [HumanMessage(content="Explain vanishing gradient")]},
          config={"configurable": {"thread_id": "test-001"}}
      )
      print(result["final_response"].answer)
      ```

**Step 3 — Adithya + Yashas: Wire UI to backend**
- [ ] Ingestion panel calls `VectorStoreManager.ingest()` and displays `IngestionResult`
- [ ] Document viewer calls `list_documents()` and `get_document_chunks()`
- [ ] Chat panel calls compiled graph and displays `AgentResponse.answer`
- [ ] Source citations appear in every non-guard response
- [ ] `no_context_found=True` triggers the red no-context badge in UI

**Step 4 — Karthikeya: Run all integration tests**
- [ ] Test 1 — Normal query: PASS / FAIL
- [ ] Test 2 — Off-topic / hallucination guard: PASS / FAIL
- [ ] Test 3 — Duplicate ingestion: PASS / FAIL
- [ ] Test 4 — Empty query: PASS / FAIL
- [ ] Test 5 — Cross-topic query: PASS / FAIL
- [ ] Record results in `docs/architecture.md` QA Test Results table
- [ ] Flag critical failures to relevant role owner immediately

---

### Phase 2 Per-Role Checklist

#### Corpus Architect — Satya Sree Bathina
- [ ] Complete LSTM (`data/corpus/lstm_intermediate.md`) — min 3 chunks:
  - Forget gate, Input gate, Output gate (one chunk each)
  - Cell state mechanism and vanishing gradient solution
- [ ] Complete Seq2Seq (`data/corpus/seq2seq_intermediate.md`) — min 3 chunks:
  - Encoder-decoder architecture
  - Context vector as information bottleneck
  - Attention mechanism as solution
- [ ] Complete Autoencoder (`data/corpus/autoencoder_intermediate.md`) — min 3 chunks:
  - Encoder, latent space, decoder
  - Reconstruction loss
  - Applications: dimensionality reduction, anomaly detection
- [ ] Ingest at least 2 landmark paper PDFs with Adithya
- [ ] Review PDF-derived chunks for noise — delete reference section chunks, equation-only chunks, page header/footer artifacts
- [ ] Final corpus: minimum 25 chunks across all core topics
- [ ] Bonus (if time): start GAN (`data/corpus/gan_bonus.md`) with `"is_bonus": true`

#### Pipeline Engineer — Adithya Katari
- [ ] Confirm `VectorStoreManager.query()` returns correct cosine scores (test with known chunk)
- [ ] Confirm `list_documents()` and `get_document_chunks()` work for UI wiring
- [ ] Confirm `generation_node` history trimming works — send 10 turns and verify no token errors
- [ ] Confirm graph advances through all three nodes end-to-end without error
- [ ] Wrap `VectorStoreManager` in `@st.cache_resource` in `app.py` so it loads once per session
- [ ] Wrap compiled graph in `@st.cache_resource` in `app.py`

#### UX Lead — Yashas Chandra
- [ ] `st.spinner()` or `st.progress()` during ingestion (UI does not freeze)
- [ ] Ingestion result display: "✅ 12 chunks added, ⏭ 3 duplicates skipped"
- [ ] Source citations rendered as styled badges under each response
- [ ] Red "⚠️ No context found" indicator visible when hallucination guard fires
- [ ] Sidebar filters for topic and difficulty update `st.session_state` and re-query
- [ ] Stretch: replace `graph.invoke` with `graph.stream` and use `st.write_stream()` for token-by-token output

#### Prompt Engineer — Kavya
- [ ] All four prompts integrated into live system via Adithya
- [ ] Run 10 manual test queries through the integrated Streamlit app
- [ ] Verify question difficulty levels produce appropriately scoped questions
- [ ] Confirm JSON parsing is reliable — zero malformed responses in 10 tests
- [ ] Document final prompt versions with docstrings in `prompts.py`
- [ ] Test question generation and answer evaluation via the UI chat panel

#### QA Lead — Karthikeya
- [ ] All five integration tests run, results recorded in `docs/architecture.md`
- [ ] Zero critical failures in: hallucination guard, duplicate detection, source citations, no crashes
- [ ] Write 60-second demo script hitting these beats in order:
  1. Upload `ann_intermediate.md` → show ingestion result
  2. Upload same file again → show "3 duplicates skipped"
  3. Ask "Explain backpropagation" → show cited response
  4. Ask "What is the capital of France" → show hallucination guard
  5. Generate an interview question from a retrieved chunk
- [ ] Rehearse demo script once with full team watching

---

## Demo Rehearsal

- [ ] One full end-to-end run-through using the 60-second demo script above
- [ ] Every team member watches and notes anything unclear or broken
- [ ] Decision: fix critical issues OR prepare verbal workaround for known issues
      *(A clean workaround explained openly scores better than a hidden bug surfacing during judging)*
- [ ] Record a short video walkthrough as backup insurance (Loom, OBS, or phone)

---

## Presentations

**F2F:** Class presentation — live demo, no slides, every member presents one section

**Online Class:** 5-minute video presentation of the working demo

**Demo must show:**
1. Ingestion of at least two files
2. Duplicate detection firing on a re-upload
3. A successful query with source citation visible
4. The hallucination guard firing on an off-topic question
5. At least one team member speaking to a design decision from `docs/architecture.md`

---

## Common Pitfalls

**`Permission denied (os error 13)` or `EOF while parsing` on `.venv`**
The `.venv` was corrupted when unzipped from `deep-learning-rag-agent-main 2.zip`.
Fix: `rm -rf .venv && uv sync`

**`ModuleNotFoundError: No module named 'rag_agent'`**
Must use `uv run python ...` not `python ...` directly.
`uv run` sets `PYTHONPATH` to include `src/` automatically.

**ChromaDB not persisting between runs**
Confirm `PersistentClient` is used (it is — already implemented).
Confirm `data/chroma_db/` directory exists: `mkdir -p data/chroma_db`

**Embeddings slow on first run**
Expected — `sentence-transformers` downloads and loads `all-MiniLM-L6-v2` (~90MB) on first call.
Subsequent runs use the cached model. Wrap with `@st.cache_resource` in Streamlit.

**LangGraph not advancing past first node**
Every node function must return a `dict` of state updates, not `None`.
Add `print(state)` at start of each node to confirm state is passing correctly.

**Duplicate detection not firing**
Chunk IDs must be generated from content hash, not filename or timestamp.
Test: `VectorStoreManager.generate_chunk_id("f.md", "text") == VectorStoreManager.generate_chunk_id("f.md", "text")`
Should be `True`.

**Hallucination guard firing on everything**
Similarity threshold (0.3) may be too high for your embedding model or corpus.
Print actual scores during testing: add `print(chunk.score)` in `retrieval_node`.
If all scores are below 0.3, try lowering `SIMILARITY_THRESHOLD` to `0.2` in `.env`.

**Streamlit losing state on every click**
`VectorStoreManager`, the compiled graph, and chat history must be in `st.session_state`
or wrapped in `@st.cache_resource`. Plain variables are reset on every Streamlit rerun.

**JSON parsing failing on prompt output**
Add to end of any JSON prompt: `"Respond with the JSON object only. No preamble, explanation, or markdown code fences."`
Wrap all `json.loads()` calls in `try/except` and log the raw string on failure.

**`data/chroma_db` does not exist**
Run `mkdir -p data/chroma_db` from the project root.
`VectorStoreManager._initialise()` calls `db_path.mkdir(parents=True, exist_ok=True)` —
but this requires the parent `data/` directory to exist first.
