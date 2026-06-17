# Tesla Model 3 RAG Assistant

A Retrieval-Augmented Generation (RAG) chatbot that answers passenger questions about the Tesla Model 3 by retrieving relevant sections from the official owner's manual and generating grounded answers with an LLM. Built as a learning project to understand the full RAG pipeline end-to-end — not just wiring a framework together, but debugging the failure modes that show up in practice.

## How it works

1. **Ingestion (`ingest.py`)** — Loads the Model 3 owner's manual PDF, strips front-matter (cover/table of contents), splits the remaining text into overlapping chunks, embeds each chunk locally using a sentence-transformers model, and stores the vectors in a persisted Chroma database.
2. **Retrieval + Generation (`chat.py`)** — Reconnects to the persisted vector store, embeds the user's question with the same embedding model, retrieves the top-k most relevant chunks, and passes them to an LLM (via Groq's API) inside a prompt template that constrains the model to answer only from the retrieved context.
3. **UI (`app.py`)** — Wraps the chat logic in a Gradio `ChatInterface` for a simple web-based chat experience.

## Tech stack

- **Orchestration:** LangChain
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`), run locally — free, no API calls needed
- **Vector store:** Chroma (local, persisted to disk)
- **LLM:** Groq API, `llama-3.3-70b-versatile` (free tier)
- **UI:** Gradio

## Setup

1. Clone the repo and create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate   # Windows
   source venv/bin/activate   # Mac/Linux
   ```
2. Install dependencies (PyTorch is installed separately to force the smaller CPU-only build):
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```
3. Get a free Groq API key from [console.groq.com](https://console.groq.com), then create a `.env` file in the project root:
   ```
   GROQ_API_KEY=your_key_here
   ```
4. Place a copy of the Tesla Model 3 owner's manual PDF in `data/model3_manual.pdf`. (Not included in this repo — it's copyrighted material; download your own copy from Tesla's official site.)
5. Run ingestion once to build the vector store:
   ```bash
   python ingest.py
   ```
6. Launch the chat UI:
   ```bash
   python app.py
   ```

## Design decisions and things I learned debugging this

- **Chunking strategy:** Started with `chunk_size=1000`, `chunk_overlap=150` using LangChain's `RecursiveCharacterTextSplitter`. This worked well for most narrative content but caused real failures on two question types: multi-step procedures (e.g. "how do I enable Autopark?") and numeric spec tables (e.g. towing capacity), where the answer-critical content got cut across a chunk boundary. Increasing `chunk_size` to 1500 fixed both cases by keeping these self-contained sections intact.
- **Duplicate ingestion bug:** Re-running `ingest.py` without clearing the old Chroma directory caused chunks to be appended rather than replaced, leading to retrieval returning duplicate results. Fixed by wiping `chroma_db/` at the start of every ingestion run.
- **Model capability ceiling:** With the correct chunk retrieved (containing the full multi-step Autopark procedure), `llama-3.1-8b-instant` still gave an incomplete answer — it echoed a prerequisite sentence instead of synthesizing the full numbered procedure, even with explicit prompt instructions telling it to read the entire procedure. Switching to `llama-3.3-70b-versatile` resolved this with no other changes, confirming the issue was model reasoning capability, not retrieval or prompting.
- **Source contradictions:** The manual itself contains conflicting statements about towing — one section gives specific towing capacities (1,650 lbs / 2,200 lbs), while another states the Model 3 "does not currently support towing." The assistant correctly surfaced both rather than silently picking one, which highlighted that a RAG system is only as consistent as its source document.

## Known limitations

- Free-tier Groq rate limits apply (fine for a demo, not for production traffic).
- Chunking is based on character count, not document structure — works well in practice but isn't guaranteed to respect section boundaries.
- No conversation memory yet — each question is answered independently.