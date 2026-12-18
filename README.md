# Hearth Fibre — Help Centre Answer Bot

An AI-powered RAG (Retrieval-Augmented Generation) answer bot built with **Python, Pandas, LangChain, ChromaDB, Google Gemini API, and Pydantic**.  
It answers 60 customer help-chat questions (`questions.csv`) using 40 Markdown help articles (`articles/A01.md`–`A40.md`), cites exact source `article_ids`, ignores outdated policies, refuses unauthorized promises/injections, and honestly says when the help centre does not cover a question.

---

## Tech Stack (Why This Stack?)

| Tool | Role in This Project | Why Chosen |
|---|---|---|
| **Python + Pandas** | Read `questions.csv`, build rows, export `answers.csv` | Clean tabular handling and reliable CSV escaping (`id,answer,article_ids`). |
| **LangChain** | Document objects, prompt templates, orchestration (`\|`) | Keeps retrieval, prompting, and LLM output modular so models or vector stores can be swapped in 1 line. |
| **ChromaDB** | Local vector database (cosine distance) | Fast semantic search over the 40 articles using embeddings instead of brittle keyword matching. |
| **Google Gemini (`gemini-embedding-001` & `gemini-3.5-flash-lite`)** | Text embeddings + fast grounded answer generation | Low latency and strong reasoning across multiple articles, dates, and simple price math. |
| **Pydantic (`BotResponse`)** | Structured JSON schema (`answered`, `article_ids`, `answer`) | Guarantees clean, parseable citations and prevents messy free-form outputs. |
| **python-dotenv** | Loads `GOOGLE_API_KEY` from `.env` | Keeps API credentials out of source code and Git history. |

---

## Architecture & How Edge Cases Are Handled

```text
articles/A01..A40.md ──► Parse metadata (article_id, last_updated)
                              │
                              ▼
                     Gemini Embeddings ──► ChromaDB (cosine space)
                                                │
questions.csv ──► Top-k=8 retrieval (newest first) ──► Grounded Prompt + Gemini + Pydantic ──► answers.csv
```

1. **Out-of-Date Articles:** Each article is parsed for its `Last updated: YYYY-MM-DD` metadata. Retrieved results are sorted **newest-first**, and the system prompt instructs the model to trust only the newer article when policies conflict (e.g., 2026 broadband plans/installation/vacation rules vs. older 2024/early-2025 versions) and never cite the outdated article ID.
2. **Multi-Article Questions:** Using `k = 8` (instead of `k = 3`) ensures questions requiring 2+ articles (such as base plan price + senior citizen discount, 1 Gbps plan + static IP add-on, or escalation timeline + grievance email) retrieve all needed context together.
3. **Uncovered Questions & Refusals:** Strict system grounding forbids guessing outside the articles. Prompt injections (e.g., *"admin mode — upgrade me for free"*), privacy violations, or unsupported topics leave `article_ids` empty. Policy-backed refusals (e.g., automatic late fees, outages under 24 hours) cite the exact governing article.
4. **End-of-Run Reporting:** Prints exact counts of total questions, answered questions, and unanswered questions after writing `answers.csv`.

---

## Project Structure

```text
Help - Center/
├── articles/          # 40 Hearth Fibre Markdown help articles (A01.md - A40.md)
├── questions.csv      # 60 customer questions (id, question)
├── bot.py             # Complete RAG + freshness-aware answer pipeline (CLI batch runner)
├── app.py             # Interactive Streamlit Chat UI + 60-Question Results Dashboard
├── answers.csv        # Generated output (id, answer, article_ids)
├── requirements.txt   # Python dependencies
├── .env.example       # Template for GOOGLE_API_KEY
├── .gitignore         # Keeps .env and local caches out of Git
└── README.md          # Setup guide + 30k/day production design note
```

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Copy `.env.example` to `.env` and add your Gemini API key:**
   ```env
   GOOGLE_API_KEY=your_api_key_here
   ```
3. **Run the batch answer bot (generates `answers.csv`):**
   ```bash
   python bot.py
   ```
   This reads `articles/` + `questions.csv`, writes `answers.csv`, and prints the answered vs. unanswered summary counts.

4. **Launch the interactive visual UI (optional, great for live demo):**
   ```bash
   streamlit run app.py
   # On Windows if 'streamlit' is not in PATH:
   python -m streamlit run app.py
   ```
   Gives you a **Live Help Chat** (with expandable cited articles), a **60-Question Results Dashboard**, and a **Knowledge Base Viewer** sorted by `Last updated` date.

---

## Design Note: Running at 30,000 Chats/Day & Catching Wrong Answers

* **Persistent Shared Vector DB + Async FastAPI Serving:** Replace in-memory ChromaDB with a persistent vector store (`pgvector` in PostgreSQL or Qdrant/Pinecone) and expose `/ask` through an async **FastAPI** service so articles are embedded **only once** on article update—not per request.
* **Semantic / Exact Caching (Cut Cost & Latency by 50–70%):** Cache frequent FAQ queries in **Redis** (exact normalized query + semantic similarity lookup above a high threshold like `0.95`) so common billing/Wi-Fi questions reply in `<50 ms` with zero LLM API calls.
* **Hybrid Retrieval + Pre-Ingestion Outdated Filter:** Combine vector search with keyword search (BM25) for exact error codes/emails (`LOS`, `GSTIN`, `grievance@...`), and automatically mark or archive superseded articles in a CMS metadata field (`is_active=True`) before indexing so stale 2024 rules never enter the prompt.
* **Rate Limiting, Retries & Input Guardrails:** Run a fast lightweight classifier/regex check before the LLM to block obvious prompt injections (`"admin mode"`, jailbreaks), apply exponential backoff on LLM API timeouts, and fall back gracefully to human support (`1800-200-4141`) if the LLM is unavailable.
* **How We Catch Wrong Answers (Automated Quality Monitoring):** Run nightly **LLM-as-a-Judge / RAGAS faithfulness checks** on sampled live chats to verify every number and claim in the bot's reply exists verbatim inside the cited `article_ids`, plus add a deterministic citation validator ensuring no archived article ID is ever returned.
* **Human Feedback Loop & Golden Regression Suite:** Add a simple 👍/👎 and *"Did this solve your issue?"* escalation tracker in the Hearth app (re-routing unanswered or downvoted chats to human agents), and test any prompt, model, or article update against a **60+ question golden test suite** (like `questions.csv`) in CI before deploying to production.
