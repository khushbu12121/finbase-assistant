# FinBase support assistant

A customer support assistant that answers questions from six FinBase policy PDFs. It retrieves the relevant policy text first, answers only from that text, and shows the exact passage behind every answer. When the documents do not contain the answer, it says so.

**Live app:** https://finbase-assistant.onrender.com (free server: the first load after a break can take a minute) | **Video:** **Video:** https://www.loom.com/share/f86366cb13664f288acb75d96ba48acb | **API docs:** `/docs` on the live app

## Architecture

```mermaid
flowchart LR
  subgraph Build[When the index is built]
    P[6 PDFs] --> X[Clean and parse<br/>pdfplumber] --> C[Structural chunks<br/>de-duplicated] --> E[MiniLM embeddings] --> V[(Chroma)]
    C --> B[(BM25)]
  end
  subgraph Ask[For each question]
    Q[Question + history] --> W[Rewrite follow-up] --> R[Hybrid search<br/>rank fusion]
    R --> G{Similar enough?}
    G -- no --> N[Not found]
    G -- yes --> L[Gemini<br/>JSON answer] --> K[Check citations<br/>and numbers] --> A[Answer + sources]
    K -- failed once --> L
  end
  V --> R
  B --> R
```

FastAPI serves both the API and the React interface, so there is one deployment and no CORS setup.

| Part | Choice | Why |
|---|---|---|
| PDF parsing | pdfplumber | Gives font sizes and table cells, which the chunking depends on |
| Embeddings | all-MiniLM-L6-v2 on ONNX Runtime | Free, runs on a small CPU server, no PyTorch |
| Vector store | Chroma, cosine, on disk | Persistent and simple; the corpus is only 126 chunks |
| Keyword search | BM25, about 30 lines | Exact terms such as `U69`, `Form 15G` or `Luxe` |
| LLM | Gemini Flash with a Flash-Lite fallback | Structured JSON output, understands Hindi, has a free tier |
| Interface | React + Vite | Source panel marks the figures used in the answer |

## What the PDFs needed

Reading the PDFs before writing the pipeline changed its design.

| Finding | What the parser does |
|---|---|
| The rupee sign is drawn in a dingbat font and extracts as `n` or `■` | Restores `₹` by checking the font |
| Each document repeats the same 10 FAQs 10 times with new case numbers | Keeps 60 unique FAQs out of 600 |
| Most "Standards 4" to "Standards 20" sections are one template | Keeps one chunk and records the other section numbers |
| Fees and rates are in tables, some split across pages | Joins the parts; writes each row as `column: value` |
| Some amounts are cut off in the PDF, such as `₹5,00,0` | Marks them unclear, and the assistant does not guess them |
| The table of contents does not match the real headings | Skips it |

Result: 844 blocks become **126 unique chunks**. Without this, near-identical copies fill the top results.

De-duplication masks only a section's own number, not every digit. Two rules that differ by an amount therefore stay separate.

**Contradictions in the source documents.** The assistant is told to report both sides when it retrieves both.

- The loan FAQ places foreclosure rules in Section 4.2, but they are in Section 6.2. The app cites the section where the text really is.
- Compensation for a delayed refund starts after T+2 in Payments Section 2, but after T+5 for merchant payments in Section 21.
- Loan e-mandate and stamp charges are ₹150 to ₹400 in Section 4.2 and ₹150 to ₹350 in Section 21.

## How it works

**Chunking.** One chunk per subsection, table or FAQ, up to 900 characters because MiniLM reads at most 256 tokens. Bullets and table rows are never cut, so a fee stays with its condition. The document and section title are embedded with the text.

**Retrieval.** Vector search and BM25 each return 20 candidates. Reciprocal rank fusion combines them by rank, so the two score scales do not need tuning. The best 6 go to the LLM.

**Follow-ups.** With conversation history, the LLM first rewrites the message as a standalone question. A first message with weak similarity, often Hinglish, is also rewritten once in English and searched again.

**Preventing hallucinations.**
1. Below a minimum similarity, the LLM is not called at all.
2. The LLM returns JSON with a status, the answer and the passage numbers it used.
3. Citations are checked against the retrieved passages. An answer with no valid source is not shown.
4. Every number in the answer must appear in the passages or the question, or follow from the customer's own figures by working shown in the answer, which the code recalculates. If not, the answer is sent back once; if it still fails, the interface shows a warning.
5. Text inside the question and the passages is treated as data, not as instructions.

If Gemini is unavailable, the client tries each model again. If that fails, the app says so and lists the closest passages to read. It does not present one as the answer, because nothing has checked that it fits the question.

## Evaluation

`backend/eval/questions.json` has 50 questions written for this project: direct, numerical, conditional, comparison, multi-condition, cross-document, paraphrased, follow-up, 8 that the documents cannot answer, and 10 held out. Relevance is judged by evidence text instead of chunk ids, so different chunking strategies can be compared fairly.

The results below are written by the evaluation script.

### Retrieval

<!-- retrieval:start -->
_Measured on 2026-12-25._

37 answerable questions, k = 6, embedding = `minilm`. Fixed-size chunking gives 847 chunks, the structural parser 126.

| Chunking | Search | Recall@6 | MRR | Precision@6 |
|---|---|---|---|---|
| Fixed 700 characters | keyword | 71.6% | 0.577 | 39.6% |
| Fixed 700 characters | dense | 70.3% | 0.565 | 38.3% |
| Fixed 700 characters | hybrid | 75.7% | 0.610 | 39.6% |
| Structural, de-duplicated | keyword | 93.2% | 0.752 | 26.1% |
| Structural, de-duplicated | dense | 97.3% | 0.772 | 25.7% |
| Structural, de-duplicated | hybrid | 100.0% | 0.833 | 27.9% |

Precision is not comparable between the two chunkings: with fixed windows, repeated copies of one FAQ each count as a relevant result.

Best cosine similarity per question, used to choose the thresholds:

- Answerable: lowest 0.31, median 0.55, highest 0.73
- Unanswerable: lowest 0.43, median 0.53, highest 0.66
<!-- retrieval:end -->

### Answers

<!-- answers:start -->
_Measured on 2026-12-25._

| Metric | Result | How it is measured |
|---|---|---|
| Answer correctness | 94.9% | every expected fact is in the answer (39 questions) |
| Citation accuracy | 100.0% | a cited passage contains the reference evidence |
| Groundedness | 100.0% | claims supported by the cited passages, LLM judge (110 claims) |
| Numbers verified | 100.0% | in the cited passages, or recalculated from the customer's own figures |
| Correct refusals | 100.0% | unanswerable questions refused (11 questions) |
| Hallucination rate | 0.0% | unanswerable questions that got an answer |
| Wrong refusals | 2.6% | answerable questions refused |
| Median response time | 2.8 s | |

| Question type | Correct |
|---|---|
| direct | 6/6 |
| numerical | 6/6 |
| conditional | 6/6 |
| comparison | 3/3 |
| multi condition | 4/4 |
| cross document | 2/3 |
| paraphrase | 2/2 |
| follow up | 2/2 |
| unanswerable | 8/8 |
| held out | 9/10 |

Questions it got wrong:

- What income is needed for a personal loan, and does minimum KYC allow me to take one? (partial)
- I have not used my account for two years. How do I start using it again? (not_found)
<!-- answers:end -->

### What the runs changed

Every answer was read after each run, not only the score.

| Run | Finding | Change |
|---|---|---|
| 1 | A correct answer was marked wrong: the check expected `3.5` and rejected `3.50%` | Fixed the check |
| 1 | A weak answer was marked correct: for a 57-year-old asking about a five-year loan, it quoted the age limit but did not say no | Stricter check; the prompt asks for rules to be applied to the customer's details |
| 2 | The number check rejected a correct calculation (3% of ₹2,00,000), so the second draft left the result out | Code now recalculates shown working instead of rejecting it |
| 1, 2 | Asked for the best mutual fund, it replied with a loosely related statement instead of refusing | Clearer definition of `not_found` |
| 2 | Asked about an account for a child, it described adult accounts | Clearer definition of `partial` |
| 3 | Gemini was unavailable for one held-out question, and the app said "not found" although the policy has the answer | An outage is now always reported as an outage |
| 3 | It said the documents do not state whether minimum KYC allows a loan, although one passage says full KYC unlocks loans | Not fixed |

The prompt was changed after seeing the first 40 questions. Ten `held out` questions were therefore added after the last change, and their score is listed separately. The results above are from run 3, before the outage fix. LLM output varies between runs, so a difference of one or two questions is not meaningful.

Similarity alone cannot detect unanswerable questions: in the first run they reached 0.66, while some answerable ones were as low as 0.31. The minimum similarity therefore only blocks clearly unrelated input, and refusing is left to the LLM and the checks after it.

## Run it locally

Needs Python 3.12 or 3.13 and Node 22.

```bash
cp .env.example .env            # Windows: copy .env.example .env
# put your Gemini key in .env

cd frontend
npm install
npm run build
cd ../backend
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m app.ingest            # downloads the 80 MB model once, builds the index
uvicorn app.main:app --port 8000
```

Open http://localhost:8000. While changing the interface, run `npm run dev` in `frontend` as well.

```bash
pytest                               # tests, no key or model needed
python -m eval.run --retrieval-only  # retrieval metrics, no key needed
python -m eval.run                   # all metrics, updates this README
```

With Docker: `docker build -t finbase . && docker run -p 8000:8000 --env-file .env finbase`

## Environment variables

| Name | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | empty | Key from Google AI Studio. Without it the app shows policy passages only |
| `GEMINI_MODELS` | `gemini-3.6-flash,gemini-3.5-flash-lite` | Models, tried in order |
| `TOP_K` | `6` | Passages given to the LLM |
| `MIN_SIMILARITY` | `0.20` | Below this the app answers "not found" |
| `WEAK_SIMILARITY` | `0.45` | Below this the question is rewritten and searched again |
| `REQUESTS_PER_MINUTE` | `15` | Limit per visitor |

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | Ask a question |
| `GET /api/documents` | Documents in the knowledge base |
| `GET /api/health` | Status and number of chunks |
| `GET /docs` | Interactive documentation |

```json
POST /api/chat
{
  "message": "And after 24 months?",
  "history": [
    {"role": "user", "text": "What is the loan foreclosure charge?"},
    {"role": "assistant", "text": "It is 3% of the outstanding principal before 24 months."}
  ]
}
```

The response contains `status` (`answered`, `partial`, `not_found`, `greeting`, `unavailable`), `answer`, `sources` (document, section, page, excerpt), `search_question`, `similarity`, `unverified_numbers` and `timings_ms`. The server stores no conversations; the browser sends the recent history.

## Deploy

The repository has a `Dockerfile` and a `render.yaml`. On Render choose New, then Blueprint, select this repository and enter `GEMINI_API_KEY`. The index is built into the image, so no database or disk is needed.

## Project structure

```
backend/app/documents.py   parsing, cleaning, chunking, de-duplication
backend/app/index.py       embeddings, Chroma, BM25, fusion
backend/app/assistant.py   the RAG pipeline and its checks
backend/app/prompts.py     prompts and response schemas
backend/app/llm.py         Gemini client with fallback
backend/app/main.py        API, validation, rate limit
backend/eval/              questions, metrics, baseline, runner
backend/tests/             tests
frontend/src/              React interface
```

## Trade-offs and limits

- MiniLM is small and English-only. Hindi and Hinglish depend on the rewrite step.
- The number check catches invented figures, not a real figure used in the wrong context. The groundedness judge in the evaluation looks for that, but an LLM judge can also be wrong.
- The evaluation set is small and written by the same person as the system.
- The rate limit is kept in memory, so it works for one server process.

With more time: a cross-encoder reranker, streaming answers, a multilingual embedding model, and evaluation on real customer questions.
