# UPI Sentinel

UPI Sentinel is an educational application for reviewing suspicious SMS or
WhatsApp text and checking the structure of a UPI ID. It combines rule-based
indicators, an ML classifier, local retrieval from a small safety knowledge
base, and optional Groq analysis. The final message risk score is calculated
separately from the language model.

## Features

- Five Streamlit pages: Dashboard, Investigate, Reports, Model Performance,
  and Settings.
- English, Hindi, and Telugu rule patterns for common UPI scam indicators.
- TF-IDF text classification with logistic regression, multinomial naive
  Bayes, and random forest candidates.
- Local FAISS retrieval with source names and similarity scores.
- Strict JSON validation for optional Groq analysis, with local findings
  retained when Groq is unavailable, rate limited, or returns invalid output.
- Explainable risk-score contributions for rules, ML probability, retrieval
  quality, and input completeness.
- UPI ID structural format check only.
- PDF investigation reports and session-local dashboard metrics.

## Screenshots

### Dashboard

![Dashboard](docs/screenshots/dashboard.png)

### Investigation result

![Investigation result](docs/screenshots/investigate.png)

### Report preview

![Report preview](docs/screenshots/reports.png)

### Model performance

![Model performance](docs/screenshots/model-performance.png)

## Architecture

```mermaid
flowchart TB
    UI["Streamlit UI"] --> SVC["InvestigationService"]
    SVC --> WF["LangGraph workflow"]

    subgraph ANALYSIS["Analysis components"]
        RULE["RuleEngine<br/>scam patterns"]
        ML["FraudPredictor<br/>scikit-learn pipeline"]
        RAG["RagPipeline<br/>Sentence Transformers + FAISS"]
        LLM["GroqClient (optional)<br/>strict output validation"]
    end

    WF --> RULE
    WF --> ML
    WF --> RAG
    WF --> LLM

    RULE --> SCORE["RiskScorer<br/>deterministic score"]
    ML --> SCORE
    RAG --> SCORE

    SCORE --> RESULT["Investigation result"]
    LLM -. "explanation only" .-> RESULT
```

The diagram shows how components connect, not their execution order. Groq does
not control the numeric score.

## Application workflow

```mermaid
flowchart TD
    START(["User submits input"]) --> TYPE{"Input type?"}
    TYPE -- "UPI ID" --> FORMAT["Structural format check"]
    FORMAT --> VALID["Pass or error message<br/>No risk score"]
    TYPE -- "SMS or WhatsApp" --> RUN["Run investigation"]
    RUN --> SHOW["Score, verdict, evidence<br/>and recommended actions"]
    SHOW --> SESSION[("Session history")]
    SESSION --> DASH["Dashboard metrics"]
    SESSION --> REPORT["Report preview"]
    REPORT --> PDF["PDF download"]
```

The UPI ID path performs only a format check and does not run the message
investigation or produce a risk score.

## Stack

- Python 3.12
- Streamlit, pandas, scikit-learn, joblib
- LangGraph, LangChain Groq, Pydantic
- Sentence Transformers and FAISS CPU
- pytest

## Setup (Windows PowerShell)

Create and activate the project environment, then install dependencies:

```powershell
py -3.12 -m venv .venv-win
.\.venv-win\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Groq is optional. Copy `.env.example` to `.env` and set `GROQ_API_KEY` and
`GROQ_MODEL` locally. Keep `.env` private; it is ignored by `.gitignore`.
The example file contains placeholders only.

The checked-in synthetic dataset and FAISS index are used by the application.
To regenerate the synthetic messages or rebuild the local index:

```powershell
python data\synthetic\generate_dataset.py
python -c "from src.rag.embeddings import SentenceTransformerEmbeddings; from src.rag.document_loader import load_documents; from src.rag.chunking import chunk_documents; from src.rag.vector_store import FaissVectorStore; embeddings=SentenceTransformerEmbeddings(); documents=load_documents('data/knowledge_base'); chunks=chunk_documents(documents); store=FaissVectorStore('data/processed/faiss_index', embeddings).build(chunks); store.save(); print(f'Built {len(chunks)} chunks')"
```

## Run

```powershell
.\.venv-win\Scripts\python.exe -m streamlit run app.py --server.port 8521
```

Open `http://localhost:8521` in a browser.

## Tests

Run the suite with:

```powershell
.\.venv-win\Scripts\python.exe -m pytest -q
```

Latest local result: **116 passed, 0 failed**. The run reported five dependency
warnings: LangGraph and FAISS/NumPy deprecations and three scikit-learn
`iprint` solver-option warnings. These tests include mocked workflow cases;
those cases do not establish real Groq behavior.

## Model evaluation

The current saved model was selected using four-fold grouped cross-validation.
All variations and translations within a label/category group stay on the
same side of the split. The 72-row holdout contains 36 legitimate and 36 scam
examples; no group crossed the train/test boundary or any CV fold.

```mermaid
flowchart LR
    DATA["Synthetic messages"] --> SPLIT["Grouped train/holdout split"]
    SPLIT --> CV["4-fold grouped CV<br/>TF-IDF + 3 classifiers"]
    CV --> BEST["Select by macro F1<br/>Logistic regression"]
    BEST --> EVAL["Holdout evaluation<br/>72 rows"]
    SPLIT -. "holdout" .-> EVAL
```

| Selected model | CV macro F1 | Holdout accuracy | Scam precision | Scam recall | Scam F1 |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.9271 | 0.9028 | 0.9394 | 0.8611 | 0.8986 |

Logistic regression was chosen for its cross-validation score. Random forest
scored higher on the holdout set, but the holdout was not used to pick the
model.

These figures describe this synthetic grouped evaluation only. The previous
row-level split could put near-copies in both training and test data and is
not used as the current performance estimate.

On the test message “Share the OTP shown on your phone immediately or your
account will be blocked,” the ML model alone predicts `legitimate` with a
49.2% scam probability. This is a known model limitation. Rules, retrieval,
and completeness contribute separately to the application’s risk score.

## Groq validation status

The latest real run reported by the project owner had **4/4 received
responses pass strict validation** and **6 requests return `RateLimitError`**.
These are owner-reported results; no new Groq requests were made for this README. The
application displays “Groq rate limit reached, try again later.” for that
provider error and retains its fallback behavior.

## Limitations

- The labeled data is synthetic and does not represent real-world message
  distributions. Multilingual examples are template-generated.
- The local knowledge base is small; the checked-in FAISS index contains four
  retrieved text chunks.
- UPI ID checks validate structure only. They do not confirm ownership,
  account existence, legitimacy, or fraud.
- ML predictions can be wrong, including the OTP example above. Scores are
  educational risk estimates, not bank decisions or proof of fraud.
- Some account-blocking scam messages may be rated Lower risk. For example,
  “Your bank account will be blocked unless you verify it today.” scored
  24/100 in manual testing.
- A low score does not mean a message is safe. Verify it through your bank’s
  official app or website.
- PDF reports are intended for English text only.
- Groq can be unavailable or rate limited; its analysis is optional and does
  not control the deterministic numeric score.

The application is an educational risk-assessment tool, not a bank
verification service. In India, report suspected cybercrime to helpline 1930
or use the official portal at <https://cybercrime.gov.in/>.