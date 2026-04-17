# AI-Assisted Customer Support

AI-assisted customer support system using:

- **BM25 retrieval** over a preprocessed complaint dataset
- **FastAPI backend** for response generation
- **Sarvam LLM** for final customer-facing replies
- **React frontend** for an easy support-agent UI

---

## Features

- BM25 document retrieval from `complaints_preprocessed.json`
- Fallback to human escalation for low-confidence matches
- Strict/Friendly response modes
- FastAPI endpoints:
  - `GET /health`
  - `POST /generate-response`
- React UI with:
  - complaint input
  - mode selector
  - generated response card
  - retrieved policy documents

---

## Project Structure

```text
.
├── app.py
├── bm25_retrieval.py
├── llm_generator.py
├── requirements.txt
├── .env
├── data/
│   └── complaints_preprocessed.json
├── src/
│   ├── App.jsx
│   ├── App.css
│   ├── main.jsx
│   └── components/
│       └── ResponseCard.jsx
├── index.html
├── package.json
└── vite.config.js
```

---

## Prerequisites

- Python 3.10+
- Node.js 18+
- npm

---

## Environment Variables

Create `.env` in project root:

```env
SARVAM_API_KEY=your_sarvam_api_key
```

Optional:

```env
SARVAM_MODEL=sarvam-105b
```

---

## Backend Setup (FastAPI)

Install dependencies:

```bash
pip install -r requirements.txt
```

Run backend:

```bash
uvicorn app:app --reload
```

Backend URL:

- `http://127.0.0.1:8000`

Health check:

- `GET http://127.0.0.1:8000/health`

---

## Frontend Setup (React + Vite)

Install dependencies:

```bash
npm install
```

Run frontend:

```bash
npm run dev
```

Frontend URL (default):

- `http://localhost:5173`

---

## API Usage

### `POST /generate-response`

Request body:

```json
{
  "query": "Wrong item delivered",
  "mode": "friendly"
}
```

Valid `mode` values:

- `strict`
- `friendly`

Response:

```json
{
  "response": "We apologize for the incorrect item. A replacement has been initiated.",
  "documents": [
    {
      "original": {
        "Trouble": "Wrong item delivered",
        "Company Response": "We apologize for the incorrect item. A replacement has been initiated."
      }
    }
  ]
}
```

---

## How It Works

1. User enters complaint in frontend.
2. Frontend sends query + mode to FastAPI.
3. Backend retrieves top documents with BM25.
4. If confidence is low, backend returns escalation message.
5. Otherwise, backend builds context and calls Sarvam LLM.
6. Cleaned final response + retrieved documents are returned to frontend.

---

## Notes

- `.env` is ignored via `.gitignore` (do not commit secrets).
- BM25 index is built once on backend startup.
- CORS is enabled for local frontend dev (`localhost:5173`).

