# ForgeAI — Autonomous AI Agent Factory

ForgeAI is an AI-powered platform that automates the creation, configuration, evaluation and optimization of specialised AI agents from business requirements and reference documents.

## Key Features

- Business requirement intake and analysis
- Document-based knowledge retrieval using RAG
- Automated agent configuration and generation
- Tool selection and output contract generation
- Automated evaluation dataset generation
- LLM-based judging and evaluation scorecards
- Critic and optimizer loop with a maximum of three iterations
- Final evaluation reports
- Chat interface for interacting with generated agents

## Technology Stack

- Python
- FastAPI
- Streamlit
- Groq LLM API
- Pandas
- ChromaDB
- Pytest

## Demo Use Cases

### 1. HR Policy Agent
Answers employee policy questions using HR reference documents, with supporting citations.

### 2. Ship Spares Procurement Agent
Uses spare-parts catalogues, supplier quotations and procurement policies to answer procurement-related questions.

## Project Structure

- `forgeai/` — Backend, API, agents, retrieval, evaluation and frontend modules
- `demos/` — Demo input documents and generated agent artifacts
- `tests/` — Automated tests
- `streamlit_app.py` — Streamlit application entry point

## Setup

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd ForgeAI
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file using `.env.example` and configure your Groq API key.

Run the backend:

```bash
python -m uvicorn forgeai.api:app --reload
```

Run the frontend in another terminal:

```bash
python -m streamlit run streamlit_app.py
```

Open `http://localhost:8501`.

## Running Tests

```bash
pytest -q
```

## Security

API credentials must be stored in `.env` and must never be committed to GitHub.

## Note

The included HR Policy and Ship Spares datasets are synthetic demonstration data.