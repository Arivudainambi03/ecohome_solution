# EcoHome Energy Advisor

An AI agent that helps households with solar panels, electric vehicles and smart
thermostats reduce electricity costs and environmental impact through
personalised, data-backed recommendations.

The agent is built with **LangGraph** and **LangChain**, answers questions using
tools for (synthetic) weather and pricing, a SQLite history of energy usage and
solar generation, a local RAG knowledge base of energy-saving tips, and a
savings calculator.

## Features

- **Tool-using agent** – a LangGraph ReAct-style loop (`agent → tools → agent`) that decides which tools to call.
- **Historical analysis** – queries past usage (EV, HVAC, appliances) and solar generation from SQLite.
- **RAG knowledge base** – energy tips retrieved from a local Chroma vector store with source citations.
- **Local embeddings** – `all-MiniLM-L6-v2` (ONNX) runs on your machine; no API key is needed for indexing or search.
- **Savings calculator** – cost, energy, optional payback/ROI and emissions estimates with input validation.
- **Bring your own LLM** – works with the OpenAI API or any OpenAI-compatible endpoint.
- **Evaluation notebook** – runs 10 scenarios and scores tool usage and responses.

> Weather and pricing tools return **fixed illustrative examples**, not real
> forecasts or utility tariffs. Sample data is synthetic.

## Project Structure

```text
ecohome_solution/
├── agent.py                       # LangGraph Energy Advisor agent
├── api.py                         # Chat model client (OpenAI / OpenAI-compatible)
├── tools.py                       # Agent tools: weather, pricing, DB queries, RAG search, savings
├── rag.py                         # Document loading, chunking and vector store sync
├── local_embeddings.py            # Local ONNX MiniLM embeddings for LangChain
│
├── models/
│   ├── __init__.py
│   └── energy.py                  # SQLAlchemy models and DatabaseManager
│
├── data/
│   └── documents/                 # Knowledge-base tips (*.txt)
│
├── scripts/
│   ├── setup.ps1                  # One-step local setup (Windows)
│   ├── setup.sh                   # One-step local setup (macOS / Linux)
│   ├── create_database.py         # Create and populate the sample SQLite database
│   ├── build_vectorstore.py       # Build / refresh the local vector store
│   └── add_document.py            # Add a new tip document and re-index
│
├── tests/                         # Unit tests (no network or API key required)
│   ├── test_api.py
│   ├── test_local_embeddings.py
│   ├── test_project.py
│   ├── test_rag.py
│   ├── test_scripts.py
│   └── test_weather_pricing.py
│
├── 01_db_setup.ipynb              # Database setup walkthrough
├── 02_rag_setup.ipynb             # RAG pipeline walkthrough
├── 03_run_and_evaluate.ipynb      # Run and evaluate the agent
│
├── .env.example                   # Configuration template (copy to .env)
├── requirements.txt               # Pinned Python dependencies
└── README.md
```

`data/energy_data.db` and `data/vectorstore/` are generated locally and are not
committed.

## Requirements

- Python 3.11 or newer
- An API key for the OpenAI API **or** your own OpenAI-compatible endpoint (only needed to run the agent)
- ~100 MB disk space for the local embedding model (downloaded once)

## Quick Start

### 1. Automated setup

Windows (PowerShell):

```powershell
.\scripts\setup.ps1 -RunTests
```

macOS / Linux:

```bash
chmod +x scripts/setup.sh
./scripts/setup.sh --run-tests
```

The setup script:

1. Creates a `.venv` virtual environment and installs `requirements.txt`
2. Creates `.env` from `.env.example` (if missing)
3. Downloads and caches the local embedding model
4. Creates the sample database (`data/energy_data.db`)
5. Builds the vector store (`data/vectorstore/`)
6. Runs the tests (optional)

Options: `-ResetData` / `--reset-data` regenerates the database,
`-SkipData` / `--skip-data` skips data creation. Set a different interpreter with
`-Python py` (PowerShell) or `PYTHON=python3.12` (bash).

### 2. Manual setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
python scripts/create_database.py --reset
python scripts/build_vectorstore.py
```

### 3. Configure your model

Edit `.env` (never commit it):

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | Yes | Your API key |
| `OPENAI_CHAT_MODEL` | No | Model or deployment name (default `gpt-4o-mini`) |
| `OPENAI_BASE_URL` | No | Your OpenAI-compatible endpoint; leave empty for the OpenAI API |
| `OPENAI_API_VERSION` | No | Only for deployment-style endpoints. When set, requests go to `{OPENAI_BASE_URL}/openai/deployments/{model}?api-version=...` |
| `OPENAI_TIMEOUT_SECONDS` | No | Request timeout (default `60`) |

### 4. Run the agent

Run the notebooks from the project root, in order:

1. `01_db_setup.ipynb` – create and explore the database (skip if you used the scripts)
2. `02_rag_setup.ipynb` – build and test the knowledge base
3. `03_run_and_evaluate.ipynb` – run and evaluate the agent

Or from Python:

```python
from agent import Agent

advisor = Agent(instructions="You are the EcoHome Energy Advisor...")
result = advisor.invoke(
    "When should I charge my EV tomorrow to minimise cost?",
    context="Location: San Francisco, CA",
)
print(result["messages"][-1].content)
```

## Local Embeddings

`local_embeddings.LocalEmbeddings` wraps ChromaDB's bundled ONNX
`all-MiniLM-L6-v2` model (384 dimensions). The model is downloaded to your user
cache (`~/.cache/chroma/onnx_models/`) on first use; after that, indexing and
search work offline. Pre-download it with:

```bash
python -c "from local_embeddings import LocalEmbeddings; LocalEmbeddings().embed_query('warm up')"
```

The index must be built and queried with the same embedding model. If you change
the embedding model, delete `data/vectorstore/` and rebuild it.

## Managing the Knowledge Base

Build or refresh the index (idempotent: unchanged chunks are kept, edited
chunks are replaced and chunks from deleted files are removed):

```bash
python scripts/build_vectorstore.py
python scripts/build_vectorstore.py --query "EV charging tips" -k 3
```

Add a new tip document and re-index in one step:

```bash
python scripts/add_document.py --title "Pool Pump Scheduling" \
    --body "- Run the pool pump during off-peak hours." \
    --source "Publisher, Page title" --url "https://example.org/page"

# or load the body from a file
python scripts/add_document.py --title "Lighting" --body-file notes.txt
```

Documents are saved as `data/documents/tip_<title>.txt`. Use `--overwrite` to
replace an existing document or `--no-index` to skip re-indexing. You can also
add or edit `.txt` files directly and run `build_vectorstore.py`.

## Sample Database

```bash
python scripts/create_database.py --reset             # 30 days of history
python scripts/create_database.py --reset --days 60 --seed 42
```

Without `--reset`, records are appended to existing data.

| Table | Columns |
|---|---|
| `energy_usage` | `timestamp`, `consumption_kwh`, `device_type` (EV, HVAC, appliance), `device_name`, `cost_usd` |
| `solar_generation` | `timestamp`, `generation_kwh`, `weather_condition`, `temperature_c`, `solar_irradiance` (W/m²) |

## Agent Tools

| Tool | Purpose |
|---|---|
| `get_weather_forecast` | Synthetic hourly weather and solar irradiance (1–7 days) |
| `get_electricity_prices` | Synthetic time-of-use rates (peak 16:00–21:00) |
| `query_energy_usage` | Historical consumption for an inclusive date range, optional device filter |
| `query_solar_generation` | Historical solar production for an inclusive date range |
| `get_recent_energy_summary` | Usage and generation summary for the last N hours |
| `search_energy_tips` | RAG search over the knowledge base |
| `calculate_energy_savings` | Cost/energy savings, optional annualised savings, payback, ROI and emissions |

The savings tool compares usage over the same period. Annual estimates and ROI
require a recurring period (`period_days`); emissions estimates require an
emissions factor.

### Example Questions

- "When should I charge my electric car tomorrow to minimise cost and maximise solar power?"
- "What temperature should I set my thermostat on Wednesday afternoon if electricity prices spike?"
- "Suggest three ways I can reduce energy use based on my usage history."
- "How much can I save by running my dishwasher during off-peak hours?"

## Testing

```bash
python -m unittest discover -s tests -v
```

Tests use temporary databases, in-memory vector stores and mocked chat models,
so they need no API key or network access.

| File | Covers |
|---|---|
| `test_api.py` | Chat client configuration and validation |
| `test_local_embeddings.py` | Local embedding wrapper |
| `test_rag.py` | Index sync, build and RAG search tool |
| `test_scripts.py` | Database and document-creation scripts |
| `test_weather_pricing.py` | Sample weather/pricing and date-range queries |
| `test_project.py` | Tools, savings calculator, agent graph and notebook evaluators |

## Evaluation

`03_run_and_evaluate.ipynb` runs 10 scenarios and reports:

- **Tool usage** – expected vs. used tools and tool errors
- **Accuracy** – only for explicitly checked facts (e.g. requested dates, calculator results)
- **Relevance / completeness / usefulness** – keyword heuristics

These are screening aids; review advice, citations and calculations manually.

## Key Technologies

LangChain · LangGraph · ChromaDB · ONNX Runtime · SQLAlchemy · SQLite · OpenAI-compatible chat API

## Security

- Keep credentials in `.env` only; it is listed in `.gitignore`.
- Clear notebook outputs before committing if they contain responses from your own endpoint.

## License

This project is for educational purposes as part of the Udacity Course 2 curriculum.
