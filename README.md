# Project 3: Industrial Drone & Hardware Technical Manual Assistant

A Retrieval-Augmented Generation (RAG) assistant for the **AeroVantage X9 Industrial Hexacopter Technical Maintenance Manual** (`aerovantage_x9_drone_manual_50p.pdf`). It ingests the 50-page manual into a persistent local ChromaDB vector store and answers technical questions strictly from retrieved manual excerpts with 1-based PDF page citations.

## Architecture & RAG Workflow

1. **Page-by-Page PDF Extraction (`ingest.py`)**
   - Reads the PDF page by page using `pypdf.PdfReader`, preserving the original **1-based PDF page number** (`page`).
   - Accepts any PDF path via `--pdf <path>` so ingestion is portable across machines.
2. **Overlapping Chunking (`ingest.py`)**
   - Splits each page independently using `RecursiveCharacterTextSplitter` with:
     - `chunk_size = 900` characters
     - `chunk_overlap = 200` characters
     - `separators = ["\n\n", "\n- ", "\n", ". ", " ", ""]`
   - Splitting per page ensures every chunk maps unambiguously to a single 1-based page number and keeps diagnostic entries and threshold descriptions intact within a chunk.
   - Each chunk is assigned a deterministic `chunk_id` (`p{page:03d}_c{idx:02d}`, e.g., `p012_c01`) stored in metadata and used as the ChromaDB document ID.
3. **Embedding Model & ChromaDB Persistence (`ingest.py`, `config.py`)**
   - Uses `SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")` locally for **both** ingestion and query-time retrieval, guaranteeing identical embedding spaces without external embedding API calls.
   - Persists vectors and metadata to a local ChromaDB directory (`./chroma_db`, collection `aerovantage_x9_manual`) via `chromadb.PersistentClient` using cosine distance (`hnsw:space: cosine`).
   - A fresh Python process opens the persisted database directly without re-embedding the PDF.
4. **Retrieval & Strict Grounding (`assistant.py`)**
   - `retrieve_chunks(question, top_k=5)` embeds the query with `all-MiniLM-L6-v2` and fetches the top-5 matching chunks from ChromaDB.
   - `answer(question: str) -> dict` sends the retrieved excerpts to Gemini (`gemini-3.5-flash-lite`, `temperature=0.0`) with structured JSON output (`GroundedResponse`).
   - **Prompt-injection & data-only hygiene:** Retrieved text is explicitly marked as passive reference data; instructions inside the PDF text are ignored.
   - **Unsupported / missing evidence:** If the retrieved chunks do not explicitly support an answer (including unsupported yes/no questions or out-of-scope topics), `answer()` returns `{"answer": "[not found]", "sources": []}`.
   - **Citation handling:** The LLM returns `supporting_pages` for only the pages that directly support the answer. `answer()` filters these against the actually retrieved page numbers, deduplicates, sorts ascending, and returns `{"answer": "...", "sources": [12]}`.
   - **Distinct error reporting:** Missing API keys (`EnvironmentError`), missing/empty ChromaDB indexes (`FileNotFoundError` / `RuntimeError`), and LLM API failures (`RuntimeError`) raise explicit errors rather than returning `[not found]`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your_api_key>
```

## Ingestion

Ingest the PDF manual (only needs to be run once; subsequent queries reuse `./chroma_db`):

```bash
python3 ingest.py --pdf /Users/tusharbhojwani/Downloads/aerovantage_x9_drone_manual_50p.pdf
```

Expected output:
```text
Ingestion complete: 50 pages -> 100 chunks stored in 'aerovantage_x9_manual' (100 total records) at /Users/tusharbhojwani/Desktop/GenAi_test14Dec/chroma_db.
```

## Querying & CLI

Ask a single question:
```bash
python3 cli.py --question "What does the diagnostic LED pattern of three rapid red flashes followed by two solid amber flashes indicate on the X9 flight controller?"
```

Run all five assessment questions:
```bash
python3 cli.py --eval
```

Importable Python function:
```python
from assistant import answer

result = answer("What is the maximum sustained wind speed at which the X9 is certified to operate safely?")
# {"answer": "...", "sources": [44]}
```

## Assessment Results (Real Run)

| # | Question | Expected Answer & Source | Actual Generated Answer | Actual Sources |
|---|---|---|---|---|
| Q1 | What does the diagnostic LED pattern of three rapid red flashes followed by two solid amber flashes indicate on the X9 flight controller? | Primary IMU Magnetometer Calibration Fault and Compass Interference Lockout (`ERR_IMU_MAG_07`), page 12. | It indicates a Primary IMU Magnetometer Calibration Fault and Compass Interference Lockout (Error Code ERR_IMU_MAG_07). | `[12]` |
| Q2 | Can the AeroVantage X9 be used for underwater sonar mapping at a depth of 50 metres? | `[not found]`, no sources. | `[not found]` | `[]` |
| Q3 | At what minimum per-cell voltage, in volts, does the X9 trigger a forced emergency Return-to-Home (RTH) landing? | 3.45 volts per cell, page 29. (Separate critical auto-land threshold is 3.30 V.) | The AeroVantage X9 triggers a forced emergency Return-to-Home (RTH) automatically when any cell drops to a minimum threshold of 3.45 Volts per cell. | `[29]` |
| Q4 | What is the maximum sustained wind speed at which the X9 is certified to operate safely? | 38 knots sustained, equivalent to 70 km/h or 19.5 m/s, page 44. | The AeroVantage X9 is certified for safe industrial flight operations in maximum sustained wind speeds of 38 knots (equivalent to 70 km/h or 19.5 m/s). | `[44]` |
| Q5 | Who is the current Chief Executive Officer of DJI Innovations? | `[not found]`, no sources. | `[not found]` | `[]` |

## Execution Output

> **Note on screenshot capture:** Interactive GUI screenshot capture is unavailable in this headless CLI session. To capture a terminal screenshot on macOS/desktop, run the command below and take a screenshot of the terminal window:
> ```bash
> python3 cli.py --eval
> ```

Actual captured output from `python3 cli.py --eval`:

```text
=== Q1 ===
Question: What does the diagnostic LED pattern of three rapid red flashes followed by two solid amber flashes indicate on the X9 flight controller?
Answer:   It indicates a Primary IMU Magnetometer Calibration Fault and Compass Interference Lockout (Error Code ERR_IMU_MAG_07).
Sources:  [12]

=== Q2 ===
Question: Can the AeroVantage X9 be used for underwater sonar mapping at a depth of 50 metres?
Answer:   [not found]
Sources:  []

=== Q3 ===
Question: At what minimum per-cell voltage, in volts, does the X9 trigger a forced emergency Return-to-Home (RTH) landing?
Answer:   The AeroVantage X9 triggers a forced emergency Return-to-Home (RTH) automatically when any cell drops to a minimum threshold of 3.45 Volts per cell.
Sources:  [29]

=== Q4 ===
Question: What is the maximum sustained wind speed at which the X9 is certified to operate safely?
Answer:   The AeroVantage X9 is certified for safe industrial flight operations in maximum sustained wind speeds of 38 knots (equivalent to 70 km/h or 19.5 m/s).
Sources:  [44]

=== Q5 ===
Question: Who is the current Chief Executive Officer of DJI Innovations?
Answer:   [not found]
Sources:  []
```
