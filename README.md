# MineLawHub

Search six archived Indian mining law documents, ask questions in English and open each result at its starting PDF page. The rebuilt application uses a React interface, FastAPI and the project's own Transformer weights. It requires no external AI service, API key or running database.

## Start locally

Use **Python 3.11 or 3.12** and **Node.js 22.12 or newer** with npm. Open a terminal in the folder containing `run.py`.

```sh
python run.py
```

On Windows you can use `py -3.12 run.py`. On macOS or Linux use `python3 run.py` if needed. The first run needs internet access to install dependencies into `.venv` and `frontend/node_modules` and build the UI. Wait for Uvicorn to start, then open [MineLawHub](http://127.0.0.1:8000). Press Ctrl+C to stop. Use the same command to restart offline after setup.

- **Smaller installation** — `python run.py --lite` uses keyword and numbered lookup without PyTorch.
- **After updating the source** — `python run.py --rebuild` refreshes dependencies and rebuilds the interface. Combine with `--lite` for keyword mode.
- **Port already busy** — `python run.py --port 8050` starts on [port 8050](http://127.0.0.1:8050).

Try asking **What are the working hours below ground under the Mines Act?** Then open the section link to read the extract or choose the PDF page link. The law library supports title, topic, category and within-document searches. History keeps the last 20 conversations in this browser and supports existing MineLawHub chats. Each question runs independently. Pick a specific document to narrow results.

## Collection and limits

| Archived document | Indexed provisions |
| --- | ---: |
| The Mines Act, 1952 | 92 |
| Coal Mines Regulations, 2017 | 260 |
| Mines and Minerals (Development and Regulation) Act, 1957 | 57 |
| Mineral Conservation and Development Rules, 2017 | 75 |
| The Mines Rules, 1955 | 103 |
| Metalliferous Mines Regulations, 1961 | 193 |

The 780 entries are extracted from the repository's English text. This is a research archive. The Mines Act copy is marked as modified through 1983. Text extraction can merge clauses, omit headings or introduce errors. The index excludes forms, schedules and several headings with ambiguous numbering. Page links point to the start of the matched provision, which can span several pages. A search miss does not establish that a provision does not exist.

Always check the PDF, exceptions and current official material before making legal or safety decisions. See the [Directorate General of Mines Safety](https://www.dgms.gov.in/), its [legislative overview](https://www.dgms.gov.in/writereaddata/UploadFile/DGMS_GLANCE_07012026.pdf#page=4) and the [Ministry of Mines](https://mines.gov.in/acts-policies). The app does not retrieve current amendments or DGMS circulars.

## Architecture

- `data/laws.json` maps titles, aliases, English page ranges and suggested references to the six PDF/text pairs. `backend/library.py` parses their page markers and headings.
- At startup, hybrid mode loads the bundled BPE tokenizer, encoder, classifier and reranker. It loads the bundled precomputed 256-dimensional vectors. If the input text, tokenizer or encoder changes, it re-embeds the provisions in small CPU batches. To refresh the cache after a change, run `python -m scripts.cache_index` from the repository root. The legacy ChromaDB export scripts remain optional. Requests no longer launch an indexing subprocess.
- `backend/search_engine.py` gives exact numbered references priority. Other queries use weighted word and heading matches, encoder similarity and a cross-encoder rerank. The classifier labels unmatched questions. Answers show excerpts, with links to the sources. The experimental decoder can be run separately through `CustomClient.generate_with_transformer`. Free generation can produce unsupported text, so it is excluded from legal answers.
- `frontend` uses Vite, React Router and bundled fonts and artwork. A local setup sends queries only to the local API. A hosted installation sends queries to its configured server. The API keeps no conversation database. Clearing history removes saved chats for the current browser origin.

## Development and tests

From the root, in an activated Python virtual environment, install `pip install -r requirements-dev.txt`. For development, run `python -m uvicorn backend.main:app --reload` and, in a second terminal, `cd frontend`, `npm ci`, then `npm start`. Open [the development UI](http://localhost:3000). Vite proxies `/api` to the backend on port 8000.

```sh
python -m unittest discover -s tests -v
npm --prefix frontend test
npm --prefix frontend run build
python -m playwright install chromium
python tests/browser_smoke.py
python -m tests.check_pdf_pages
```

The browser check starts a temporary API on port 8136. Set `CHROMIUM_PATH` to use an existing Chromium executable. The final check requires Poppler's `pdftotext` and compares the first 16 normalized characters of every indexed provision with its linked PDF page. It does not verify the entire transcription or legal interpretation.

## API and hosting

[API documentation](http://127.0.0.1:8000/docs) is available after startup. The original unprefixed endpoints remain available.

| Endpoint | Purpose |
| --- | --- |
| POST `/api/chat` | Send `{"query":"Section 40","law_id":"mines-act"}`. The document filter is optional. |
| POST `/api/embed-search` | Same request with optional `top_k` from 1 to 10. |
| GET `/api/laws/{law_id}/provisions` | Read numbered provisions and page references. |
| GET `/api/laws/{law_id}/pdf` | Open the local PDF with byte-range support. |
| GET `/api/health` and `/api/stats` | Check service mode and indexed document counts. |

This deployment branch uses a flat `requirements.txt` for the Vercel Linux x86-64 Python 3.12 environment. The local launcher and Render use `requirements-local.txt` for platform-specific PyTorch dependencies.

For single-origin hosting, build the frontend and start `python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1` from the repository root. Each worker loads its own models. Small hosts can use `MINELAW_MODE=lexical` with `requirements-lite.txt`.

For split hosting, `render.yaml` defines a Python service at repository root. Configure the Netlify base directory as `frontend` and set `VITE_API_URL` to the deployed API URL ending in `/api`. The previous `REACT_APP_API_URL` setting also works with an unprefixed API origin. Set `CORS_ORIGINS` on the backend to a comma-separated list of the actual frontend origins. Rebuild the UI when changing its API URL. Check host memory, startup time and both health routes before switching traffic.

## Model development

Training is optional. The four trained weight files and tokenizer are already included. Retraining overwrites these files, so experiment in a separate checkout. Run the following commands from the repository root with the full Python dependencies installed.

```sh
python backend/train_bpe_tokenizer.py
python backend/train_transformer_encoder.py
python backend/train_reranker.py
python backend/train_decoder.py
```

For PDF extraction and legacy indexing scripts, also install `requirements-preprocessing.txt`. See [original model development notes](MODEL_DOCUMENTATION.md) for the initial experiments.

Built by Madhankumar S and Jayatchana Aravind M.
