# Streamlit AI Document Assistant

A beginner-friendly document Q&A app using Streamlit, Sentence Transformers, FAISS, hybrid retrieval, and Groq.

## Features

- Local upload: PDF, DOCX, TXT, and Markdown (`.md`)
- Public/shared Google Drive file and folder links
- Separate extraction functions for each supported file type
- PDF page numbers retained; DOCX/TXT/MD page numbers are shown as unavailable
- Overlapping text chunks with filename and page metadata
- Sentence Transformer embeddings created only for newly added chunks
- FAISS semantic search + keyword scoring in one hybrid search function
- Groq answers restricted to retrieved document context
- Retrieved source filename, page (when available), and chunk text shown under each answer
- Session-state storage prevents repeated processing during normal Streamlit reruns

## Requirements

- Python 3.11 or 3.12 recommended
- A Groq API key
- Internet access for first-time package/model download and Groq calls
- Google Drive links must be shared so the app can access them (typically **Anyone with the link**)

## 1. Create and activate a virtual environment

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

## 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Add your Groq API key

Create a folder named `.streamlit` beside `app.py`, then create `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "paste-your-real-groq-api-key-here"
```

Do not commit `secrets.toml` to GitHub. Add it to `.gitignore`:

```gitignore
.streamlit/secrets.toml
.venv/
__pycache__/
```

For Streamlit Community Cloud, add `GROQ_API_KEY` in the app's **Settings → Secrets** section instead.

## 4. Run the app

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (usually http://localhost:8501).

## How it works

1. Extract text from each uploaded/downloaded document.
2. Split the text into 1,000-character chunks with 150 characters of overlap.
3. Embed new chunks with `sentence-transformers/all-MiniLM-L6-v2`.
4. Add normalized vectors to a FAISS inner-product index.
5. Embed each question and combine semantic similarity (70%) with keyword overlap (30%).
6. Send the question and top retrieved chunks to Groq.
7. Display the answer and the exact retrieved chunks as sources.

## Important notes

- **Google Drive:** this starter version supports public/shared file and folder links through `gdown`. It does not perform Google OAuth and cannot access private files that the app has not been granted permission to read.
- **PDFs:** text-based PDFs work. Scanned/image-only PDFs need OCR, which is not included.
- **Page metadata:** PDF pages are tracked individually. DOCX, TXT, and MD do not provide reliable page boundaries, so their page is `None`.
- **Persistence:** the index and processed-file hashes live in Streamlit session state. They are reused across reruns in the same session, but are not a permanent database and will be rebuilt in a new session/restart.
- **Model downloads:** the first run downloads the Sentence Transformers model and may take a few minutes.
- **Groq model:** the app uses `llama-3.3-70b-versatile`. If Groq changes availability for your account, update `GROQ_MODEL_NAME` near the top of `app.py` to an active model ID from the Groq Models page.

## Troubleshooting

- `GROQ_API_KEY is missing`: check `.streamlit/secrets.toml` spelling and location.
- Google Drive permission/download error: change sharing to **Anyone with the link** or use a link your app can access.
- FAISS install issue: use Python 3.11/3.12 and a 64-bit Python environment.
- Empty PDF extraction: the PDF may be scanned and require OCR.
