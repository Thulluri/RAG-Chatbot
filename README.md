# Gale PDF Chat

A VS Code project for asking questions about your copy of *The Gale Encyclopedia of Medicine, Second Edition*. Python extracts text page by page, LangChain splits and embeds it, FAISS retrieves relevant excerpts, and a local Ollama model writes an answer. Streamlit displays the answer and source excerpts.

The project uses the Hugging Face model `sentence-transformers/all-MiniLM-L6-v2` for embeddings and Ollama's `llama3.2:3b` for generating answers. Internet access is needed for the initial package and model downloads. PDF processing and question answering run on your computer, without an API key.

## 1. Open the project in VS Code

Extract the downloaded ZIP. Open the extracted `gale_pdf_rag` folder using **File > Open Folder**. Install 64-bit Python 3.11 and the Microsoft Python extension in VS Code. Install Ollama from [ollama.com/download](https://ollama.com/download) and open the application so its local server is running.

Open **Terminal > New Terminal** and run these commands in Windows PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull llama3.2:3b
```

Using the virtual environment's Python directly avoids PowerShell activation restrictions. If you use **Run and Debug**, first select the same interpreter via **Python: Select Interpreter** in the Command Palette.

On macOS or Linux, use `python3.11 -m venv .venv`, `cp .env.example .env`, and replace each `.\.venv\Scripts\python.exe` with `./.venv/bin/python`. Start the Ollama application or run `ollama serve` in a separate terminal if the server is not already running.

## 2. Place your PDF in the data folder

```text
data/The_GALE_ENCYCLOPEDIA_of_MEDICINE_SECOND.pdf
```

If the PDF has a different name or stays in Downloads, update `PDF_PATH` in `.env`. For example, `PDF_PATH=C:/Users/USER/Downloads/My Encyclopedia.pdf`.

## 3. Build the search index

```powershell
.\.venv\Scripts\python.exe ingest.py
```

The first run downloads the embedding model. The script prints page and chunk counts as it works. Expect indexing a large PDF on a CPU to take time. It saves the searchable vectors and their source text to `storage/gale_index.zip`. Only use indexes that you created locally. Build the index again whenever you change the PDF, embedding model, or chunking settings. You can skip this command on subsequent app launches.

For a quick check, index the first 20 pages in a separate file. Choose a search phrase that actually appears within those pages.

```powershell
.\.venv\Scripts\python.exe ingest.py --max-pages 20 --output storage/sample.zip
.\.venv\Scripts\python.exe query.py "encyclopedia" --index storage/sample.zip --retrieve-only
```

## 4. Run the chat app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open [http://localhost:8501](http://localhost:8501). Try **“How does the encyclopedia define asthma?”** Expand **Retrieved PDF excerpts** to read the passages and check the pages. Citations use the page position shown by your PDF viewer, starting at page 1. Printed page numbers in the book may differ. Ask each question with its topic included, since the app uses a fresh search for each turn.

To inspect retrieval in VS Code without calling the LLM, run:

```powershell
.\.venv\Scripts\python.exe query.py "asthma" --retrieve-only
```

Remove `--retrieve-only` to get an answer and excerpts in the terminal.

## How the files fit together

| File | What it does |
| --- | --- |
| `config.py` | Reads model names and input paths from the environment. |
| `ingest.py` | Extracts each PDF page, creates overlapping chunks, embeds them in batches, and saves the FAISS index with page metadata. |
| `rag.py` | Embeds the question, runs similarity search, supplies excerpts to Ollama, and checks that cited page numbers appear among the retrieved sources. |
| `query.py` | Runs a terminal query or lets you verify retrieval independently. |
| `app.py` | Displays questions, generated answers, and expandable excerpts. |
| `requirements.txt` | Lists Python dependencies. |
| `.env.example` and `.vscode/` | Provide local configuration and VS Code launch entries. |

For **“How does the encyclopedia define asthma?”**, the embedding model converts the question into a vector. FAISS ranks the saved chunk vectors by similarity. Ollama receives the top excerpts and their page numbers to write an answer. The app verifies that the cited page numbers were retrieved. Read the excerpts to confirm that they support the wording of the answer.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Python package is missing | Use the same `.venv` Python for installing requirements and running the project. |
| PDF not found | Verify the filename in `data/` or set the full path in `.env`. |
| No text extracted | Try selecting text in the original PDF. If it is scanned, create a searchable OCR copy and index that copy. Image-only pages are skipped. |
| Text looks out of order | Check the excerpts from the cited pages. Multi-column PDFs can extract imperfectly. |
| Ollama connection or model error | Open Ollama, run `ollama list`, and download the configured model if needed. |
| First query is slow | Model initialization and local inference can take time, especially on CPU. |
| Answer lacks support | Inspect retrieval with `query.py --retrieve-only` and try the exact encyclopedia entry name. Similarity scores are rankings, not confidence probabilities. |

Use the app to study the encyclopedia. Its content may be outdated, and the generated answers are unsuitable for medical decisions.
