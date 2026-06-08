# RAG Retrieval Techniques Lab

A beginner-friendly LangChain project for retrieval concepts using a notebook and reusable Python modules.

## Project structure

```text
rag-retrieval-practice-project/
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── build_vectorstore.py
│   ├── retrievers.py
│   └── rag_answer.py
├── data/
│   └── sample_notes.txt
├── requirements.txt
├── run_all.ps1
├── run_all.sh
└── README.md
```

## What you practice

- Chroma vector database build and load
- Similarity search
- Maximum Marginal Relevance (MMR)
- Metadata filtering
- Self-query style retrieval
- Contextual compression
- TF-IDF and SVM-style retrieval
- Final mini RAG answer generation

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. If you use Ollama, install Ollama and pull models:

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

3. If you use Gemini, set your Google API key:

```bash
set GOOGLE_API_KEY=your_key_here
```

4. Optionally set the provider with an environment variable:

```bash
set MODEL_PROVIDER=ollama
```

or

```bash
set MODEL_PROVIDER=gemini
```

## Run the project

From the project root directory:

```powershell
cd "c:\Users\shahi\OneDrive\Documents\GEN_AI\rag_retrieval_practice_project"
```

Then run:

```powershell
python src/build_vectorstore.py
```

If the script returns a permission error, close any running notebook or Python process that may be using the existing `chroma_course_notes_<provider>/` folder, then rerun.

Next run:

```powershell
python src/retrievers.py
```

Then run:

```powershell
python src/rag_answer.py
```

Note: the original notebook file was removed during cleanup. Use the
scripts in `src/` or the `run_all` scripts to reproduce the demo
workflow.

## Shortcut: run all scripts

If you'd like to run the full demo (build vector DB, run retrievers, then the RAG answer), use the provided scripts from the repo root.

PowerShell:

```powershell
./run_all.ps1
```

Bash / WSL / macOS:

```bash
./run_all.sh
```

## Notes

- The vector database is persisted under `chroma_course_notes_<provider>/`.
- `data/sample_notes.txt` contains the sample note chunks used to build the vector store.
