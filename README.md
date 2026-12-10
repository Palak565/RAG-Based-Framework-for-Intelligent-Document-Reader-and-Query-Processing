# RAG Based Framework for Intelligent Document Reader and Query Processing 

PDF / Word (.docx) / .txt / .md / .csv -> split -> Ollama embeddings -> Chroma -> top-5 chunks -> Ollama LLM answer with [n] citations.

## Setup
1. Install Ollama from https://ollama.com, then pull two models:
   ```bash
   ollama pull qwen2.5:7b          # answers (~5 GB; low RAM: qwen2.5:3b and set LLM_MODEL=qwen2.5:3b)
   ollama pull nomic-embed-text    # embeddings (~270 MB)
   ```
2. Install Python packages (Python 3.10+):
   ```bash
   python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Use
```bash
python cli.py ingest ./my_docs            # a folder (searched recursively) or individual files
python cli.py ask "What are the intern's responsibilities?"
python cli.py chat                        # keep asking questions
```

## Comparing PyPDF vs Docling
Each parser has its own Chroma collection, so you can index the same files both ways and compare.
```bash
python cli.py ingest ./my_docs --parser both        # index with pypdf AND docling
python cli.py compare "What does the pricing table say?"   # same question, answered from each index
python cli.py parse-diff report.pdf                 # saves parse_out/report.pypdf.md + report.docling.md, prints stats
```

## Notes
- Re-ingesting a file replaces its old chunks (no duplicates).
- Changing `EMBED_MODEL` requires deleting `./chroma_db` and re-ingesting.
- Old `.doc` files are not supported: open in Word/LibreOffice and save as `.docx`.
