"""Basic RAG with LangChain: load files -> split -> embed (Ollama) -> Chroma -> retrieve -> answer (Ollama)."""
import hashlib
import os
import time
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import CSVLoader, Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
DB_DIR = os.getenv("DB_DIR", "./chroma_db")
TOP_K = int(os.getenv("TOP_K", "5"))
PARSER = os.getenv("PARSER", "pypdf")  
PARSERS = ("pypdf", "docling")

COLLECTIONS = {"pypdf": "docs", "docling": "docs_docling"}

LOADERS = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
    ".csv": CSVLoader,
}

DOCLING_EXTS = {".pdf", ".docx"}

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the numbered sources below.\n"
     "Cite sources like [1] or [2][3]. If the sources do not contain the answer, say you don't know. "
     "Do not use outside knowledge.\n\nSources:\n{context}"),
    ("human", "{question}"),
])


def _check_parser(parser: str) -> str:
    if parser not in PARSERS:
        raise ValueError(f"Unknown parser '{parser}'. Choose from: {', '.join(PARSERS)}")
    return parser


def vectorstore(parser: str = PARSER) -> Chroma:
    return Chroma(
        collection_name=COLLECTIONS[_check_parser(parser)],
        embedding_function=OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_HOST),
        persist_directory=DB_DIR,
    )


_converter = None


def _docling_converter():
    """Build Docling's converter once; creating it loads the layout/table models."""
    global _converter
    if _converter is None:
        from docling.document_converter import DocumentConverter  
        _converter = DocumentConverter()
    return _converter


def load_docling(path: Path) -> list[Document]:
    """Parse with Docling and return Markdown, one Document per page (so citations still show page numbers)."""
    doc = _docling_converter().convert(str(path)).document
    pages = sorted(doc.pages)  
    if not pages:
        return [Document(page_content=doc.export_to_markdown(), metadata={})]
    out = []
    for n in pages:
        md = doc.export_to_markdown(page_no=n)
        if md.strip():
            out.append(Document(page_content=md, metadata={"page": n - 1}))  # 0-based, like PyPDFLoader
    return out


def load_file(path: Path, parser: str = PARSER):
    if _check_parser(parser) == "docling" and path.suffix.lower() in DOCLING_EXTS:
        docs = load_docling(path)
    else:
        loader_cls = LOADERS.get(path.suffix.lower())
        if loader_cls is None:
            raise ValueError(f"Unsupported file type '{path.suffix}'. Supported: {', '.join(LOADERS)}")
        kwargs = {"encoding": "utf-8", "autodetect_encoding": True} if loader_cls is TextLoader else {}
        docs = loader_cls(str(path), **kwargs).load()
    for d in docs:
        d.metadata["source"] = path.name
    return docs


def ingest(paths: list[str], parser: str = PARSER) -> dict:
    """Index files or folders with one parser. Re-ingesting a file replaces its old chunks instead of duplicating them."""
    files: list[Path] = []
    for p in map(Path, paths):
        files += [f for f in sorted(p.rglob("*")) if f.suffix.lower() in LOADERS] if p.is_dir() else [p]

    vs = vectorstore(parser)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150, add_start_index=True)
    report = {}
    for f in files:
        t0 = time.perf_counter()
        try:
            chunks = splitter.split_documents(load_file(f, parser))
        except Exception as e:  
            report[f.name] = f"SKIPPED: {e}"
            continue
        chunks = [c for c in chunks if c.page_content.strip()]
        if not chunks:
            report[f.name] = "SKIPPED: no text found" + (" (scanned PDF? try the docling parser, it OCRs)" if parser == "pypdf" else "")
            continue
        old = vs.get(where={"source": f.name})["ids"]
        if old:
            vs.delete(ids=old)
        ids = [hashlib.sha1(f"{f.name}:{i}".encode()).hexdigest() for i in range(len(chunks))]
        vs.add_documents(chunks, ids=ids)
        report[f.name] = f"{len(chunks)} chunks in {time.perf_counter() - t0:.1f}s"
    return report


def _label(doc) -> str:
    page = doc.metadata.get("page")  
    return f"{doc.metadata.get('source', '?')}" + (f", p.{page + 1}" if page is not None else "")


def ask(question: str, source: str | None = None, parser: str = PARSER) -> dict:
    """Retrieve top chunks (optionally from one file) and answer with citations."""
    search_kwargs = {"k": TOP_K}
    if source:
        search_kwargs["filter"] = {"source": source}
    docs = vectorstore(parser).as_retriever(search_kwargs=search_kwargs).invoke(question)
    if not docs:
        return {"parser": parser, "answer": f"Nothing indexed with the {parser} parser yet.", "sources": []}

    context = "\n\n".join(f"[{i}] ({_label(d)})\n{d.page_content}" for i, d in enumerate(docs, 1))
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_HOST, temperature=0.1, num_ctx=8192)
    answer = (PROMPT | llm | StrOutputParser()).invoke({"context": context, "question": question})
    return {
        "parser": parser,
        "answer": answer,
        "sources": [{"n": i, "where": _label(d), "text": d.page_content[:200]} for i, d in enumerate(docs, 1)],
    }


def compare_parsers(path: str, out_dir: str = "./parse_out") -> dict:
    """Parse one file with every parser, save each result as Markdown/text, and return simple stats to compare."""
    p = Path(path)
    Path(out_dir).mkdir(exist_ok=True)
    stats = {}
    for parser in PARSERS:
        t0 = time.perf_counter()
        try:
            docs = load_file(p, parser)
        except Exception as e:
            stats[parser] = {"error": str(e)}
            continue
        text = "\n\n".join(f"<!-- page {d.metadata['page'] + 1} -->\n{d.page_content}" if "page" in d.metadata
                           else d.page_content for d in docs)
        out = Path(out_dir) / f"{p.stem}.{parser}.md"
        out.write_text(text, encoding="utf-8")
        lines = text.splitlines()
        stats[parser] = {
            "seconds": round(time.perf_counter() - t0, 1),
            "pages": len(docs),
            "chars": len(text),
            "headings": sum(l.startswith("#") for l in lines),
            "table_rows": sum(l.lstrip().startswith("|") for l in lines),
            "file": str(out),
        }
    return stats
