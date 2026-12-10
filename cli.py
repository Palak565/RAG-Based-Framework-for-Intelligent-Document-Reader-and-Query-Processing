"""Usage:
  python cli.py ingest ./my_docs report.pdf [--parser pypdf|docling|both]
  python cli.py ask "What are the intern's responsibilities?" [--parser pypdf|docling]
  python cli.py chat [--parser pypdf|docling]
  python cli.py compare "question"          # same question, answered from the pypdf and the docling index
  python cli.py parse-diff report.pdf       # parse one file with both parsers, save Markdown, print stats
"""
import argparse
import sys
import time

import rag


def show(res: dict) -> None:
    print(f"\n--- {res['parser']} ---\n{res['answer']}\n")
    for s in res["sources"]:
        print(f"  [{s['n']}] {s['where']}")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("cmd", choices=["ingest", "ask", "chat", "compare", "parse-diff"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--parser", choices=[*rag.PARSERS, "both"], default=rag.PARSER)
    ns = ap.parse_args()
    parsers = list(rag.PARSERS) if ns.parser == "both" else [ns.parser]
    try:
        if ns.cmd == "ingest":
            for parser in parsers:
                print(f"== {parser}")
                for name, status in rag.ingest(ns.args, parser).items():
                    print(f"{name}: {status}")
        elif ns.cmd == "ask":
            for parser in parsers:
                show(rag.ask(" ".join(ns.args), parser=parser))
        elif ns.cmd == "compare":
            for parser in rag.PARSERS:
                t0 = time.perf_counter()
                res = rag.ask(" ".join(ns.args), parser=parser)
                show(res)
                print(f"  ({time.perf_counter() - t0:.1f}s)")
        elif ns.cmd == "parse-diff":
            if len(ns.args) != 1:
                sys.exit("parse-diff takes exactly one file")
            for parser, st in rag.compare_parsers(ns.args[0]).items():
                print(f"{parser}: {st}")
            print("\nDiff the two saved files, e.g.: diff -u parse_out/<name>.pypdf.md parse_out/<name>.docling.md | less")
        else:
            print("Ask about your documents. Empty line to quit.")
            while q := input("> ").strip():
                for parser in parsers:
                    show(rag.ask(q, parser=parser))
    except Exception as e:
        sys.exit(f"Error: {e}\nIs Ollama running, and did you `ollama pull` both models (see README)?")


if __name__ == "__main__":
    main()
