
import csv
import time
from datetime import datetime

import rag


def run_comparison():
    questions = []

    print("\n========== RAG COMPARISON TESTING ==========")
    print("Enter your questions one by one.")
    print("Type 'done' when you have entered all questions.\n")

    while True:
        question = input(f"Question {len(questions) + 1}: ").strip()

        if question.lower() == "done":
            break

        if question:
            questions.append(question)

    if not questions:
        print("No questions entered. Exiting.")
        return

    results = []

    for index, question in enumerate(questions, start=1):

        print(f"\n{'=' * 60}")
        print(f"QUESTION {index}: {question}")
        print("=" * 60)

        row = {
            "Question": question,
            "PyPDF Answer": "",
            "Docling Answer": "",
            "PyPDF Sources": "",
            "Docling Sources": "",
            "PyPDF Time (seconds)": "",
            "Docling Time (seconds)": "",
            "Status": "Success"
        }

        for parser in rag.PARSERS:

            print(f"\nRunning {parser}...")

            try:
                start_time = time.perf_counter()

                res = rag.ask(question, parser=parser)

                elapsed = round(time.perf_counter() - start_time, 2)

                row[f"{parser.capitalize()} Answer"] = res["answer"]

                sources = [
                    source["where"]
                    for source in res.get("sources", [])
                ]

                row[f"{parser.capitalize()} Sources"] = " | ".join(sources)

                row[f"{parser.capitalize()} Time (seconds)"] = elapsed

                print(f"\n--- {parser.upper()} ANSWER ---")
                print(res["answer"])
                print(f"\nTime taken: {elapsed} seconds")

            except Exception as e:
                row[f"{parser.capitalize()} Answer"] = f"ERROR: {str(e)}"
                row["Status"] = "Partial Failure"

                print(f"Error in {parser}: {e}")

        results.append(row)

    # Save all results in one CSV file
    filename = f"comparison_results_{datetime.now():%Y%m%d_%H%M%S}.csv"

    fieldnames = [
        "Question",
        "PyPDF Answer",
        "Docling Answer",
        "PyPDF Sources",
        "Docling Sources",
        "PyPDF Time (seconds)",
        "Docling Time (seconds)",
        "Status"
    ]

    with open(filename, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 60)
    print("TESTING COMPLETED!")
    print(f"Total questions: {len(questions)}")
    print(f"Results saved in: {filename}")
    print("=" * 60)


if __name__ == "__main__":
    run_comparison()
