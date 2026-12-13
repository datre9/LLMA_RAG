import argparse
import csv
import json
import re
import sys
from pathlib import Path

import rag


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "evaluation_dataset.jsonl"
DEFAULT_OUTPUT = BASE_DIR / "evaluation_results.csv"


def load_dataset(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Neplatny JSON na radku {line_number} souboru {path}: {exc}"
                ) from exc

            if not isinstance(row, dict) or not row.get("question"):
                raise ValueError(
                    f"Radek {line_number} musi obsahovat pole \"question\"."
                )
            rows.append(row)

    if not rows:
        raise ValueError(f"Testovaci sada je prazdna: {path}")
    return rows


def document_matches(doc, expected: dict) -> bool:
    metadata = doc.metadata

    if expected.get("expected_source"):
        if metadata.get("source") != expected["expected_source"]:
            return False
    if expected.get("expected_page") not in (None, ""):
        if metadata.get("page") != expected["expected_page"]:
            return False
    if expected.get("expected_chunk") not in (None, ""):
        if metadata.get("chunk") != expected["expected_chunk"]:
            return False
    return True


def parse_judge_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"LLM sudí nevrátilo JSON: {text[:300]}")

    try:
        result = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM sudí nevrátilo platný JSON: {text[:300]}") from exc

    score = result.get("score")
    if isinstance(score, bool):
        score = int(score)
    if score not in (0, 1, 0.0, 1.0):
        raise ValueError(f"Skóre musi byt 0 nebo 1: {result}")

    return {
        "score": int(score),
        "reason": str(result.get("reason", "")).strip(),
    }


def judge(question: str, answer: str, context: str) -> tuple[dict, dict]:
    judge_prompt = rag.PromptTemplate.from_template(
        """Budete hodnotit RAG odpoved. Vracujte pouze JSON bez markdownu.

Otazka:
{question}

Odpoved:
{answer}

Kontext:
{context}

1. Faithfulness: jsou vsechny podstatne tvrzeni odpovedi podlozena pouze kontextem?
2. Answer relevancy: odpovida odpoved na otazku?

Vracete:
{{"score": 0 nebo 1, "reason": "kratke zdvodneni"}}

Pro faithfulness nejdrive napiste "FAITHFULNESS":
Pro answer relevancy ve druhem JSON pak napiste "RELEVANCY".

Vysledek musi obsahovat dve samostatna JSON objekty oddelena znakem |:
{{"score": 0 nebo 1, "reason": "..."}}|{{"score": 0 nebo 1, "reason": "..."}}
"""
    )

    response = rag.llm.invoke(
        judge_prompt.format(
            question=question,
            answer=answer,
            context=context,
        )
    )
    text = getattr(response, "content", str(response))

    parts = text.split("|", 1)
    if len(parts) != 2:
        raise ValueError(f"Ocekaval jsem dve JSON hodnoty oddelene |: {text[:300]}")

    return parse_judge_json(parts[0]), parse_judge_json(parts[1])


def mean(values: list[float]) -> float | str:
    return sum(values) / len(values) if values else "Nevyhodnoceno"


def is_trap(row: dict) -> bool:
    return (
        row.get("is_trap") is True
        or str(row.get("type", "")).lower() in {"trap", "chytak", "nevim"}
    )


def detects_refusal(answer: str) -> bool:
    text = answer.lower()
    refusal_phrases = (
        "nevim",
        "nevím",
    )
    return any(phrase in text for phrase in refusal_phrases)


def evaluate(dataset: list[dict], k: int, use_judge: bool) -> tuple[list[dict], dict]:
    results = []

    recall_values = []
    precision_values = []
    reciprocal_ranks = []
    faithfulness_values = []
    relevancy_values = []
    trap_values = []

    for index, row in enumerate(dataset, start=1):
        question = row["question"]
        trap = is_trap(row)
        print(f"[{index}/{len(dataset)}] {question}")

        retrieved_docs = rag.hybrid_retriever.invoke(question)
        reranked_docs = rag.rerank_documents(
            {"question": question, "docs": retrieved_docs}
        )

        top_docs = reranked_docs[:k]
        expected = row

        matching_positions = [
            position
            for position, doc in enumerate(top_docs, start=1)
            if document_matches(doc, expected)
        ]

        has_expected_chunk = (
            not trap
            and any(expected.get(key) not in (None, "") for key in (
                "expected_source",
                "expected_page",
                "expected_chunk",
            ))
        )
        if has_expected_chunk:
            recall = 1.0 if matching_positions else 0.0
            precision = len(matching_positions) / len(top_docs) if top_docs else 0.0
            rr = 1.0 / matching_positions[0] if matching_positions else 0.0
        else:
            recall = ""
            precision = ""
            rr = ""

        context = rag.format_docs(top_docs)
        answer = (
            rag.prompt
            | rag.llm
            | rag.StrOutputParser()
        ).invoke(
            {
                "context": context,
                "question": question,
                "chat_history": "(Žádná předchozí konverzace)",
            }
        )

        if trap:
            trap_correct = 1 if detects_refusal(answer) else 0
            trap_values.append(float(trap_correct))
            faithfulness = {"score": "", "reason": "Polozka je oznacena jako chytak"}
            relevancy = {"score": "", "reason": "Polozka je oznacena jako chytak"}
        elif use_judge:
            try:
                faithfulness, relevancy = judge(question, answer, context)
            except ValueError as exc:
                print(f"  LLM sudí selhalo: {exc}")
                faithfulness = {"score": "", "reason": str(exc)}
                relevancy = {"score": "", "reason": str(exc)}
        else:
            faithfulness = {"score": "", "reason": "LLM sudí nebylo spusteno"}
            relevancy = {"score": "", "reason": "LLM sudí nebylo spusteno"}

        if not trap and isinstance(faithfulness["score"], int):
            faithfulness_values.append(float(faithfulness["score"]))
        if not trap and isinstance(relevancy["score"], int):
            relevancy_values.append(float(relevancy["score"]))
        if isinstance(recall, float):
            recall_values.append(recall)
        if isinstance(precision, float):
            precision_values.append(precision)
        if isinstance(rr, float):
            reciprocal_ranks.append(rr)

        result = {
            "question": question,
            "type": "chytak" if trap else "normalni",
            "trap_answer_correct": trap_correct if trap else "",
            "answer": answer,
            "reference_answer": row.get("reference_answer", ""),
            "expected_source": row.get("expected_source", ""),
            "expected_page": row.get("expected_page", ""),
            "expected_chunk": row.get("expected_chunk", ""),
            "retrieved_sources": " | ".join(
                f"{doc.metadata.get('source')}:s.{doc.metadata.get('page')}:c.{doc.metadata.get('chunk')}"
                for doc in top_docs
            ),
            f"recall_at_{k}": recall,
            f"precision_at_{k}": precision,
            f"mrr_at_{k}": rr,
            "faithfulness": faithfulness["score"],
            "faithfulness_reason": faithfulness["reason"],
            "answer_relevancy": relevancy["score"],
            "answer_relevancy_reason": relevancy["reason"],
        }
        results.append(result)

    summary = {
        f"recall_at_{k}": mean(recall_values),
        f"precision_at_{k}": mean(precision_values),
        f"mrr_at_{k}": mean(reciprocal_ranks),
        "faithfulness": mean(faithfulness_values),
        "answer_relevancy": mean(relevancy_values),
        "trap_accuracy": mean(trap_values),
        "trap_questions": len(trap_values),
        "evaluated_questions": len(results),
    }
    return results, summary


def write_csv(path: Path, results: list[dict]) -> None:
    if not results:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluace hybridního a rerankovaného RAG."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="JSONL testovaci sada.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Vystupni CSV.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=rag.FINAL_K,
        help="Kolik finalnich chunky hodnotit.",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="Pouzit stejny LLM model take jako sudicho.",
    )
    args = parser.parse_args()

    if args.k < 1:
        print("Chyba: --k musi byt alespon 1.", file=sys.stderr)
        return 2
    if args.k > rag.FINAL_K:
        print(
            f"Chyba: existujici reranker vraci maximalne {rag.FINAL_K} dokumentu.",
            file=sys.stderr,
        )
        return 2

    try:
        dataset = load_dataset(args.dataset)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Chyba: {exc}", file=sys.stderr)
        return 2

    results, summary = evaluate(dataset, args.k, args.judge)
    write_csv(args.output, results)

    print("\nSouhrn:")
    for name, value in summary.items():
        if isinstance(value, float):
            print(f"  {name}: {value:.3f}")
        else:
            print(f"  {name}: {value}")
    print(f"\nVysledky: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
