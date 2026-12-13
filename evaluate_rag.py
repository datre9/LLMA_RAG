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


def expected_chunk_ids(row: dict) -> set[tuple[str, int, int]]:
    chunks = row.get("expected_chunks")
    if chunks is None:
        legacy_chunk = row.get("expected_chunk")
        if legacy_chunk in (None, ""):
            return set()
        chunks = [
            {
                "source": row.get("expected_source"),
                "page": row.get("expected_page"),
                "chunk": legacy_chunk,
            }
        ]

    if not isinstance(chunks, list):
        raise ValueError('"expected_chunks" musi být seznam.')

    chunk_ids = set()
    for index, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk {index} musí být objekt.")

        source = chunk.get("source")
        page = chunk.get("page")
        chunk_number = chunk.get("chunk")
        if (
            not isinstance(source, str)
            or not source
            or not isinstance(page, int)
            or isinstance(page, bool)
            or not isinstance(chunk_number, int)
            or isinstance(chunk_number, bool)
        ):
            raise ValueError(
                f"Chunk {index} musí obsahovat source, celočíselné page a chunk."
            )
        chunk_ids.add((source, page, chunk_number))
    return chunk_ids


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
            try:
                expected_chunk_ids(row)
            except ValueError as exc:
                raise ValueError(
                    f"Neplatné označení chunků na řádku {line_number} souboru "
                    f"{path}: {exc}"
                ) from exc
            rows.append(row)

    if not rows:
        raise ValueError(f"Testovaci sada je prazdna: {path}")
    return rows


def retrieval_metrics(
    docs: list,
    expected: dict,
    *,
    include_chunk: bool,
) -> tuple[float | str, float | str, float | str]:
    chunk_ids = expected_chunk_ids(expected)
    if include_chunk:
        target_ids = chunk_ids
    elif chunk_ids:
        target_ids = {(source, page) for source, page, _ in chunk_ids}
    elif (
        expected.get("expected_source") not in (None, "")
        and expected.get("expected_page") not in (None, "")
    ):
        target_ids = {(expected["expected_source"], expected["expected_page"])}
    else:
        target_ids = set()

    if not target_ids:
        return "", "", ""

    def identity(doc):
        metadata = doc.metadata
        if include_chunk:
            return (
                metadata.get("source"),
                metadata.get("page"),
                metadata.get("chunk"),
            )
        return metadata.get("source"), metadata.get("page")

    doc_ids = [identity(doc) for doc in docs]
    matching_positions = [
        position
        for position, doc_id in enumerate(doc_ids, start=1)
        if doc_id in target_ids
    ]
    retrieved_target_ids = set(doc_ids).intersection(target_ids)
    recall = len(retrieved_target_ids) / len(target_ids)
    precision = len(matching_positions) / len(docs) if docs else 0.0
    reciprocal_rank = 1.0 / matching_positions[0] if matching_positions else 0.0
    return recall, precision, reciprocal_rank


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

    page_recall_values = []
    page_precision_values = []
    page_reciprocal_ranks = []
    chunk_recall_values = []
    chunk_precision_values = []
    chunk_reciprocal_ranks = []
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

        page_recall, page_precision, page_rr = retrieval_metrics(
            top_docs,
            expected,
            include_chunk=False,
        ) if not trap else ("", "", "")
        chunk_recall, chunk_precision, chunk_rr = retrieval_metrics(
            top_docs,
            expected,
            include_chunk=True,
        ) if not trap else ("", "", "")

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
        if isinstance(page_recall, float):
            page_recall_values.append(page_recall)
        if isinstance(page_precision, float):
            page_precision_values.append(page_precision)
        if isinstance(page_rr, float):
            page_reciprocal_ranks.append(page_rr)
        if isinstance(chunk_recall, float):
            chunk_recall_values.append(chunk_recall)
        if isinstance(chunk_precision, float):
            chunk_precision_values.append(chunk_precision)
        if isinstance(chunk_rr, float):
            chunk_reciprocal_ranks.append(chunk_rr)

        result = {
            "question": question,
            "type": "chytak" if trap else "normalni",
            "trap_answer_correct": trap_correct if trap else "",
            "answer": answer,
            "reference_answer": row.get("reference_answer", ""),
            "expected_source": row.get("expected_source", ""),
            "expected_page": row.get("expected_page", ""),
            "expected_chunks": json.dumps(
                row.get("expected_chunks", []),
                ensure_ascii=False,
            ),
            "retrieved_sources": " | ".join(
                f"{doc.metadata.get('source')}:s.{doc.metadata.get('page')}:c.{doc.metadata.get('chunk')}"
                for doc in top_docs
            ),
            f"page_recall_at_{k}": page_recall,
            f"page_precision_at_{k}": page_precision,
            f"page_mrr_at_{k}": page_rr,
            f"chunk_recall_at_{k}": chunk_recall,
            f"chunk_precision_at_{k}": chunk_precision,
            f"chunk_mrr_at_{k}": chunk_rr,
            "faithfulness": faithfulness["score"],
            "faithfulness_reason": faithfulness["reason"],
            "answer_relevancy": relevancy["score"],
            "answer_relevancy_reason": relevancy["reason"],
        }
        results.append(result)

    summary = {
        f"page_recall_at_{k}": mean(page_recall_values),
        f"page_precision_at_{k}": mean(page_precision_values),
        f"page_mrr_at_{k}": mean(page_reciprocal_ranks),
        f"chunk_recall_at_{k}": mean(chunk_recall_values),
        f"chunk_precision_at_{k}": mean(chunk_precision_values),
        f"chunk_mrr_at_{k}": mean(chunk_reciprocal_ranks),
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
