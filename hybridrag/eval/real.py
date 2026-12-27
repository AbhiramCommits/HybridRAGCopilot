"""Score retrieval, answers and citations on the real corpus.

    CORPUS=real python -m hybridrag.eval.real --out results/real.json

Add GENERATOR=openai and a key to generate answers, and --judge MODEL to have a second model
check that every claim is supported. Without them only retrieval is scored.
"""

import argparse
import json
import re
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from hybridrag.config import settings
from hybridrag.retrieval.hybrid import HybridRetriever

QUESTIONS = Path("data/real/questions.yaml")
MODES = ["dense", "bm25", "structured", "hybrid", "hybrid_rerank"]
GROUPS = {"H": "handbook", "R": "rates", "B": "both", "U": "no answer"}

JUDGE = """Check whether an answer is supported by its sources. Do not use other knowledge.

Question: {question}

Answer: {answer}

Sources:
{sources}

List each factual claim in the answer and say whether the sources support it. Reply with JSON only:
{{"claims": [{{"claim": "...", "reason": "...", "supported": true}}]}}"""


def hit(gold: str, documents: list[str]) -> bool:
    return any(option in documents for option in gold.split(" | "))


def score_retrieval(question: dict, documents: list[str]) -> dict:
    """``documents`` holds the page or rate of each passage, best first."""
    gold = question["gold"]
    ranks = [i for i, doc in enumerate(documents, start=1) if any(hit(g, [doc]) for g in gold)]
    return {
        "recall_at_5": sum(hit(g, documents[:5]) for g in gold) / len(gold),
        "recall_at_10": sum(hit(g, documents[:10]) for g in gold) / len(gold),
        "reciprocal_rank": 1 / ranks[0] if ranks else 0.0,
    }


def score_answer(question: dict, answer) -> dict:
    gold = question["gold"]
    right = answer.abstained if not gold else not answer.abstained and all(
        re.search(pattern, answer.text, re.IGNORECASE) for pattern in question["expect"]
    )
    return {
        "right": bool(right),
        "abstained": answer.abstained,
        "quotes_given": len(answer.citations) + answer.rejected_citations,
        "quotes_found": len(answer.citations),
        "quotes_from_gold": sum(any(hit(g, [c.doc_id]) for g in gold) for c in answer.citations),
    }


def judge_claims(client, model: str, question: str, answer: str, chunks: list) -> list[dict]:
    sources = "\n\n".join(f"{c.title}\n{c.content}" for c in chunks)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": JUDGE.format(question=question, answer=answer, sources=sources),
            }
        ],
        response_format={"type": "json_object"},
        extra_body=settings.OPENAI_EXTRA_BODY or None,
    )
    return json.loads(response.choices[0].message.content)["claims"], response.usage


def tokens(usage: list) -> dict:
    total: Counter = Counter()
    for row in usage:
        cached = getattr(row.prompt_tokens_details, "cached_tokens", 0) or 0
        total["cached"] += cached
        total["input"] += row.prompt_tokens - cached
        total["output"] += row.completion_tokens
    return dict(total)


def mean(values: list) -> float:
    return round(statistics.mean(values), 3) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", default=MODES)
    parser.add_argument("--answer-modes", nargs="*", default=["dense", "bm25", "hybrid_rerank"])
    parser.add_argument("--judge", help="model that checks the claims of the last answer mode")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--min-recall", type=float, help="fail if hybrid_rerank recall@5 is lower")
    args = parser.parse_args()

    questions = yaml.safe_load(QUESTIONS.read_text())
    retriever = HybridRetriever()
    retriever.retrieve("warm up", k_out=10)
    found: dict = {}
    report: dict = {
        "chunk_words": settings.CHUNK_WORDS,
        "passages": len(retriever.dense.chunks),
        "retrieval": {},
        "answers": {},
    }
    for mode in args.modes:
        rows, times = [], []
        for question in questions:
            started = time.perf_counter()
            results, _ = retriever.retrieve(question["q"], k_out=10, mode=mode)
            times.append(1000 * (time.perf_counter() - started))
            found[mode, question["id"]] = [r.chunk for r in results if r.chunk]
            if question["gold"]:
                documents = [chunk.doc_id for chunk in found[mode, question["id"]]]
                rows.append({"id": question["id"], **score_retrieval(question, documents)})
        report["retrieval"][mode] = {
            name: mean([row[name] for row in rows])
            for name in ("recall_at_5", "recall_at_10", "reciprocal_rank")
        } | {
            "recall_at_5_by_group": {
                GROUPS[group]: mean([r["recall_at_5"] for r in rows if r["id"][0] == group])
                for group in "HRB"
            },
            "p50_ms": round(statistics.median(times), 1),
            "missed": [row["id"] for row in rows if row["recall_at_5"] < 1],
        }

    if settings.GENERATOR != "template":
        from hybridrag.generate.generator import get_generator
        from hybridrag.models import FusedResult

        report["model"] = settings.OPENAI_MODEL or settings.ANTHROPIC_MODEL
        for mode in args.answer_modes:
            generator = get_generator()

            def ask(question: dict, mode=mode, generator=generator) -> dict:
                chunks = found[mode, question["id"]][:5]
                passages = [
                    FusedResult(chunk_id=c.chunk_id, score=1.0, rank=i, chunk=c)
                    for i, c in enumerate(chunks, start=1)
                ]
                started = time.perf_counter()
                answer = generator.generate(question["q"], passages)
                seconds = time.perf_counter() - started
                return {
                    "id": question["id"],
                    "question": question["q"],
                    "answer": answer.text,
                    "citations": [
                        {"doc_id": c.doc_id, "quote": c.quoted_text} for c in answer.citations
                    ],
                    "seconds": round(seconds, 2),
                    **score_answer(question, answer),
                }

            with ThreadPoolExecutor(args.workers) as pool:
                rows = list(pool.map(ask, questions))
            answerable = [row for row in rows if row["id"][0] != "U"]
            unanswerable = [row for row in rows if row["id"][0] == "U"]
            summary = {
                "right_by_group": {
                    name: [
                        sum(row["right"] for row in rows if row["id"][0] == group),
                        sum(row["id"][0] == group for row in rows),
                    ]
                    for group, name in GROUPS.items()
                },
                "abstained_but_answerable": sum(row["abstained"] for row in answerable),
                "answered_but_no_answer_exists": sum(not row["abstained"] for row in unanswerable),
                "quotes_given": sum(row["quotes_given"] for row in rows),
                "quotes_found_in_passage": sum(row["quotes_found"] for row in rows),
                "quotes_from_a_right_source": sum(row["quotes_from_gold"] for row in answerable),
                "p50_seconds": statistics.median(row["seconds"] for row in rows),
                "tokens": tokens(getattr(generator, "usage", [])),
            }
            if args.judge and mode == args.answer_modes[-1]:

                def check(row: dict, mode=mode, generator=generator) -> tuple:
                    chunks = found[mode, row["id"]][:5]
                    return judge_claims(
                        generator.client, args.judge, row["question"], row["answer"], chunks
                    )

                given = [row for row in rows if not row["abstained"]]
                with ThreadPoolExecutor(args.workers) as pool:
                    checks = list(pool.map(check, given))
                for row, (claims, _) in zip(given, checks):
                    row["claims"] = claims
                claims = [claim for claims, _ in checks for claim in claims]
                summary["judge"] = args.judge
                summary["claims"] = len(claims)
                summary["claims_supported"] = sum(bool(c["supported"]) for c in claims)
                summary["judge_tokens"] = tokens([usage for _, usage in checks])
            report["answers"][mode] = {"summary": summary, "rows": rows}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["retrieval"], indent=1))
    for mode, result in report["answers"].items():
        print(mode, json.dumps(result["summary"]))
        for row in result["rows"]:
            if not row["right"]:
                print("  wrong:", row["id"], row["answer"][:200].replace("\n", " "))
    recall = report["retrieval"].get("hybrid_rerank", {}).get("recall_at_5", 0.0)
    if args.min_recall is not None and recall < args.min_recall:
        raise SystemExit(f"recall@5 is {recall}, below {args.min_recall}")


if __name__ == "__main__":
    main()
