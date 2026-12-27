"""Switch off one search at a time and score hybrid_rerank on the real corpus.

    CORPUS=real python -m hybridrag.eval.ablation
"""

import json
from pathlib import Path

import yaml

from hybridrag.eval.real import QUESTIONS, mean, score_retrieval
from hybridrag.retrieval.hybrid import HybridRetriever

OUT = Path("results/ablation.json")


class Off:
    def search(self, query: str, k: int = 30) -> list:
        return []


def score(retriever: HybridRetriever, questions: list[dict]) -> dict:
    rows = []
    for question in questions:
        results, _ = retriever.retrieve(question["q"], k_out=10)
        rows.append(score_retrieval(question, [r.chunk.doc_id for r in results if r.chunk]))
    return {name: mean([row[name] for row in rows]) for name in ("recall_at_5", "reciprocal_rank")}


def main() -> None:
    questions = [q for q in yaml.safe_load(QUESTIONS.read_text()) if q["gold"]]
    retriever = HybridRetriever()
    report = {"all three": score(retriever, questions)}
    for name in ("dense", "bm25", "structured"):
        search = getattr(retriever, name)
        setattr(retriever, name, Off())
        report[f"without {name}"] = score(retriever, questions)
        setattr(retriever, name, search)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
