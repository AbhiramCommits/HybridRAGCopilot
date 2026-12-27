import json

import pandas as pd
import pytest
import yaml

from hybridrag.config import settings
from hybridrag.eval.real import QUESTIONS, score_answer, score_retrieval
from hybridrag.generate.generator import (
    LanguageModelGenerator,
    TemplateGenerator,
    find_quote,
    get_generator,
)
from hybridrag.ingest.pipeline import index_text, load_encoder, tokenize
from hybridrag.ingest.rates import load_rate_chunks, load_rates
from hybridrag.models import Answer, Chunk, Citation, FusedResult, RetrievalResult
from hybridrag.retrieval import hybrid
from hybridrag.retrieval.rates import RateRetriever, find_month


def passage(number: int = 1, content: str = "Vouchers are due within five days.") -> Chunk:
    return Chunk(
        chunk_id=f"c{number}", doc_id=f"d{number}", title="Travel", category="", department="",
        effective_date="", owner="", sensitivity="", heading_path=["After the trip", "Vouchers"],
        content=content,
    )


def fused(*chunks: Chunk) -> list[FusedResult]:
    return [FusedResult(chunk_id=c.chunk_id, score=1.0, rank=i, chunk=c) for i, c in enumerate(chunks, 1)]


class FakeModel(LanguageModelGenerator):
    def __init__(self, reply):
        self.reply = reply if isinstance(reply, str) else json.dumps(reply)
        self.prompt = ""

    def ask(self, prompt: str) -> str:
        self.prompt = prompt
        return self.reply


# Generation


@pytest.mark.parametrize("kind, key", [("anthropic", "ANTHROPIC_API_KEY"), ("openai", "OPENAI_API_KEY")])
def test_a_missing_key_is_an_error(monkeypatch, kind, key):
    monkeypatch.setattr(settings, "GENERATOR", kind)
    monkeypatch.setattr(settings, key, "")
    with pytest.raises(RuntimeError, match=key):
        get_generator()


def test_the_template_is_used_only_when_asked_for(monkeypatch):
    monkeypatch.setattr(settings, "GENERATOR", "template")
    assert isinstance(get_generator(), TemplateGenerator)
    monkeypatch.setattr(settings, "GENERATOR", "something else")
    with pytest.raises(RuntimeError, match="Unknown"):
        get_generator()


def test_made_up_quotes_are_dropped_and_counted():
    model = FakeModel({
        "answer": "Five days.",
        "citations": [
            {"source": 1, "quote": "due within  FIVE days"},
            {"source": 1, "quote": "due within ten days"},
            {"source": 7, "quote": "five days"},
        ],
    })
    answer = model.generate("When are vouchers due?", fused(passage()))
    assert [c.quoted_text for c in answer.citations] == ["due within five days"]
    assert answer.rejected_citations == 2
    assert answer.confidence == pytest.approx(1 / 3)
    assert "Travel > After the trip > Vouchers" in model.prompt


@pytest.mark.parametrize("reply", ["Five days.", "{}", '{"answer": "x", "citations": [{"quote": "y"}]}'])
def test_a_reply_that_is_not_the_agreed_json_is_an_error(reply):
    with pytest.raises(RuntimeError, match="JSON"):
        FakeModel(reply).generate("When?", fused(passage()))


def test_find_quote_gives_the_position_in_the_passage():
    text = "Rates (M&IE) are $86.\nPer day."
    start, end = find_quote("(m&ie) are $86. per day", text)
    assert text[start:end] == "(M&IE) are $86.\nPer day"
    assert find_quote("", text) is None


# Indexing


def test_tokenize_drops_punctuation_but_keeps_numbers():
    assert tokenize("What's the M&IE rate? $1,250.50, (FY2027).") == [
        "what's", "the", "m&ie", "rate", "1,250.50", "fy2027",
    ]


def test_headings_are_searchable():
    assert index_text(passage()).startswith("Travel > After the trip > Vouchers\n")


def test_stored_passages_can_be_read_back(tmp_path):
    path = tmp_path / "chunks.parquet"
    chunks = [passage(1), passage(2).model_copy(update={"heading_path": []})]
    pd.DataFrame([c.model_dump() for c in chunks]).to_parquet(path, index=False)
    assert [Chunk(**row) for _, row in pd.read_parquet(path).iterrows()] == chunks


def test_a_missing_lora_adapter_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "LORA_MODEL_PATH", str(tmp_path / "none"))
    with pytest.raises(FileNotFoundError, match="train-lora"):
        load_encoder("lora")


# SQL search over the travel rates


@pytest.fixture(scope="module")
def rates() -> RateRetriever:
    assert load_rates() == 642
    return RateRetriever()


@pytest.mark.parametrize("query, month", [
    ("a hotel in May", 5), ("may I book a hotel?", None), ("rates for DECEMBER", 12), ("Augusta", None),
])
def test_find_month(query, month):
    assert find_month(query) == month


@pytest.mark.parametrize("query, rate, price", [
    ("Lodging rate for Portland, Maine in August?", "RATE-ME-PORTLAND-3", "$216"),
    ("Lodging rate for Portland, Oregon in August?", "RATE-OR-PORTLAND-1", "$161"),
    ("Hotel in Key West in February", "RATE-FL-KEY-WEST-3", "$452"),
    ("Lodging rate in Smallville", "RATE-STANDARD-RATE-1", "$113"),
])
def test_place_state_and_month_pick_the_rate(rates, query, rate, price):
    best = rates.search(query)[0]
    assert best.chunk_id == rate
    assert price in best.chunk.content


def test_questions_about_other_things_get_no_rates(rates):
    assert rates.search("How do I join a Slack channel in Denver?") == []


def test_every_expected_rate_exists(rates):
    known = {chunk.doc_id for chunk in load_rate_chunks()}
    questions = yaml.safe_load(QUESTIONS.read_text())
    gold = {g for q in questions for g in q["gold"] if g.startswith("RATE-")}
    assert len(questions) == 40
    assert gold and gold <= known


# Fusion and reranking


def test_the_reranker_reads_more_passages_than_are_returned():
    class Search:
        def search(self, query, k):
            return [
                RetrievalResult(chunk_id=f"c{i}", doc_id=f"d{i}", score=1 / i, retriever_name="x", chunk=passage(i))
                for i in range(1, k + 1)
            ]

    class Nothing:
        def search(self, query, k):
            return []

    class Reranker:
        def rerank(self, query, candidates, top_n):
            self.read = len(candidates)
            return candidates[::-1][:top_n]

    retriever = hybrid.HybridRetriever.__new__(hybrid.HybridRetriever)
    retriever.dense, retriever.bm25, retriever.structured = Search(), Nothing(), Nothing()
    retriever.reranker = Reranker()
    results, _ = retriever.retrieve("q", k_out=5)
    assert retriever.reranker.read == hybrid.RERANK_POOL
    assert [r.chunk_id for r in results] == ["c20", "c19", "c18", "c17", "c16"]


# Scoring


def test_recall_counts_each_needed_source_once():
    question = {"gold": ["a | b", "c"]}
    scores = score_retrieval(question, ["x", "b", "a", "y", "z", "c"])
    assert scores == {"recall_at_5": 0.5, "recall_at_10": 1.0, "reciprocal_rank": 0.5}


def test_an_answer_needs_every_expected_fact():
    question = {"gold": ["a", "b"], "expect": [r"\b419\b", "five"]}
    quote = Citation(doc_id="a", chunk_id="c1", char_start=0, char_end=1, quoted_text="x")

    def right(text, abstained=False, question=question):
        answer = Answer(text=text, citations=[quote], confidence=1, abstained=abstained, prompt_version="v")
        return score_answer(question, answer)["right"]

    assert right("$419 a night, within Five days")
    assert not right("$419 a night")
    assert not right("$419, five", abstained=True)
    assert right("I cannot answer", abstained=True, question={"gold": []})
    assert not right("$200", question={"gold": []})
