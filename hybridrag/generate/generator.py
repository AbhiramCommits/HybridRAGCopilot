import json
import re
from typing import List, Protocol

from hybridrag.config import settings
from hybridrag.generate.prompts import PROMPTS
from hybridrag.models import Answer, Citation, FusedResult


class Generator(Protocol):
    def generate(self, query: str, candidates: List[FusedResult], prompt_version: str) -> Answer:
        ...

class TemplateGenerator:
    def generate(self, query: str, candidates: List[FusedResult], prompt_version: str = "v3_abstain_guard") -> Answer:
        # Check abstention threshold based on top score
        top_score = candidates[0].score if candidates else -999.0

        if not candidates or top_score < settings.ABSTAIN_THRESHOLD:
            text = f"I cannot answer this question based on the available internal documentation. The query '{query}' did not match any verified internal policy records with sufficient confidence. Please consult the HR, Finance, or Security department portals for further guidance."
            return Answer(
                text=text,
                citations=[],
                confidence=float(top_score),
                abstained=True,
                stage_timings={},
                prompt_version=prompt_version
            )

        # Build extractive answer from top spans with verifiable citations
        selected_candidates = candidates[:3]
        sentences = []
        citations = []
        char_cursor = 0

        for cand in selected_candidates:
            if not cand.chunk:
                continue
            chunk = cand.chunk
            content = chunk.content
            # extract first 2 sentences or snippet
            snippet_sentences = [s.strip() for s in content.split(".") if s.strip()]
            snippet = ". ".join(snippet_sentences[:2]) + "."

            if not snippet:
                continue

            sentence_text = f"According to {chunk.title} ({chunk.doc_id}), {snippet} "
            start_idx = char_cursor
            end_idx = start_idx + len(sentence_text)
            char_cursor = end_idx

            # Verify snippet occurs in chunk content
            if snippet in content:
                citations.append(Citation(
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    char_start=start_idx,
                    char_end=end_idx,
                    quoted_text=snippet
                ))
                sentences.append(sentence_text)

        if not sentences:
            text = "I cannot answer this question based on the available internal documentation due to lack of verifiable span matches."
            return Answer(
                text=text,
                citations=[],
                confidence=float(top_score),
                abstained=True,
                stage_timings={},
                prompt_version=prompt_version
            )

        text = "".join(sentences)
        # Calculate confidence from top score
        confidence = float(min(1.0, max(0.0, (top_score + 5.0) / 10.0)))

        return Answer(
            text=text,
            citations=citations,
            confidence=confidence,
            abstained=False,
            stage_timings={},
            prompt_version=prompt_version
        )

REPLY_FORMAT = """

Reply with JSON only:
{"answer": "...", "citations": [{"source": 1, "quote": "exact words from that source"}], "abstained": false}
Give at least one quote for every fact in the answer. Copy each quote word for word and keep it
short. If the sources do not contain the answer, set "abstained" to true and give no citations."""


class LanguageModelGenerator:
    """Asks a language model and keeps only the quotes that are really in the passages."""

    def ask(self, prompt: str) -> str:
        raise NotImplementedError

    def generate(self, query: str, candidates: List[FusedResult], prompt_version: str = "v3_abstain_guard") -> Answer:
        chunks = [c.chunk for c in candidates if c.chunk]
        context = "\n\n".join(
            f"[{n}] {' > '.join([c.title, *c.heading_path])}\n{c.content}" for n, c in enumerate(chunks, start=1)
        )
        prompt = PROMPTS[prompt_version].template.format(context=context, query=query)
        reply = self.ask(prompt + REPLY_FORMAT)
        found = re.search(r"\{.*\}", reply, re.DOTALL)
        try:
            data = json.loads(found[0] if found else reply)
            text, abstained = str(data["answer"]), bool(data.get("abstained", False))
            wanted = [(int(c["source"]), str(c["quote"])) for c in data.get("citations", [])]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise RuntimeError(f"The model did not reply with the expected JSON: {reply[:200]}") from error

        citations = []
        for source, quote in wanted:
            chunk = chunks[source - 1] if 0 < source <= len(chunks) else None
            span = find_quote(quote, chunk.content) if chunk else None
            if span:
                citations.append(Citation(
                    doc_id=chunk.doc_id,
                    chunk_id=chunk.chunk_id,
                    char_start=span[0],
                    char_end=span[1],
                    quoted_text=chunk.content[span[0]:span[1]]
                ))
        return Answer(
            text=text,
            citations=citations,
            # Share of the model's quotes that were found. Not a probability.
            confidence=len(citations) / len(wanted) if wanted else 0.0,
            abstained=abstained,
            rejected_citations=len(wanted) - len(citations),
            prompt_version=prompt_version
        )


def find_quote(quote: str, content: str) -> tuple[int, int] | None:
    """Position of a quote in a passage. Only spacing and letter case may differ."""
    words = [re.escape(word) for word in quote.split()]
    found = re.search(r"\s+".join(words), content, re.IGNORECASE) if words else None
    return found.span() if found else None


class AnthropicGenerator(LanguageModelGenerator):
    def __init__(self):
        if not settings.ANTHROPIC_API_KEY:
            raise RuntimeError("GENERATOR=anthropic needs ANTHROPIC_API_KEY")
        import anthropic

        self.client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)

    def ask(self, prompt: str) -> str:
        response = self.client.messages.create(
            model=settings.ANTHROPIC_MODEL,
            max_tokens=8000,
            messages=[{"role": "user", "content": prompt}],
        )
        if response.stop_reason != "end_turn":
            raise RuntimeError(f"The model stopped early: {response.stop_reason}")
        return "".join(block.text for block in response.content if block.type == "text")


class OpenAIGenerator(LanguageModelGenerator):
    """OpenAI, or any service with a compatible API."""

    def __init__(self):
        if not settings.OPENAI_API_KEY or not settings.OPENAI_MODEL:
            raise RuntimeError("GENERATOR=openai needs OPENAI_API_KEY and OPENAI_MODEL")
        import openai

        self.client = openai.OpenAI(api_key=settings.OPENAI_API_KEY, base_url=settings.OPENAI_BASE_URL)
        self.usage: list = []

    def ask(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            extra_body=settings.OPENAI_EXTRA_BODY or None,
        )
        self.usage.append(response.usage)
        return response.choices[0].message.content or ""


def get_generator() -> Generator:
    """The generator named in GENERATOR. Fails if its key is missing."""
    kinds = {"template": TemplateGenerator, "anthropic": AnthropicGenerator, "openai": OpenAIGenerator}
    if settings.GENERATOR not in kinds:
        raise RuntimeError(f"Unknown GENERATOR: {settings.GENERATOR}")
    return kinds[settings.GENERATOR]()
