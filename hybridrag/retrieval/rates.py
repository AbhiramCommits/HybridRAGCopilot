"""Find travel rates with SQL: the place, the state and the month come from the question."""

import re
from datetime import date

from sqlalchemy import select
from sqlalchemy.orm import Session

from hybridrag.ingest.db import get_engine
from hybridrag.ingest.rates import STATES, PerDiemRate, rate_chunk
from hybridrag.models import RetrievalResult

MONTHS = (
    "january february march april may june july august september october november december"
).split()
TOPIC = re.compile(r"\b(per diem|lodging|hotel|meals?|m&ie|nightly|rates?)\b", re.IGNORECASE)


def find_month(query: str) -> int | None:
    """The month named in the question. "may" only counts with a capital letter."""
    for number, month in enumerate(MONTHS, start=1):
        flags = 0 if month == "may" else re.IGNORECASE
        if re.search(rf"\b{month.capitalize()}\b", query, flags):
            return number
    return None


class RateRetriever:
    def __init__(self):
        self.engine = get_engine()

    def places(self, session: Session, query: str) -> list[tuple[str, str]]:
        """Destinations named in the question, narrowed by state if one is named."""
        lowered = query.lower()
        found = []
        for state, destination in session.execute(
            select(PerDiemRate.state, PerDiemRate.destination).distinct()
        ):
            for name in destination.lower().split(" / "):
                if state and re.search(rf"\b{re.escape(name)}\b", lowered):
                    found.append((state, destination))
                    break
        named = {
            code
            for code, state in STATES.items()
            if re.search(rf"\b{re.escape(state.lower())}\b", lowered)
            or re.search(rf"\b{code}\b", query)
        }
        return [place for place in found if place[0] in named] or found

    def search(self, query: str, k: int = 30) -> list[RetrievalResult]:
        if not TOPIC.search(query):
            return []
        month = find_month(query)
        with Session(self.engine) as session:
            rows = []
            for state, destination in self.places(session, query) or [("", "Standard rate")]:
                rows += session.scalars(
                    select(PerDiemRate).where(
                        PerDiemRate.state == state, PerDiemRate.destination == destination
                    )
                )
            scored = [(2.0 if month and self.covers(row, month) else 1.0, row) for row in rows]
            scored.sort(key=lambda pair: (-pair[0], pair[1].rate_id))
            return [
                RetrievalResult(
                    chunk_id=row.rate_id,
                    doc_id=row.rate_id,
                    score=score,
                    retriever_name="structured",
                    chunk=rate_chunk(row),
                )
                for score, row in scored[:k]
            ]

    @staticmethod
    def covers(row: PerDiemRate, month: int) -> bool:
        """The rates run from October to September, so each month occurs once."""
        year = 2026 if month >= 10 else 2027
        return row.season_begin <= date(year, month, 1) <= row.season_end
