"""Federal travel rates: a real CSV that is loaded into the database."""

from datetime import date
from pathlib import Path

import pandas as pd
from sqlalchemy import Column, Date, Integer, String
from sqlalchemy.orm import Session

from hybridrag.ingest.db import Base, get_engine
from hybridrag.models import Chunk

RATES_CSV = Path("data/real/per_diem_fy2027.csv")

STATES = dict(
    pair.split(":")
    for pair in (
        "AL:Alabama,AR:Arkansas,AZ:Arizona,CA:California,CO:Colorado,CT:Connecticut,"
        "DC:District of Columbia,DE:Delaware,FL:Florida,GA:Georgia,IA:Iowa,ID:Idaho,IL:Illinois,"
        "IN:Indiana,KS:Kansas,KY:Kentucky,LA:Louisiana,MA:Massachusetts,MD:Maryland,ME:Maine,"
        "MI:Michigan,MN:Minnesota,MO:Missouri,MS:Mississippi,MT:Montana,NC:North Carolina,"
        "ND:North Dakota,NE:Nebraska,NH:New Hampshire,NJ:New Jersey,NM:New Mexico,NV:Nevada,"
        "NY:New York,OH:Ohio,OK:Oklahoma,OR:Oregon,PA:Pennsylvania,RI:Rhode Island,"
        "SC:South Carolina,SD:South Dakota,TN:Tennessee,TX:Texas,UT:Utah,VA:Virginia,VT:Vermont,"
        "WA:Washington,WI:Wisconsin,WV:West Virginia,WY:Wyoming"
    ).split(",")
)


class PerDiemRate(Base):
    __tablename__ = "per_diem_rates"
    rate_id = Column(String(80), primary_key=True)
    state = Column(String(2), index=True)
    destination = Column(String(120), index=True)
    county = Column(String(400))
    season_begin = Column(Date)
    season_end = Column(Date)
    lodging_usd = Column(Integer)
    meals_usd = Column(Integer)


def load_rates(path: Path = RATES_CSV) -> int:
    """Replace the rates table with the CSV."""
    frame = pd.read_csv(path, keep_default_na=False, parse_dates=["season_begin", "season_end"])
    engine = get_engine()
    Base.metadata.create_all(engine, tables=[PerDiemRate.__table__])
    with Session(engine) as session:
        session.query(PerDiemRate).delete()
        for row in frame.to_dict("records"):
            for name in ("season_begin", "season_end"):
                row[name] = row[name].date()
            session.add(PerDiemRate(**row))
        session.commit()
    return len(frame)


def long_date(day: date) -> str:
    return f"{day:%B} {day.day}, {day.year}"


def rate_chunk(row: PerDiemRate) -> Chunk:
    """One rate as a short text that can be searched and quoted."""
    place = row.destination
    if row.state:
        place += f", {STATES.get(row.state, row.state)} ({row.state})"
    content = (
        f"Federal per diem rates for {place}.\n"
        f"Counties: {row.county}.\n"
        f"Season: {long_date(row.season_begin)} to {long_date(row.season_end)}.\n"
        f"Maximum lodging rate: ${row.lodging_usd} per night.\n"
        f"Meals and incidental expenses (M&IE): ${row.meals_usd} per day."
    )
    return Chunk(
        chunk_id=row.rate_id,
        doc_id=row.rate_id,
        title=f"Per diem rates: {place}",
        category="per_diem_rates",
        department="GSA",
        effective_date=row.season_begin.isoformat(),
        owner="GSA",
        sensitivity="public",
        heading_path=[],
        content=content,
        source_type="structured",
    )


def load_rate_chunks() -> list[Chunk]:
    with Session(get_engine()) as session:
        rows = session.query(PerDiemRate).order_by(PerDiemRate.rate_id).all()
        return [rate_chunk(row) for row in rows]
