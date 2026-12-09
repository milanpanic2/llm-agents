from typing import cast

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy_utils import TSVectorType

from src.models.rag_record import RagRecord


async def save_rag_records[TRag: RagRecord](db_session: AsyncSession, records: list[TRag]) -> None:
    db_session.add_all(records)
    await db_session.flush()
    db_session.expunge_all()

async def get_by_cos_similarity[TRag: RagRecord](db_session: AsyncSession, model: type[TRag], user_id: str,
                                                 search_embedding: list[float], limit: int = 30) -> list[RagRecord]:
    stmt = (
        select(model)
        .where(model.created_by == user_id)
        .order_by(model.embedding_vector.op("<=>")(search_embedding))
        .limit(limit)
    )
    result = await db_session.scalars(stmt)
    return list(result.all())


async def get_by_ts_vector[TRag: RagRecord](db_session: AsyncSession, model: type[TRag], user_id: str,
                                            search_text: str, limit: int = 30) -> list[RagRecord]:
    ts_type = cast(TSVectorType, model.__table__.c.search_vector.type)
    regconfig = ts_type.options["regconfig"] # take exact regconfig set for the model
    tsquery = func.plainto_tsquery(regconfig, search_text)
    
    stmt = (
        select(model)
        .where(model.created_by == user_id)
        .where(model.search_vector.op("@@")(tsquery))
        .order_by(func.ts_rank(model.search_vector, tsquery).desc())
        .limit(limit)
    )
    result = await db_session.scalars(stmt)
    return list(result.all())

