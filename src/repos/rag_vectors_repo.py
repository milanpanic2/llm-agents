from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.rag_record import RagRecord


async def save_embeddings(db_session: AsyncSession,
                          table_name: str,
                          records: list[RagRecord],
                          context_id: str,
                          created_by: str):
        sql = text(f"""INSERT INTO {table_name} (embedding_text, embedding, context_id, created_by)
                       VALUES (:embedding_text, :embedding::vector, :context_id, :created_by)""")

        await db_session.execute(sql, [{"embedding_text": record.embedding_text,
                                        "embedding": record.embedding,
                                        "context_id": context_id,
                                        "created_by": created_by}
                                       for record in records])


async def get_by_cos_similarity(db_session: AsyncSession,
                                table_name: str,
                                search_embedding: list[float]) -> RagRecord:
    return RagRecord() # TODO - implement

