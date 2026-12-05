import asyncio

from sqlalchemy.ext.asyncio import AsyncSession
from urllib3 import BaseHTTPResponse

from src.clients.embedder_client import EmbedderClient
from src.models.rag_record import RagRecord
from src.repos import rag_vectors_repo


async def create_rag(
    file_object: BaseHTTPResponse,
    context_id: str,
    created_by: str,
    db_session: AsyncSession,
    embedder_client: EmbedderClient,
    table_name: str,
):
    chunks: list[str] = chunk_file(file_object)

    await create_embedding_vectors(db_session, table_name, chunks, context_id, created_by, embedder_client)
    await create_bm25_records(chunks)

    await db_session.commit()

    return None


def chunk_file(file_object: BaseHTTPResponse) -> list[str]:
    
    return []


async def create_embedding_vectors(
    db_session: AsyncSession,
    table_name: str,
    chunks: list[str],
    context_id: str,
    created_by: str,
    embedder_client: EmbedderClient,
):
    records: list[RagRecord] = []
    for i in range(0, len(chunks), 20):
        chunks_batch = chunks[i : i + 20]
        embeddings = await embedder_client.get_embedding_vector(chunks_batch)
        for embedding in embeddings:
            
            records.append(
                RagRecord(
                    embedding_text=chunks[embedding.index],
                    embedding=embedding.embedding,
                    context_id=context_id,
                    created_by=created_by,
                )
            )

    await rag_vectors_repo.save_embeddings(
        db_session,
        table_name,
        records,
        context_id,
        created_by,
    )


async def create_bm25_records(chunks: list[str]):

    return None


async def main():
    client = EmbedderClient()
    print(await client.get_embedding_vector(["What is deep learning?"]))


#     print(await client.get_embedding_vector_dimensions())


if __name__ == "__main__":
    asyncio.run(main())
