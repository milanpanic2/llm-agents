from collections.abc import Iterator, Sequence
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from src.clients.embedder_client import EmbedderClient
from src.clients.reranker_client import RerankerClient
from src.models.rag_record import RagRecord
from src.repos import rag_records_repo


async def create_rag[TRag: RagRecord](
    file_path: Path,
    context_id: str,
    created_by: str,
    db_session: AsyncSession,
    db_model: type[TRag],
    embedder_client: EmbedderClient,
    *,
    chunk_size: int = 1000,
    batch_size: int = 10,
    overlap_ratio: float = 0.15,
    boundary_search_ratio: float = 0.15
): # TODO - check if by context_id and user_id exists, and delete if it does
    for chunks in chunk_text_file(file_path, chunk_size, batch_size, overlap_ratio, boundary_search_ratio):
        embeddings = await embedder_client.get_embedding_vector(chunks)
        records = [
            db_model(
                plain_text=chunks[embedding.index],
                embedding_vector=embedding.embedding,
                context_id=context_id,
                created_by=created_by)
            for embedding in embeddings
        ]
        await rag_records_repo.save_rag_records(db_session, records)

    await db_session.commit()
    
async def retrieve_results[TRag: RagRecord](db_session: AsyncSession, model: type[TRag],
                                            embedder_client: EmbedderClient, reranker_client: RerankerClient,
                                            prompt: str, user_id: str, top_n: int = 30) -> list[RagRecord]:
    prompt_vector  = await embedder_client.get_embedding_vector([prompt])
    # TODO - add empty retrieval check
    cos_similarity_result = await rag_records_repo.get_by_cos_similarity(db_session, model, user_id,
                                                                         prompt_vector[0].embedding, top_n)
    ts_vector_result = await rag_records_repo.get_by_ts_vector(db_session, model, user_id, prompt, top_n)

    ranked = rrf([cos_similarity_result, ts_vector_result])

    reranked = await reranker_client.rerank_entries(prompt, [r.plain_text for r in ranked], 5)

    return [ranked[r.index] for r in reranked]

def chunk_text_file(
    file_path: Path,
    chunk_size: int = 1000,
    batch_size: int = 10,
    overlap_ratio: float = 0.15,
    boundary_search_ratio: float = 0.15,
) -> Iterator[list[str]]:
    overlap = int(chunk_size * overlap_ratio)
    max_removed = int(chunk_size * boundary_search_ratio)
    buffer: str = ""
    chunks_batch: list[str] = []
    previous_chunk_sentences: str = ""

    with open(file_path, encoding="utf-8") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            chunk = previous_chunk_sentences + buffer + chunk

            logic_end_index = reverse_find_logical_end(chunk, max_removed)
            logical_chunk = chunk[:logic_end_index]
            chunks_batch.append(logical_chunk)
            buffer = chunk[logic_end_index:]
            previous_chunk_sentences = find_last_sentences(logical_chunk, max_overlap=overlap)

            if len(chunks_batch) >= batch_size:
                yield chunks_batch
                chunks_batch = []

        if buffer:
            buffer = previous_chunk_sentences + buffer
            chunks_batch.append(buffer)
        if chunks_batch:
            yield chunks_batch

def reverse_find_logical_end(text: str, max_removed_text_size: int = 200) -> int:
    if len(text) <= max_removed_text_size:
        return len(text)

    for delimiter in ("\n\n", "\n", ". ", " "):
        s = text.rfind(delimiter)
        if s != -1 and len(text) - s < max_removed_text_size:
            return s + len(delimiter)

    return len(text)

def find_last_sentences(text: str, count = 2, max_overlap: int = 250) -> str:
    buffer = text.rstrip(" \n.")
    if len(buffer) <= max_overlap:
        return ""

    for _ in range(count):
        s = buffer.rfind(". ")
        if s == -1:
            break
        buffer = buffer[:s]

    overlap = text[len(buffer) + 2 :]

    if len(overlap) > max_overlap:
        return text[-max_overlap:]

    return overlap

def rrf(rrf_input: Sequence[Sequence[RagRecord]], limit: int = 20, k: int = 60) -> list[RagRecord]:
    scores: dict[str, float] = {}
    records: dict[str, RagRecord] = {}
    for lst in rrf_input:
        for i, record in enumerate(lst, start=1):
            scores[record.id] = scores.get(record.id, 0.0) + 1 / (k + i)
            records[record.id] = record

    ranked = sorted(records.items(), key=lambda item: scores[item[0]], reverse=True)
    return [record for _, record in ranked[:limit]]
