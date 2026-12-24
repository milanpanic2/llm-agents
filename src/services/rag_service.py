from cmath import e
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
        embeddings = await embedder_client.get_embedding_vectors(chunks)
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
    
async def retrieve_results[TRag: RagRecord](db_session: AsyncSession,
                                            model: type[TRag],
                                            embedder_client: EmbedderClient,
                                            reranker_client: RerankerClient,
                                            prompt: str, user_id: str,
                                            *,
                                            top_n_dense: int = 30,
                                            top_n_sparse: int = 30,
                                            reranker_limit: int = 20,
                                            rrf_k: int = 60,
                                            reranker_threshold: float = 0.1) -> list[RagRecord]:
    prompt_vector  = await embedder_client.get_embedding_vectors([prompt])
    
    cos_similarity_result = await rag_records_repo.get_by_cos_similarity(db_session, model, user_id,
                                                                         prompt_vector[0].embedding, top_n_dense)
    ts_vector_result = await rag_records_repo.get_by_ts_vector(db_session, model, user_id, prompt, top_n_sparse)

    ranked = rrf([cos_similarity_result, ts_vector_result], reranker_limit, rrf_k)
    
    reranked = await reranker_client.rerank_entries(prompt, [r.plain_text for r in ranked], 5)

    return [ranked[r.index] for r in reranked if r.relevance_score > reranker_threshold]

def chunk_text_file(
    file_path: Path,
    chunk_size: int = 1000,
    batch_size: int = 10,
    overlap_ratio: float = 0.15,
    boundary_search_ratio: float = 0.15,
) -> Iterator[list[str]]:
    overlap_size = int(chunk_size * overlap_ratio)
    max_removed = int(chunk_size * boundary_search_ratio)
    buffer: str = ""
    chunks_batch: list[str] = []
    prev_chunk_overlap: str = ""

    with open(file_path, encoding="utf-8") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            chunk = prev_chunk_overlap + buffer + chunk

            logic_end_index = reverse_find_semantic_end_index(chunk, max_removed)
            logical_chunk = chunk[:logic_end_index]
            chunks_batch.append(logical_chunk)
            buffer = chunk[logic_end_index:]
            prev_chunk_overlap = get_overlap_on_logical_end(logical_chunk, overlap_size=overlap_size)

            if len(chunks_batch) >= batch_size:
                yield chunks_batch
                chunks_batch = []

        if buffer:
            buffer = prev_chunk_overlap + buffer
            chunks_batch.append(buffer)
        if chunks_batch:
            yield chunks_batch

def reverse_find_semantic_end_index(chunk: str, max_removed_text_size: int = 200) -> int:
    if len(chunk) <= max_removed_text_size:
        return len(chunk)

    for delimiter in ("\n\n", "\n", ". ", " "):
        s = chunk.rfind(delimiter)
        if s != -1 and len(chunk) - s < max_removed_text_size:
            return s + len(delimiter)

    return len(chunk)

def get_overlap_on_logical_end(chunk: str, overlap_size: int = 250) -> str:
    if len(chunk) > overlap_size:
        overlap = chunk[-overlap_size:]
        space_index = overlap.find(" ")
        return overlap[space_index + 1:] if space_index != -1 else overlap
    else:
        return chunk

def rrf(rrf_input: Sequence[Sequence[RagRecord]], limit: int = 20, k: int = 60) -> list[RagRecord]:
    scores: dict[str, float] = {}
    records: dict[str, RagRecord] = {}
    for lst in rrf_input:
        for i, record in enumerate(lst, start=1):
            scores[record.id] = scores.get(record.id, 0.0) + 1 / (k + i)
            records[record.id] = record

    ranked = sorted(records.items(), key=lambda item: scores[item[0]], reverse=True)
    return [record for _, record in ranked[:limit]]
