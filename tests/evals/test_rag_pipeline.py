import json
from pathlib import Path

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from src.clients.embedder_client import EmbedderClient
from src.clients.reranker_client import RerankerClient
from src.config.settings import settings
from src.models.rag_record import TranscriptionsRagRecord
from src.services.rag_service import create_rag, retrieve_results

pytestmark = pytest.mark.anyio

_RAG_GOLD = Path(__file__).parent / "gold" / "rag"
_GROUND_TRUTH = _RAG_GOLD / "ground_truth.json"
_RESULTS = _RAG_GOLD / "retrieval_results.json"

_K = 5
_MIN_RECALL = 1.00
_MIN_MRR = 0.90


@pytest.mark.eval
async def test_dump_rag_retrieval(rag_session: AsyncSession):
    """Run retrieval over every ground-truth query and dump the ranked chunk
    texts to retrieval_results.json. Regenerate locally with `pytest -m eval`."""
    gt = json.loads(_GROUND_TRUTH.read_text(encoding="utf-8"))

    embedder_client = EmbedderClient(
        httpx.AsyncClient(base_url=settings.embedding_model_url,
                          timeout=httpx.Timeout(360.0, connect=10.0))
    )
    reranker_client = RerankerClient(
        httpx.AsyncClient(base_url=settings.reranker_model_url,
                          timeout=httpx.Timeout(360.0, connect=10.0))
    )

    await create_rag(
        _RAG_GOLD / "corpus.txt",
        context_id="veltrix",
        created_by="eval-user",
        db_session=rag_session,
        db_model=TranscriptionsRagRecord,
        embedder_client=embedder_client,
    )

    out: dict[str, list[str]] = {}
    for key, case in gt.items():
        recs = await retrieve_results(
            rag_session, TranscriptionsRagRecord, embedder_client, reranker_client,
            prompt=case["query"], user_id="eval-user",
        )
        out[key] = [r.plain_text for r in recs]

    _RESULTS.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def test_rag_recall():
    """Score the dumped retrieval against ground truth: recall@k + MRR."""
    if not _RESULTS.exists():
        pytest.skip("no retrieval_results.json; run `pytest -m eval` to generate it")

    gt = json.loads(_GROUND_TRUTH.read_text(encoding="utf-8"))
    res = json.loads(_RESULTS.read_text(encoding="utf-8"))

    ranks: list[tuple[str, int | None]] = []
    for key, case in gt.items():
        retrieved_chunks = res.get(key, [])
        expected = case["expected_text"]
        rank = next((i + 1 for i, c in enumerate(retrieved_chunks) if expected in c), None)
        ranks.append((key, rank))

    n = len(ranks)
    recall_at_k = sum(1 for _, r in ranks if r is not None and r <= _K) / n
    mrr = sum(1 / r for _, r in ranks if r is not None) / n
    misses = [k for k, r in ranks if r is None or r > _K]

    print(f"\nrecall@{_K} = {recall_at_k:.3f}   MRR = {mrr:.3f}   queries = {n}")
    if misses:
        print(f"misses ({len(misses)}): {misses}")

    assert recall_at_k >= _MIN_RECALL, f"recall@{_K}={recall_at_k:.3f} < {_MIN_RECALL}; misses={misses}"
    assert mrr >= _MIN_MRR, f"MRR={mrr:.3f} < {_MIN_MRR}"
