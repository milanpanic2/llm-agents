import httpx
from pydantic import BaseModel

from src.config.errors import AppError
from src.config.settings import settings


class RerankerResult(BaseModel):
    index: int
    relevance_score: float

class RerankerUsage(BaseModel):
    prompt_tokens: str
    total_tokens: str

class RerankerResponse(BaseModel):
    model: str
    object: str
    usage: RerankerUsage
    results: list[RerankerResult]

class RerankerClient:
    def __init__(self):
        # base_url=settings.reranker_model_jina_url
        self.httpx = httpx.AsyncClient(base_url=settings.reranker_model_jina_url,
                                       timeout=httpx.Timeout(timeout=360, connect=10))
        
    async def rerank_entries(self, prompt: str, documents: list[str], top_n: int = 3) -> list[RerankerResult]:
        try:
            response = await self.httpx.post("/v1/rerank",
                                            json={
                                                "model": "BAAI/bge-reranker-v2-m3",
                                                "query": prompt,
                                                "top_n": top_n,
                                                "documents": documents
                                            })
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise AppError("RC-01", f"Request failed with: {e.response.status_code}") from e
        except httpx.RequestError as e:
            raise AppError("RC-02", f"Reranker model unreachable at "
                                    f"{settings.reranker_model_jina_url}") from e
            
        return RerankerResponse.model_validate_json(response.text).results
        