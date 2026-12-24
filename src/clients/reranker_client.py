import asyncio
from cmath import e

import httpx
from pydantic import BaseModel

from src.config.errors import AppError, BadRequestError


class RerankerResult(BaseModel):
    index: int
    relevance_score: float

class RerankerUsage(BaseModel):
    prompt_tokens: int
    total_tokens: int

class RerankerResponse(BaseModel):
    model: str
    object: str
    usage: RerankerUsage
    results: list[RerankerResult]

class RerankerClient:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def rerank_entries(self, prompt: str, documents: list[str], top_n: int = 3) -> list[RerankerResult]:
        try:
            response = await self._client.post("/v1/rerank",
                                            json={
                                                "model": "BAAI/bge-reranker-v2-m3",
                                                "query": prompt,
                                                "top_n": top_n,
                                                "documents": documents
                                            })
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise BadRequestError("RC-01", f"Request failed with: {e.response.status_code}: {e!r}") from e
        except httpx.RequestError as e:
            raise AppError("RC-02", f"Reranker model unreachable at "
                                    f"{e.request.url}: {e!r}") from e
        return RerankerResponse.model_validate_json(response.text).results


async def main():
    client = RerankerClient(httpx.AsyncClient(base_url="http://localhost:8092",
                              timeout=httpx.Timeout(360.0, connect=10.0)))
    result = await client.rerank_entries("What is the capital of Serbia?",
                                         [
                                             "Belgrade",
                                             "Some city",
                                             "I don't know",
                                             "Sofia is the capital"
                                         ],
                                         4)

    for r in result:
        r.relevance_score = 1 / (1 + e**-r.relevance_score)
    
    print(result)

if __name__ == "__main__":
    asyncio.run(main())
