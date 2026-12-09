import httpx
from pydantic import BaseModel

from src.config.errors import AppError
from src.config.settings import settings


class EmbeddingData(BaseModel):
    embedding: list[float]
    index: int

class EmbeddingUsage(BaseModel):
    prompt_tokens: int
    total_tokens: int

class EmbeddingResponse(BaseModel):
    data: list[EmbeddingData]
    model: str
    usage: EmbeddingUsage


class EmbedderClient:
    def __init__(self):
        self.httpx = httpx.AsyncClient(
            base_url=settings.embedding_model_url, timeout=httpx.Timeout(timeout=360.0, connect=10.0)
        )

    async def get_embedding_vector(self, text_chunks: list[str]) -> list[EmbeddingData]:
        try:
            response = await self.httpx.post(
                "/v1/embeddings",
                json={"input": text_chunks, "model": "text-embeddings-inference", "encoding_format": "float"},
                headers={"Content_Type": "application/json"},
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise AppError("EC-01", f"Request failed with: {e.response.status_code}: {e!r}") from e
        except httpx.RequestError as e:
            raise AppError("EC-02", f"Embedding model unreachable at "
                                    f"{e.request.url}: {e!r}") from e

        print(response.json())  # TODO: delete after usage
        embedding_response = EmbeddingResponse.model_validate_json(response.text)
        return embedding_response.data

    async def get_embedding_vector_dimensions(self) -> int:
        try:
            response = await self.httpx.post("/v1/embeddings", json={"input": "dimension check"})
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise AppError("EC-03", f"Request failed with: {e.response.status_code}: {e!r}") from e
        except httpx.RequestError as e:
            raise AppError("EC-02", f"Embedding model unreachable at "
                                    f"{e.request.url}: {e!r}") from e

        return len(response.json()["data"][0]["embedding"])
