from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic_ai.models.openai import OpenAIChatModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.clients.embedder_client import EmbedderClient
from src.clients.reranker_client import RerankerClient
from src.config.settings import settings
from src.database.connection import get_db
from src.garage.async_garage_store import AsyncGarageStore

bearer_scheme = HTTPBearer()


async def get_user_id(credentials: Annotated[HTTPAuthorizationCredentials, Depends(bearer_scheme)]) -> str:
    try:
        payload = jwt.decode(credentials.credentials, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "Token expired") from None
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Invalid token") from None
    return payload["sub"]


async def get_garage_client(request: Request) -> AsyncGarageStore:
    return request.app.state.async_garage_store


async def get_embedder_client(request: Request) -> EmbedderClient:
    return request.app.state.embedder_client

async def get_reranker_client(request: Request) -> RerankerClient:
    return request.app.state.reranker_client

async def get_llm_model(request: Request) -> OpenAIChatModel:
    return request.app.state.model


DbDep = Annotated[AsyncSession, Depends(get_db)]
GarageDep = Annotated[AsyncGarageStore, Depends(get_garage_client)]
EmbedderClientDep = Annotated[EmbedderClient, Depends(get_embedder_client)]
RerankerClientDep = Annotated[RerankerClient, Depends(get_reranker_client)]
LLMDep = Annotated[OpenAIChatModel, Depends(get_llm_model)]
UserDep = Annotated[str, Depends(get_user_id)]