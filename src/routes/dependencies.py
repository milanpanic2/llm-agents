from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import OAuth2PasswordBearer
from jwt import PyJWKClient
from pydantic_ai.models.openai import OpenAIChatModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.clients.embedder_client import EmbedderClient
from src.clients.reranker_client import RerankerClient
from src.config.settings import settings
from src.database.connection import get_db
from src.garage.async_garage_store import AsyncGarageStore

oauth2_scheme = OAuth2PasswordBearer(tokenUrl=settings.keycloak_token_url)
jwks_client = PyJWKClient(settings.keycloak_jwks_url)


async def get_user_id(token: Annotated[str, Depends(oauth2_scheme)]) -> str:
    try:
        signing_key = jwks_client.get_signing_key_from_jwt(token)
        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            issuer=settings.keycloak_issuer,
            options={"verify_aud": False}, # audience mapper needed for feature
        )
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