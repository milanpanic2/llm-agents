import inspect
from collections.abc import Awaitable, Callable
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import OAuth2PasswordBearer
from jwt import PyJWKClient
from pydantic import BaseModel
from pydantic_ai.models.openai import OpenAIChatModel
from sqlalchemy.ext.asyncio import AsyncSession

from src.clients.embedder_client import EmbedderClient
from src.clients.reranker_client import RerankerClient
from src.config.settings import settings
from src.database.connection import get_db
from src.garage.async_garage_store import AsyncGarageStore

oauth2_scheme = OAuth2PasswordBearer(tokenUrl=settings.keycloak_token_url)
jwks_client = PyJWKClient(settings.keycloak_jwks_url)

# Swagger-minted tokens carry this azp; they are a developer backdoor gated by DEVELOPERS_GROUP.
SWAGGER_AZP = "swagger"
DEVELOPERS_GROUP = "/shared/developers"


class Principal(BaseModel):
    sub: str
    azp: str | None = None
    groups: list[str] = []


async def get_principal(token: Annotated[str, Depends(oauth2_scheme)]) -> Principal:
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
    principal = Principal(sub=payload["sub"], azp=payload.get("azp"), groups=payload.get("groups", []))
    # Global admissibility rule: Swagger-minted tokens are only accepted from developers.
    # Everyone else must reach the API through a UI client, never through Swagger.
    if principal.azp == SWAGGER_AZP and DEVELOPERS_GROUP not in principal.groups:
        raise HTTPException(403, "Developer group required for Swagger access")
    return principal


async def get_user_id(principal: Annotated[Principal, Depends(get_principal)]) -> str:
    return principal.sub


AuthzCheck = Callable[[Principal], bool | Awaitable[bool]]


def authz(
    groups: list[str] | None = None,
    *,
    require_all: bool = False,
    check: AuthzCheck | None = None,
) -> Callable[[Principal], Awaitable[Principal]]:
    """Per-route authorization dependency.

    The global Swagger-is-developers-only rule is enforced in `get_principal`; this handles
    only per-route authorization: tokens must satisfy `groups` (any-of by default, all-of when
    require_all=True) AND the optional `check`.
    """
    async def dependency(principal: Annotated[Principal, Depends(get_principal)]) -> Principal:
        if groups:
            have, need = set(principal.groups), set(groups)
            ok = need <= have if require_all else bool(need & have)
            if not ok:
                raise HTTPException(403, "Insufficient group membership")

        if check is not None:
            result = check(principal)
            if inspect.isawaitable(result):
                result = await result
            if not result:
                raise HTTPException(403, "Authorization failed")

        return principal

    return dependency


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
PrincipalDep = Annotated[Principal, Depends(get_principal)]
