from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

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


DbDep = Annotated[AsyncSession, Depends(get_db)]
GarageDep = Annotated[AsyncGarageStore, Depends(get_garage_client)]
UserDep = Annotated[str, Depends(get_user_id)]