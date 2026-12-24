import asyncio

from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import configure_mappers

from src.config.settings import settings
from src.database.models import Base

async_engine = create_async_engine(
    url=settings.pgbouncer_url,
    pool_pre_ping=True,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
    echo=False,
)

async_session_factory = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


def _create_schema(db_url: str) -> None:
    sync_engine = create_engine(db_url, echo=False)
    try:
        with sync_engine.connect() as conn:
            Base.metadata.create_all(conn)
            conn.commit()
    finally:
        sync_engine.dispose()


async def init_db(url: str | None = None) -> None:
    configure_mappers()
    await asyncio.to_thread(_create_schema, url or settings.postgresql_url)


async def get_db():
    async with async_session_factory() as session:
        yield session
