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


def _create_schema() -> None:
    # Schema DDL runs on a sync (psycopg2) engine direct to primary: sqlalchemy_searchable
    # emits multi-statement CREATE FUNCTION blocks that asyncpg's prepared-statement
    # protocol rejects, and DDL shouldn't go through PgBouncer anyway.
    # The `vector` extension is provisioned by CNPG (templates/database.yaml), not here.
    sync_engine = create_engine(settings.postgresql_url, echo=False)
    try:
        with sync_engine.connect() as conn:
            Base.metadata.create_all(conn)
            conn.commit()
    finally:
        sync_engine.dispose()


async def init_db():
    configure_mappers()
    await asyncio.to_thread(_create_schema)


async def get_db():
    async with async_session_factory() as session:
        yield session
