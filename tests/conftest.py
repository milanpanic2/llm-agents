from collections.abc import AsyncIterator

import pytest
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.openai import OpenAIProvider
from sqlalchemy import create_engine, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import configure_mappers
from testcontainers.community.postgres import PostgresContainer

from src.config.settings import settings
from src.database.models import Base


def pytest_configure(config):
    config.addinivalue_line("markers", "eval: hits the local model; skipped in CI")


@pytest.fixture
def build_transcription_model() -> OpenAIChatModel:
    _openai_client = AsyncOpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
    _transcription_model = OpenAIChatModel(
        settings.llm_model,
        provider=OpenAIProvider(openai_client=_openai_client.with_options(max_retries=1, timeout=120.0)),
        settings=OpenAIChatModelSettings(
            max_tokens=600,
            temperature=0.0,        # greedy: always take the single most likely token
            # top_p=1.0,              # nucleus off -- keep the whole distribution (no-op at temp 0)
            # seed=0,                 # reproducible (only bites if temp > 0)
            # presence_penalty=0.0,   # no penalty for reusing tokens...
            # frequency_penalty=0.0,  # ...transcribed text legitimately repeats, so penalties would hurt
            extra_body={
                "chat_template_kwargs": {"enable_thinking": False},
                # "top_k": -1,                # vLLM: -1 = consider all tokens (no-op at temp 0)
                # "min_p": 0.0,               # no relative probability floor
                # "repetition_penalty": 1.0,  # 1.0 = off; the one that matters even at temp 0
            },
        ),
    )
    return _transcription_model


@pytest.fixture(scope="session")
def pg_container():
    with PostgresContainer("pgvector/pgvector:pg16") as pg:
        yield pg


@pytest.fixture(scope="session")
def _init_postgresql_model(pg_container):
    sync_url = pg_container.get_connection_url()
    sync_engine = create_engine(sync_url)
    try:
        with sync_engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector")) # enabled by cnpg template configured in service
            conn.commit()
            configure_mappers()
            Base.metadata.create_all(conn)
            conn.commit()
    finally:
        sync_engine.dispose()
    return sync_url


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="function")
async def rag_session(_init_postgresql_model) -> AsyncIterator[AsyncSession]:
    async_url = _init_postgresql_model.replace("+psycopg2", "+asyncpg")
    engine = create_async_engine(async_url)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with factory() as session:
            yield session
    finally:
        await engine.dispose()

