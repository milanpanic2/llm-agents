import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.openai import OpenAIProvider
from starlette.requests import Request

from src.clients.crw_client import CrwClient
from src.clients.embedder_client import EmbedderClient
from src.clients.reranker_client import RerankerClient
from src.config.errors import AppError
from src.config.settings import settings
from src.config.telemetry import init_telemetry
from src.database.connection import async_engine, init_db
from src.garage.garage_client import init_garage_store
from src.routes import router
from src.services import transcriptions_service

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("FastAPI started successfully. Starting init work...")
    await init_db()

    async with AsyncExitStack() as stack:
        loop = asyncio.get_running_loop()
        max_blocking_io = (
                settings.max_licq_concurrent_transcriptions
                + settings.max_fifo_concurrent_transcriptions
                + 8
        )
        executor = ThreadPoolExecutor(max_workers=max_blocking_io, thread_name_prefix="to_thread")
        loop.set_default_executor(executor)
        stack.callback(executor.shutdown, wait=True, cancel_futures=True)

        # CrwClient
        logger.info("Creating crawler client")
        crw_http = await stack.enter_async_context(
            httpx.AsyncClient(base_url=settings.crw_base, timeout=30)
        )
        app.state.crw_client = CrwClient(crw_http)

        # Garage
        logger.info("Creating garage client")
        async_garage_store = await init_garage_store(settings.garage_endpoint,
                                               settings.garage_access_key,
                                               settings.garage_secret_key,
                                               settings.max_fifo_concurrent_transcriptions +
                                               settings.max_licq_concurrent_transcriptions + 8)
        app.state.async_garage_store = async_garage_store
        stack.push_async_callback(async_garage_store.aclose)
        
        # EmbedderClient
        embedder_http = await stack.enter_async_context(
            httpx.AsyncClient(base_url=settings.embedding_model_url,
                              timeout=httpx.Timeout(360.0, connect=10.0))
        )
        app.state.embedder_client = EmbedderClient(embedder_http)

        # RerankerClient
        reranker_http = await stack.enter_async_context(
            httpx.AsyncClient(base_url=settings.reranker_model_url,
                              timeout=httpx.Timeout(360.0, connect=10.0))
        )
        app.state.reranker_client = RerankerClient(reranker_http)

        logger.info("Connecting to OpenAIChatModel")
        openai_client = await stack.enter_async_context(
            AsyncOpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key)
        )
        
        # OpenAI model
        model = OpenAIChatModel(
            settings.llm_model,
            provider=OpenAIProvider(openai_client=openai_client),
        )
        app.state.model = model
        stack.push_async_callback(model.client.close)
        
        # Transcription model
        transcription_model = OpenAIChatModel(
            settings.llm_model,
            provider=OpenAIProvider(
                openai_client=openai_client.with_options(max_retries=1, timeout=120.0)),
            settings=OpenAIChatModelSettings(
                max_tokens=600,
                temperature=0.0,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
        )

        # PgFairQ workers
        logger.info("Creating transcriptions engines")
        engines = await transcriptions_service.init_transcription_engines(async_garage_store, transcription_model)
        for engine, worker_count in engines:
            await stack.enter_async_context(engine.run_workers(worker_count))

        logger.info("startup complete; serving requests")
        yield


app = FastAPI(
    title="LLM Agents Service", description="LLM agents service for running llm taskiq with custom built tools",
    version="0.1.0", lifespan=lifespan,
    swagger_ui_init_oauth={
        "clientId": settings.keycloak_client_id,
        "scopes": "openid",
    },
)


init_telemetry(app, async_engine.sync_engine)


app.include_router(router)


@app.get("/api/v1/health", tags=["health"])
async def health():
    return {"status": "ok"}


@app.exception_handler(AppError)
async def handle_app_error(request: Request, exc: AppError):
    logger.error("code=%s path=%s detail=%s", exc.code, request.url.path, exc.detail, exc_info=exc)
    return JSONResponse(
        status_code=exc.status_code,
        content={"code": exc.code, "detail": exc.detail},
    )
