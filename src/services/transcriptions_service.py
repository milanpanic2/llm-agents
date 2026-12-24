import asyncio
import io
import logging
import shutil
import tempfile
import uuid
from collections.abc import Iterable
from functools import partial
from pathlib import Path

from fastapi import UploadFile
from pgfairq import (
    FIFO_CLAIM,
    LONGEST_IDLE_CLAIM,
    ContextProgress,
    FailureReason,
    PgFairQ,
    Task,
    TaskInput,
    TaskStatus,
    TaskStore,
)
from pydantic import BaseModel
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModel
from sqlalchemy.ext.asyncio import AsyncSession
from urllib3 import BaseHTTPResponse

from src.agents import transcriptions_agents
from src.agents.transcriptions_agents import convert_to_text
from src.clients.embedder_client import EmbedderClient
from src.clients.reranker_client import RerankerClient
from src.config.errors import AppError, BadRequestError
from src.config.settings import settings
from src.database.connection import async_session_factory
from src.garage.async_garage_store import AsyncGarageStore, GarageStoreError, ObjectNotFoundError
from src.garage.garage_client import IMAGE_TRANSCRIPTIONS_BUCKET
from src.models.rag_record import TranscriptionsRagRecord
from src.services import rag_service
from src.services.image_ingestion import images_from_zip, validate_image_files

TRANSCRIPTION_RAG_TABLE_NAME = "rag_transcriptions"
_TRANSCRIPTION_TASKS_TABLE_NAME = "transcription_tasks"

_CHUNK_SIZE = 2 * 1024 * 1024


transcription_queue = TaskStore(_TRANSCRIPTION_TASKS_TABLE_NAME)

logger = logging.getLogger(__name__)


class TranscriptionResult(BaseModel):
    context_id: str
    status: str
    total: int = 0
    done: int = 0
    failed: int = 0
    failure_reasons: list[FailureReason] = []
    download_link: str = ""
    is_finished: bool


class TranscriptionTaskData(BaseModel):
    object_name: str
    file_path: str
    original_file_name: str


async def queue_images_from_zip(zip_upload: UploadFile,
                                session: AsyncSession,
                                garage_store: AsyncGarageStore,
                                user_id: str) -> str:
    """Open and validate an uploaded zip, then queue its images for transcription."""
    logger.info("opening zip for transcription filename=%s user_id=%s", zip_upload.filename, user_id)
    async with images_from_zip(zip_upload) as uploads:
        return await queue_images_for_transcription(uploads, session, garage_store, user_id)


async def queue_images_from_files(uploads: list[UploadFile],
                                  session: AsyncSession,
                                  garage_store: AsyncGarageStore,
                                  user_id: str) -> str:
    """Validate loose image files, then queue them for transcription. Mirrors the
    zip entrypoint so both upload shapes share the same core queueing logic."""
    logger.info("opening files for transcription count=%d user_id=%s", len(uploads), user_id)
    await validate_image_files(uploads)
    return await queue_images_for_transcription(uploads, session, garage_store, user_id)


async def queue_images_for_transcription(uploads: Iterable[UploadFile],
                                      session: AsyncSession,
                                      garage_store: AsyncGarageStore,
                                      user_id: str) -> str:
    """Upload file list to garage, and add transcription taskiq for workers with needed jsonb data for handler
    function"""
    context_id = str(uuid.uuid4())
    logger.info("queueing images for transcription context_id=%s user_id=%s", context_id, user_id)

    tasks = []
    for index, upload in enumerate(uploads):
        if upload.filename is None:
            raise AppError("TS-06", "Failed to get constructed image filename")
        filename = Path(upload.filename).name or "unnamed"
        object_name = f"{index:04d}_{filename}"

        await _upload_image_to_object_storage(context_id, garage_store, object_name, upload)

        tasks.append(TaskInput(context_id=context_id,
                               payload=TranscriptionTaskData(object_name=object_name,
                                                             original_file_name=filename,
                                                             file_path=f"{context_id}/{object_name}").model_dump()))

    await transcription_queue.add_tasks_bulk(session, tasks, user_id)
    await session.commit()
    logger.info("queued context_id=%s tasks=%d", context_id, len(tasks))

    return context_id


async def _upload_image_to_object_storage(context_id: str, garage_store: AsyncGarageStore,
                                          object_name: str, upload: UploadFile):
    logger.debug("uploading context_id=%s object_name=%s", context_id, object_name)
    if upload.size is None:
        raise AppError("TS-09", "Failed to get constructed image file size")
    try:
        await garage_store.put(IMAGE_TRANSCRIPTIONS_BUCKET, f"{context_id}/{object_name}",
                               upload.file, length=upload.size,
                               content_type="application/octet-stream")
    except GarageStoreError as exc:
        logger.exception("upload failed context_id=%s object_name=%s; cleaning up", context_id, object_name)
        await garage_store.remove_prefix(IMAGE_TRANSCRIPTIONS_BUCKET, context_id)
        raise AppError("TS-01", f"Failed to upload file {object_name}") from exc


async def transcription_worker_handler_func(task: Task,
                                            model: Model,
                                            garage_store: AsyncGarageStore):
    """Handler function called from workers dedicated to transcription taskiq.
    It gets an image object from garage base on given file_path, transcribes it with llm,
    and writes to :context_id/outputs/:object_name (0000_..., 0001_...)
    In the end it marks the task as 'done' or 'failed' depending on the worker outcome."""
    request_data = TranscriptionTaskData.model_validate(task.payload)
    logger.info("transcribing context_id=%s object_name=%s", task.context_id,
                request_data.object_name)

    image_object = await garage_store.get(IMAGE_TRANSCRIPTIONS_BUCKET, request_data.file_path)
    try:
        text = await convert_to_text(model, await asyncio.to_thread(image_object.read))
    finally:
        image_object.close()
        image_object.release_conn()

    logger.debug("transcribed context_id=%s object_name=%s chars=%d",
                 task.context_id, request_data.object_name, len(text))

    full_text = f"=== {request_data.original_file_name} ===\n{text}\n\n"
    text_bytes = full_text.encode("utf-8")

    await garage_store.put(IMAGE_TRANSCRIPTIONS_BUCKET,
                           f"{task.context_id}/outputs/{request_data.object_name}.txt",
                           io.BytesIO(text_bytes), length=len(text_bytes),
                           content_type="text/plain; charset=utf-8")


async def init_transcription_engines(garage_store: AsyncGarageStore, model: Model) -> list[tuple[PgFairQ, int]]:
    """Assemble the PgFairQ engines that process transcription work, each paired with its worker count,
    and ensure their task table exists. Both run over the same table with the same handler; they
    differ only in claim strategy: LICQ (longest-idle-context, fair across users) and FIFO (oldest-first)."""
    handler = partial(transcription_worker_handler_func, model=model, garage_store=garage_store)

    licq = PgFairQ(async_session_factory, _TRANSCRIPTION_TASKS_TABLE_NAME, LONGEST_IDLE_CLAIM,
                   handler, metrics_enabled=True)
    fifo = PgFairQ(async_session_factory, _TRANSCRIPTION_TASKS_TABLE_NAME, FIFO_CLAIM,
                   handler, metrics_enabled=True)

    # both engines share one table; materialize it once
    await licq.create_table()

    return [
        (licq, settings.max_licq_concurrent_transcriptions),
        (fifo, settings.max_fifo_concurrent_transcriptions),
    ]


async def get_results(context_id: str,
                      session: AsyncSession,
                      garage_store: AsyncGarageStore,
                      user_id: str)-> TranscriptionResult:
    progress = await get_transcriptions_progress(context_id, session)
    validate_context_creator(progress.created_by, user_id)

    failure_reasons = []
    if progress.failed > 0:
        failure_reasons = await transcription_queue.get_failure_reasons(session, context_id)

    if progress.is_finished:
        await _finalize_transcription_result(context_id, garage_store)
        return TranscriptionResult(context_id=context_id,
                                   status=TaskStatus.DONE,
                                   total=progress.total,
                                   done=progress.done,
                                   failed=progress.failed,
                                   download_link=f"{settings.public_base_url}/llm-agents/v1/transcription-agent/"
                                                 f"{context_id}/download",
                                   failure_reasons=failure_reasons,
                                   is_finished=progress.is_finished)

    return TranscriptionResult(context_id=context_id,
                               status=TaskStatus.RUNNING if
                                      progress.done > 0 or
                                      progress.failed > 0 else
                                      TaskStatus.PENDING,
                               total=progress.total,
                               done=progress.done,
                               failed=progress.failed,
                               download_link="",
                               failure_reasons=failure_reasons,
                               is_finished=progress.is_finished)


async def _finalize_transcription_result(context_id: str, garage_store: AsyncGarageStore):
    """Produce the single downloadable result by merging every per-image output into output.txt."""
    output_name = get_output_object_name(context_id)
    try:
        await garage_store.stat(IMAGE_TRANSCRIPTIONS_BUCKET, output_name)
        return  # already merged
    except ObjectNotFoundError:
        pass

    objects = await garage_store.list(IMAGE_TRANSCRIPTIONS_BUCKET,
                                      prefix=get_transcription_outputs_dir(context_id))
    workdir = tempfile.mkdtemp()
    local_file_path = f"{workdir}/output.txt"
    try:
        with open(local_file_path, "ab") as f:
            for obj in objects:
                if obj.object_name is None:
                    continue  # invariant
                image_object = await garage_store.get(IMAGE_TRANSCRIPTIONS_BUCKET, obj.object_name)
                try:
                    f.write(await asyncio.to_thread(image_object.read))
                finally:
                    image_object.close()
                    image_object.release_conn()

        await garage_store.fput(IMAGE_TRANSCRIPTIONS_BUCKET, output_name, Path(local_file_path),
                                content_type="text/plain; charset=utf-8")
        logger.info("merged transcripts uploaded context_id=%s", context_id)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


async def get_transcriptions_result(session: AsyncSession, context_id: str, garage_store: AsyncGarageStore,
                                    user_id: str)-> BaseHTTPResponse:
    transcription_result = await get_results(context_id, session, garage_store, user_id)

    if not transcription_result.is_finished:
        raise BadRequestError("TS-10", "Cannot get result from unfinished context.")

    return await garage_store.get(IMAGE_TRANSCRIPTIONS_BUCKET, get_output_object_name(context_id))


async def retry_failed_transcriptions(session: AsyncSession, context_id: str,
                                      garage_store: AsyncGarageStore, user_id: str):
    progress = await get_transcriptions_progress(context_id, session)
    validate_context_creator(progress.created_by, user_id)

    if progress.is_finished and progress.failed > 0:
        # drop the stale merged output so the next finished poll re-merges the retried results
        await garage_store.remove(IMAGE_TRANSCRIPTIONS_BUCKET, get_output_object_name(context_id))
        await transcription_queue.retry_all_failed_tasks(session, context_id)
        await session.commit()
    else:
        raise BadRequestError("TS-05", f"Context is not in a retriable state. Progress: {progress}")


async def create_rag_from_transcription(context_id: str, session: AsyncSession, object_storage: AsyncGarageStore,
                                        embedder_client: EmbedderClient, user_id: str):
    await get_transcriptions_result(session, context_id, object_storage, user_id)

    tmp_workdir = Path(tempfile.mkdtemp())
    try:
        local_file_path: Path = tmp_workdir / "output.txt"

        await object_storage.fget(IMAGE_TRANSCRIPTIONS_BUCKET,get_output_object_name(context_id), local_file_path)
        await rag_service.create_rag(local_file_path, context_id, user_id, session, TranscriptionsRagRecord,
                                     embedder_client)

    finally:
        shutil.rmtree(tmp_workdir, ignore_errors=True)


async def get_rag_answers_for_transcription(prompt: str, user_id: str, db_session: AsyncSession,
                                            embedder_client: EmbedderClient, reranker_client: RerankerClient,
                                            llm_model: OpenAIChatModel) -> str:
    # TODO - add check if RAG records exist for user_id
    retrieval = await rag_service.retrieve_results(db_session, TranscriptionsRagRecord,embedder_client, reranker_client,
                                                   prompt, user_id)
    if not retrieval:
        raise BadRequestError("TS-11", "Failed to get retrieval records for prompt")
    answer = await transcriptions_agents.answer_from_rag(llm_model, prompt, [r.plain_text for r in retrieval])
    return answer


def validate_context_creator(context_created_by: str, user_id: str):
    if context_created_by is None or user_id != context_created_by:
        raise BadRequestError("TS-07", "Cannot access context if you are not the creator")


async def get_transcriptions_progress(context_id: str, session: AsyncSession) -> ContextProgress:
    progress = await transcription_queue.get_progress(session, context_id)

    if progress.total == 0:
        raise BadRequestError("TS-04", f"Data not found for context_id: {context_id}")
    return progress


def get_output_object_name(context_id: str) -> str:
    return f"{context_id}/output.txt"


def get_transcription_outputs_dir(context_id: str) -> str:
    return f"{context_id}/outputs/"
