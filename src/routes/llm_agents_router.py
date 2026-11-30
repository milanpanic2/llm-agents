import asyncio
import logging
from typing import Annotated

from fastapi import APIRouter, File, UploadFile, status
from starlette.responses import StreamingResponse

from src.routes.dependencies import DbDep, GarageDep, UserDep
from src.services import rag_service, transcriptions_service
from src.services.transcriptions_service import TranscriptionResult

router = APIRouter(prefix="/llm-agents/v1", tags=["llm-agents"])


logger = logging.getLogger(__name__)


@router.post("/transcription-agent/transcribe/zip", status_code=status.HTTP_202_ACCEPTED)
async def image_text_to_text_zip(
    upload: Annotated[UploadFile, File()],
    psql_connection: DbDep,
    garage_client: GarageDep,
    user_id: UserDep) -> dict[str, str]:
    context_id = await transcriptions_service.queue_images_for_transcript_zip(upload, psql_connection, garage_client,
                                                                              user_id)
    return {"context_id": context_id}


@router.get("/transcription-agent/{context_id}")
async def get_results(context_id: str,
                      session: DbDep,
                      garage_client: GarageDep,
                      user_id: UserDep) -> TranscriptionResult:
    return await transcriptions_service.get_results(context_id, session, garage_client, user_id)


@router.get("/transcription-agent/{context_id}/download")
async def download_transcription_file(context_id: str,
                                      garage_client: GarageDep,
                                      session: DbDep,
                                      user_id: UserDep) -> StreamingResponse:
    file_download = await transcriptions_service.get_transcriptions_result(session, context_id, garage_client,
                                                                           user_id)
    async def stream_chunks():
        try:
            while True:
                chunk = await asyncio.to_thread(file_download.read, 5 * 1024 * 1024)
                if not chunk:
                    break
                yield chunk
        finally:
            await asyncio.to_thread(file_download.close)
            await asyncio.to_thread(file_download.release_conn)


    return StreamingResponse(
        stream_chunks(),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{context_id}.txt"'})


@router.patch("/transcription-agent/{context_id}/retry_failed")
async def retry_failed(context_id: str,
                       session: DbDep,
                       garage_client: GarageDep,
                       user_id: UserDep):
    await transcriptions_service.retry_failed_transcriptions(session, context_id, garage_client, user_id)
    return None


@router.post("/rag/{context_id}/create")
async def create_rag_from_transcription(context_id: str,
                                     session: DbDep,
                                     garage_client: GarageDep,
                                     user_id: UserDep):
    # find records in DB for context_id and user_id
    # not found -> fail
    # if found:
    #   - get output file
    #   - chunk output file
    #   - create vector for cos similarity search
    #   - create BM25 search records
    transcriptions_result = await transcriptions_service.get_transcriptions_result(session, context_id, garage_client,
                                                                                   user_id)
    await rag_service.create_rag(transcriptions_result)
    return None
