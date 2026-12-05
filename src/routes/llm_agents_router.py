import asyncio
import logging
from typing import Annotated

from fastapi import APIRouter, File, UploadFile, status
from starlette.responses import StreamingResponse

from src.clients.embedder_client import EmbedderClient
from src.routes.dependencies import DbDep, GarageDep, UserDep
from src.schemas.queue_transcriptions_response import QueuedTranscriptionsResponse
from src.services import rag_service, transcriptions_service
from src.services.transcriptions_service import TranscriptionResult

router = APIRouter(prefix="/llm-agents/v1", tags=["llm-agents"])


logger = logging.getLogger(__name__)


@router.post("/transcription-agent/transcribe/zip",
             response_model=QueuedTranscriptionsResponse,
             status_code=status.HTTP_202_ACCEPTED,
             summary="Queue zip with images for transcriptions",
)
async def queue_images_for_transcriptions(
    upload: Annotated[UploadFile, File()],
    psql_connection: DbDep,
    garage_client: GarageDep,
    user_id: UserDep) -> QueuedTranscriptionsResponse:
    context_id = await transcriptions_service.queue_images_for_transcript_zip(upload, psql_connection, garage_client,
                                                                              user_id)
    return QueuedTranscriptionsResponse(context_id=context_id)


@router.get("/transcription-agent/{context_id}",
             response_model=TranscriptionResult,
             status_code=status.HTTP_200_OK,
             summary="Get progress of image transcriptions for given context id",
)
async def get_results(context_id: str,
                      session: DbDep,
                      garage_client: GarageDep,
                      user_id: UserDep) -> TranscriptionResult:
    return await transcriptions_service.get_results(context_id, session, garage_client, user_id)


@router.get("/transcription-agent/{context_id}/download",
             response_model=None,
             status_code=status.HTTP_200_OK,
             summary="Download text from finished transcriptions for given context id",
             responses={
                 200: {
                     "content": {"text/plain": {}},
                     "description": "Transcription text streamed as a file download",
                 }
             },
)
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


@router.patch("/transcription-agent/{context_id}/retry_failed",
             response_model=None,
             status_code=status.HTTP_200_OK,
             summary="Retry all transcriptions based on context id, if there are failed ones",
)
async def retry_failed(context_id: str,
                       session: DbDep,
                       garage_client: GarageDep,
                       user_id: UserDep):
    await transcriptions_service.retry_failed_transcriptions(session, context_id, garage_client, user_id)
    return None


@router.post("/rag/{context_id}/create")
async def create_rag_from_transcription(context_id: str,
                                        db_session: DbDep,
                                        garage_client: GarageDep,
                                        user_id: UserDep):
    # find records in DB for context_id and user_id
    # not found -> fail
    # if found:
    #   - get output file
    #   - chunk output file
    #   - create vector for cos similarity search
    #   - create BM25 search records
    transcriptions_result = await transcriptions_service.get_transcriptions_result(db_session, context_id,
                                                                                   garage_client, user_id)
    await rag_service.create_rag(transcriptions_result, context_id, user_id, db_session, EmbedderClient(),
                                 transcriptions_service.TRANSCRIPTION_RAG_TABLE_NAME)
    return None
