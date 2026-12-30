import asyncio
import logging
from typing import Annotated

from fastapi import APIRouter, File, UploadFile, status
from starlette.responses import StreamingResponse

from src.routes.dependencies import DbDep, EmbedderClientDep, GarageDep, LLMDep, RerankerClientDep, UserDep
from src.schemas.queue_transcriptions_response import QueuedTranscriptionsResponse
from src.services import transcriptions_service
from src.services.transcriptions_service import TranscriptionResult

router = APIRouter(prefix="/llm-agents/v1", tags=["llm-agents"])


logger = logging.getLogger(__name__)


@router.post("/transcription-agent/transcribe/zip",
             response_model=QueuedTranscriptionsResponse,
             status_code=status.HTTP_202_ACCEPTED,
             summary="Queue zip with images for transcriptions.",
)
async def queue_images_for_transcriptions(upload: Annotated[UploadFile, File()],
                                          psql_connection: DbDep,
                                          garage_client: GarageDep,
                                          user_id: UserDep) -> QueuedTranscriptionsResponse:
    context_id = await transcriptions_service.queue_images_from_zip(upload, psql_connection, garage_client,
                                                                    user_id)
    return QueuedTranscriptionsResponse(context_id=context_id)


@router.post("/transcription-agent/transcribe/images",
             response_model=QueuedTranscriptionsResponse,
             status_code=status.HTTP_202_ACCEPTED,
             summary="Queue loose image files for transcriptions.",
)
async def queue_image_files_for_transcriptions(uploads: Annotated[list[UploadFile], File()],
                                               psql_connection: DbDep,
                                               garage_client: GarageDep,
                                               user_id: UserDep) -> QueuedTranscriptionsResponse:
    context_id = await transcriptions_service.queue_images_from_files(uploads, psql_connection, garage_client,
                                                                      user_id)
    return QueuedTranscriptionsResponse(context_id=context_id)


@router.get("/transcription-agent/{context_id}",
             response_model=TranscriptionResult,
             status_code=status.HTTP_200_OK,
             summary="Get progress of image transcriptions for given context id.",
)
async def get_results(context_id: str,
                      session: DbDep,
                      garage_client: GarageDep,
                      user_id: UserDep) -> TranscriptionResult:
    return await transcriptions_service.get_results(context_id, session, garage_client, user_id)


@router.get("/transcription-agent/{context_id}/download",
             response_model=None,
             status_code=status.HTTP_200_OK,
             summary="Download text from finished transcriptions for given context id.",
             responses={
                 200: {
                     "content": {"text/plain": {}},
                     "description": "Transcription text streamed as a file download.",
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
             summary="Retry all transcriptions based on context id, if there are failed ones.",
)
async def retry_failed(context_id: str,
                       session: DbDep,
                       garage_client: GarageDep,
                       user_id: UserDep):
    await transcriptions_service.retry_failed_transcriptions(session, context_id, garage_client, user_id)
    return None


@router.post("/rag/{context_id}/create",
             response_model=None,
             status_code=status.HTTP_200_OK,
             summary="Create hybrid-search RAG records from finished transcription job based on context_id.",
)
async def create_rag_from_transcription(context_id: str,
                                        db_session: DbDep,
                                        object_storage: GarageDep,
                                        embedder_client: EmbedderClientDep,
                                        user_id: UserDep):
    await transcriptions_service.create_rag_from_transcription(context_id, db_session, object_storage, embedder_client,
                                                               user_id)
    return None


@router.post("/rag/get_answers",
             response_model=str,
             status_code=status.HTTP_200_OK,
             summary="Get an answer from hybrid-search RAG records created from transcription job base on context_id"
)
async def get_answers_from_rag_transcription(prompt: str,
                                             user_id: UserDep,
                                             db_session: DbDep,
                                             embedder_client: EmbedderClientDep,
                                             reranker_client: RerankerClientDep,
                                             llm_model: LLMDep):
    response = await transcriptions_service.get_rag_answers_for_transcription(prompt, user_id, db_session,
                                                                              embedder_client, reranker_client,
                                                                              llm_model)

    return response
