from fastapi import APIRouter, UploadFile
from starlette import status

from src.config.errors import BadRequestError
from src.garage.garage_client import INGESTIONS_BUCKET
from src.routes.dependencies import GarageDep

router = APIRouter(prefix="/utils/v1", tags=["utils-router"])

# TODO - make it ready to use in production with context_id return and upload in same context_id another file
@router.post("/upload_file",
             response_model=None,
             status_code=status.HTTP_200_OK,
             summary="Upload a file to Garage (S3) for RAG ingestion",
) 
async def upload_file_for_rag_embedding(file: UploadFile, garage_store: GarageDep):
    if file.filename is None or file.size is None:
        raise BadRequestError("UR-01", "File missing name or size.")
    
    await garage_store.put(
        INGESTIONS_BUCKET, file.filename, file.file, length=file.size, content_type="application/octet-stream")

