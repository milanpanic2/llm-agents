from fastapi import APIRouter, Depends, UploadFile

from src.garage import garage_utils
from src.routes.dependencies import get_garage_client

router = APIRouter(prefix="/utils/v1", tags=["utils-router"])


@router.post("/upload_file")
async def upload_file_for_ingestion(file: UploadFile, garage_client = Depends(get_garage_client)):
    await garage_utils.upload_file_for_ingestion(garage_client, file)
