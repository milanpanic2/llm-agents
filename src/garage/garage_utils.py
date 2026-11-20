import asyncio

from fastapi import UploadFile
from minio import Minio

from src.errors import BadRequestError
from src.garage.buckets import INGESTIONS_BUCKET


# TODO: rewrite with boto3 async client
async def upload_file_for_ingestion(garage_client: Minio, file: UploadFile):
    if file.filename is None or file.size is None:
        raise BadRequestError("GU-01", "File missing name or size.")
    await asyncio.to_thread(garage_client.put_object, INGESTIONS_BUCKET, file.filename, file.file,
                            content_type="application/octet-stream", length=file.size)
    
    
    