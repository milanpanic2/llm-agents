import asyncio
from collections.abc import AsyncIterator

from urllib3 import BaseHTTPResponse


async def create_rag(file_object: BaseHTTPResponse):
    #   - chunk output file
    #   - create vector for cos similarity search
    #   - create BM25 search records
    async for text_chunk in chunk_file(file_object):
        if text_chunk:
            await create_embedding_vector(text_chunk)
            await create_bm25_record(text_chunk)
    return None


async def chunk_file(file_object: BaseHTTPResponse) -> AsyncIterator[str]:
    try:
        file_text = await asyncio.to_thread(file_object.read)
        print(file_text)
        yield "" # TODO: finish
    finally:
        file_object.close()
        file_object.release_conn()


async def create_bm25_record(text_chunk: str = ""):
    if not text_chunk:
        return None


    return None


async def create_embedding_vector(text_chunk: str):
    return None
