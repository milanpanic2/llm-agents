import argparse
import asyncio
import logging
import os
import re
import shutil
import tempfile

import cyrtranslit
from minio import Minio

from src.config.settings import settings
from src.garage.garage_client import INGESTIONS_BUCKET

logger = logging.getLogger(__name__)


_CHUNK_BOUNDARY = re.compile(r"^\s*Члан\s+\d+", re.IGNORECASE)  # new article starts a new chunk


async def _ingest_chunk(chunk: str) -> None:
    latin_chunk = cyrtranslit.to_latin(chunk, "sr")
    # TODO: embed latin_chunk, store, ...
    _ = latin_chunk


async def _ingest_one(garage_client: Minio, file_name: str) -> None:
    workdir = tempfile.mkdtemp()
    try:
        local_path = os.path.join(workdir, "ingestion_file")
        await asyncio.to_thread(garage_client.fget_object, INGESTIONS_BUCKET, file_name, local_path)
        with open(local_path, encoding="utf-8") as f:
            chunk_lines: list[str] = []
            for line in f:
                if _CHUNK_BOUNDARY.match(line) and chunk_lines:
                    await _ingest_chunk("".join(chunk_lines))
                    chunk_lines = []
                chunk_lines.append(line)
            if chunk_lines:
                await _ingest_chunk("".join(chunk_lines))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


async def _run(file_names: list[str]) -> None:
    garage_client = Minio(
        endpoint=settings.garage_endpoint,
        access_key=settings.garage_access_key,
        secret_key=settings.garage_secret_key,
        region="garage",
        secure=False
    )
    for file_name in file_names:
        await _ingest_one(garage_client, file_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file-name", dest="file_names", nargs="+", required=True)
    args = parser.parse_args()

    asyncio.run(_run(args.file_names))


if __name__ == "__main__":
    main()
