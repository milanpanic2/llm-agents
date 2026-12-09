import asyncio
import functools
import logging
from concurrent.futures.thread import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO

import urllib3
from minio import Minio, S3Error
from minio.datatypes import Object
from minio.deleteobjects import DeleteObject
from urllib3 import BaseHTTPResponse

logger = logging.getLogger(__name__)

_NOT_FOUND_CODES = frozenset({"NoSuchKey", "NoSuchObject", "NoSuchBucket"})


class GarageStoreError(Exception):
    """A storage operation failed. Carries a code + detail and chains the underlying
    S3Error/OSError so a host app can map it onto its own error at the boundary; keeping
    it local means this module imports nothing app-specific and stays portable."""

    def __init__(self, code: str, detail: str):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


class ObjectNotFoundError(GarageStoreError):
    """The requested object or bucket does not exist."""


class AsyncGarageStore:
    """Async wrapper over the blocking minio client."""

    def __init__(self, endpoint: str, access_key: str, secret_key: str, pool_size: int):
        self._executor = ThreadPoolExecutor(max_workers=pool_size, thread_name_prefix="garage_store")
        self._client = Minio(
            endpoint=endpoint,
            access_key=access_key,
            secret_key=secret_key,
            region="garage",
            secure=False,
            http_client=urllib3.PoolManager(
                maxsize=pool_size,
                block=True,  # wait for a free connection instead of opening+discarding one
                timeout=urllib3.Timeout(connect=5.0, read=10.0),
                retries=urllib3.Retry(total=2, backoff_factor=0.2),
            ),
        )

    async def _run(self, fn, *args, **kwargs):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, functools.partial(fn, *args, **kwargs))

    async def ensure_bucket(self, bucket_name: str, policy: str | None = None):
        logger.info(f"Ensure bucket: {bucket_name}")
        if await self._run(self._client.bucket_exists, bucket_name):
            logger.info(f"Bucket with name: {bucket_name} already exists. Continuing.")
            return
        logger.info(f"Creating bucket: {bucket_name}")
        await self._run(self._client.make_bucket, bucket_name)
        if policy:
            await self._run(self._client.set_bucket_policy, bucket_name, policy)

    async def put(self, bucket: str, object_name: str, file: BinaryIO, length: int,
                  content_type: str = "application/octet-stream"):
        try:
            logger.info(f"Upload object with name: {object_name} to bucket: {bucket}")
            await self._run(self._client.put_object, bucket, object_name, file,
                            length=length, content_type=content_type)
        except (OSError, ValueError, S3Error) as exc:
            raise GarageStoreError("GS-01", f"Failed to upload object {object_name}") from exc

    async def get(self, bucket: str, object_name: str) -> BaseHTTPResponse:
        try:
            logger.info(f"Get object with name: {object_name} from bucket: {bucket}")
            return await self._run(self._client.get_object, bucket, object_name)
        except S3Error as exc:
            if exc.code in _NOT_FOUND_CODES:
                raise ObjectNotFoundError("GS-02", f"Object {object_name} not found") from exc
            raise GarageStoreError("GS-03", f"Failed to read object {object_name}") from exc

    async def list(self, bucket: str, *, prefix: str = "", recursive: bool = True) -> list[Object]:
        try:
            logger.info(f"List objects with prefix: {prefix} from bucket: {bucket}")
            return await self._run(
                lambda: list(self._client.list_objects(bucket, prefix=prefix, recursive=recursive))
            )
        except S3Error as exc:
            raise GarageStoreError("GS-04", f"Failed to list objects in {bucket}") from exc

    async def stat(self, bucket: str, object_name: str) -> Object:
        try:
            logger.info(f"Check existence of object with name: {object_name} in bucket: {bucket}")
            return await self._run(self._client.stat_object, bucket, object_name)
        except S3Error as exc:
            if exc.code in _NOT_FOUND_CODES:
                raise ObjectNotFoundError("GS-05", f"Object {object_name} not found") from exc
            raise GarageStoreError("GS-06", f"Failed to stat object {object_name}") from exc

    async def remove(self, bucket: str, object_name: str):
        try:
            logger.info(f"Remove object with name: {object_name} from bucket: {bucket}")
            await self._run(self._client.remove_object, bucket, object_name)
        except S3Error as exc:
            raise GarageStoreError("GS-07", f"Failed to remove object {object_name}") from exc

    async def remove_prefix(self, bucket: str, prefix: str):
        logger.info(f"Remove all objects with prefix: {prefix} from bucket: {bucket}")
        def _remove_all() -> list:
            objects = self._client.list_objects(bucket, prefix=prefix, recursive=True)
            delete_list = (DeleteObject(o.object_name) for o in objects if o.object_name is not None)
            return list(self._client.remove_objects(bucket, delete_list))

        try:
            errors = await self._run(_remove_all)
        except S3Error as exc:
            raise GarageStoreError("GS-08", f"Failed to remove prefix {prefix}") from exc
        for error in errors:
            logger.error("failed to delete object during remove_prefix bucket=%s prefix=%s error=%s",
                         bucket, prefix, error)

    async def fput(self, bucket: str, object_name: str, file_path: Path, *, content_type: str = "text/plain"):
        try:
            logger.info(f"Upload object from disk with name: {object_name} to bucket: {bucket}")
            await self._run(self._client.fput_object, bucket, object_name, str(file_path),
                            content_type=content_type)
        except (OSError, S3Error) as exc:
            raise GarageStoreError("GS-09", f"Failed to upload file {object_name}") from exc
        
    async def fget(self, bucket: str, object_name: str, download_path: Path):
        try:
            logger.info(f"Download object to disk with name: {object_name} from bucket: {bucket}")
            await self._run(self._client.fget_object, bucket, object_name, str(download_path))
        except (OSError, S3Error) as exc:
            raise GarageStoreError("GS-10", f"Failed to download file {object_name}") from exc

    async def aclose(self):
        self._executor.shutdown(wait=True, cancel_futures=True)
