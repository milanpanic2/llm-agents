import json

from src.garage.async_garage_store import AsyncGarageStore

IMAGE_TRANSCRIPTIONS_BUCKET = "image-transcriptions-bucket"
INGESTIONS_BUCKET = "ingestions-bucket"
EXAMPLE_PUBLIC_BUCKET = "example-public-bucket"

_PUBLIC_READ_BUCKET_POLICY = {
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Principal": {"AWS": "*"},
            "Action": "s3:GetObject",
            "Resource": "arn:aws:s3:::{_EXAMPLE_PUBLIC_BUCKET}/*",
        },
    ],
}

async def init_garage_store(endpoint: str, access_key: str, secret_key: str, pool_size: int) -> AsyncGarageStore:
    store = AsyncGarageStore(endpoint, access_key, secret_key, pool_size)
    await store.ensure_bucket(IMAGE_TRANSCRIPTIONS_BUCKET)
    await store.ensure_bucket(INGESTIONS_BUCKET)
    await store.ensure_bucket(EXAMPLE_PUBLIC_BUCKET, json.dumps(_PUBLIC_READ_BUCKET_POLICY))
    
    return store
