from contextlib import AsyncExitStack

from ragbot.settings import settings

from aiobotocore.session import get_session, AioBaseClient


class ObjectNotFoundError(Exception):
    pass


class S3Adapter:

    def __init__(self):
        self._session = get_session()
        self._exit_stack = AsyncExitStack()
        self.client: AioBaseClient | None = None

    async def connect(self):
        self.client = await self._exit_stack.enter_async_context(
            self._session.create_client(
                service_name="s3",
                region_name=settings.S3_REGION,
                endpoint_url="https://storage.yandexcloud.net",
                aws_access_key_id=settings.S3_ACCESS_KEY,
                aws_secret_access_key=settings.S3_SECRET_KEY
            )
        )

    async def close(self):
        await self._exit_stack.aclose()

    async def read_object(self, key: str) -> tuple[str, bytes]:
        try:
            response = await self.client.get_object(Bucket=settings.S3_BUCKET, Key=key)
        except self.client.exceptions.NoSuchKey as error:
            raise ObjectNotFoundError(key) from error

        async with response["Body"] as stream:
            return response["ETag"], await stream.read()

    async def head_object(self, key: str) -> dict:
        try:
            response = await self.client.head_object(Bucket=settings.S3_BUCKET, Key=key)
        except self.client.exceptions.NoSuchKey as error:
            raise ObjectNotFoundError(key) from error

        return response


s3_adapter = S3Adapter()
