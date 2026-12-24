import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI

from ragbot.api import api_router
from ragbot.adapters import s3_adapter
from ragbot.services import s3_polling_manager


@asynccontextmanager
async def lifespan(app):
    await s3_adapter.connect()
    task = asyncio.create_task(s3_polling_manager.run())
    try:
        yield
    finally:
        s3_polling_manager.stop_event.set()
        task.cancel()
        _, _ = await asyncio.wait([task], timeout=10, return_when=asyncio.FIRST_COMPLETED)
        await s3_adapter.close()


app = FastAPI(lifespan=lifespan)
app.include_router(api_router)
