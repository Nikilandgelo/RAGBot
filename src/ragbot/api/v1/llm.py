from ragbot.entities.payloads import LLMPayload
from ragbot.services import rag_service

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse


llm_router = APIRouter()

@llm_router.post("/query", response_class=PlainTextResponse)
async def query_llm(body: LLMPayload) -> str:
    return await rag_service.answer(query=body.query)
