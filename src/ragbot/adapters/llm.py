from openai import AsyncOpenAI
from openai.types.responses.response import Response
from ragbot.settings import settings
from ragbot.logger import rag_logger


class LLMAdapter:
    def __init__(self):
        self.client = AsyncOpenAI(
            api_key=settings.API_KEY,
            base_url="https://ai.api.cloud.yandex.net/v1",
            project=settings.FOLDER_ID
        )
        self.model = f"gpt://{settings.FOLDER_ID}/{settings.LLM_MODEL_NAME}"

    async def call(self, query: str, instructions: str) -> str:
        response: Response = await self.client.responses.create(
            model=self.model,
            instructions=instructions,
            input=query,
            reasoning={
                "effort": "low"
            }
        )
        rag_logger.debug(response.model_dump())
        return response.output_text

llm_adapter = LLMAdapter()
