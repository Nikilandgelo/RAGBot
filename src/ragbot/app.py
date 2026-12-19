from fastapi import FastAPI
from ragbot.api import api_router

app = FastAPI()
app.include_router(api_router)
