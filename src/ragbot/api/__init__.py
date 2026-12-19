from fastapi import APIRouter
from ragbot.api.health import health_router
from ragbot.api.v1 import v1_router

api_router = APIRouter(prefix="/api")
api_router.include_router(health_router, tags=["Health"])
api_router.include_router(v1_router, tags=["V1"])
