from fastapi import APIRouter

from src.config.settings import settings
from src.routes.llm_agents_router import router as llm_agents_router
from src.routes.utils_router import router as utils_router

router = APIRouter()
router.include_router(llm_agents_router)

if settings.enable_utils_router:
    router.include_router(utils_router)
