from sqlalchemy.ext.asyncio import AsyncSession

from src.WFQEngine.wfq_models import FailureReasons, TaskContextProgress, WFQTask
from src.WFQEngine.wfq_repository import WFQRepository


class WFQTaskStore:
    """Public management API over a task table. Clients get exactly these four
    operations — the claim/state-transition methods the engine uses stay internal
    on WFQRepository, which is not exported from the package."""

    def __init__(self, table_name: str):
        self._repo = WFQRepository(table_name)

    async def add_tasks_bulk(self, session: AsyncSession, wfq_tasks: list[WFQTask], user_id: str) -> None:
        await self._repo.add_tasks_bulk(session, wfq_tasks, user_id)

    async def get_progress(self, session: AsyncSession, context_id: str) -> TaskContextProgress:
        return await self._repo.get_progress(session, context_id)

    async def get_failure_reasons(self, session: AsyncSession, context_id: str) -> list[FailureReasons]:
        return await self._repo.get_failure_reasons(session, context_id)

    async def retry_all_failed_tasks(self, session: AsyncSession, context_id: str) -> None:
        await self._repo.retry_all_failed_tasks(session, context_id)
