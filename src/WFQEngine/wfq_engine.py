import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from sqlalchemy import RowMapping
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.database.models import Base

from . import wfq_metrics
from .wfq_models import TaskContextProgress, WFQTask, WFQTaskStatus
from .wfq_repository import WFQRepository

logger = logging.getLogger(__name__)


class _TaskLog(logging.LoggerAdapter):
    """Bakes task_id + context_id into every message, so per-task lines are grep-able
    without hand-writing the ids each time."""

    def process(self, msg, kwargs):
        extra = self.extra or {}
        return f"[task={extra.get('task_id')} ctx={extra.get('context_id')}] {msg}", kwargs


class WFQEngine:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession],
                 table_name: str,
                 sql_claim: str,
                 handler_func: Callable[[WFQTask], Awaitable[None]],
                 retry_interval: float = 5,
                 metrics_enabled: bool = False):
        logger.info("initializing WFQEngine table=%s", table_name)
        self.session_factory = session_factory
        self.repo = WFQRepository(table_name)
        self.table_name = table_name
        self.sql_claim = sql_claim
        self.handler_func = handler_func
        self.retry_interval = retry_interval # must stay above the max task time (LLM 2×120 s + Garage I/O)
        self.metrics_enabled = metrics_enabled


    async def create_table(self):
        """Create the needed postgresql table for task tracking. Schema is defined once on the
        WFQTask model; this just materializes it (idempotent)."""

        logger.info("creating table=%s", self.table_name)
        async with self.session_factory.begin() as session:
            conn = await session.connection()
            await conn.run_sync(Base.metadata.create_all)


    @asynccontextmanager
    async def run_workers(self, count: int) -> AsyncIterator[None]:
        """Spawn `count` background workers for the lifetime of the context, cancelling and
        draining them on exit. Generic lifecycle primitive: the caller chooses how to scope it
        (`async with`, `AsyncExitStack`, `asyncio.TaskGroup`, ...)."""

        logger.info("starting %d workers table=%s", count, self.table_name)
        workers = [asyncio.create_task(self._worker(f"w{i}")) for i in range(count)]
        try:
            yield
        finally:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            logger.info("workers stopped table=%s", self.table_name)


    async def _worker(self, worker_name):
        """Worker function that runs until cancelled. Pings every 5 seconds if there is work submitted.
        First run long overdue 'running' taskiq, then run pending taskiq depending on chosen self.sql_claim
        Note: long overdue 'running' taskiq should be a rare occurrence. ex. interrupted worker mid execution"""

        logger.info("wfq worker started worker=%s table=%s", worker_name, self.table_name)
        while True:
            try:
                while True:
                    task: RowMapping | None = await self._claim_for_retry()
                    if task is not None:
                        logger.info("reclaimed stale task task_id=%s", task["id"])
                        await self._do_work(task)
                        continue
                    task = await self._claim_one()  # sql_claim
                    if task is None:
                        logger.debug("no taskiq; sleeping worker=%s table=%s", worker_name, self.table_name)
                        break
                    logger.info("claimed task task_id=%s", task["id"])
                    await self._do_work(task)
            except asyncio.CancelledError:
                logger.info("wfq worker cancelled worker=%s", worker_name)
                raise
            except Exception as exc:
                logger.exception(f"wfq worker loop error worker={worker_name}; backing off. reason: {exc}")
            await asyncio.sleep(5)


    async def _claim_one(self) -> RowMapping | None:
        async with self.session_factory.begin() as session:
            return await self.repo.claim_one(session, self.sql_claim)


    async def _claim_for_retry(self) -> RowMapping | None:
        async with self.session_factory.begin() as session:
            return await self.repo.claim_for_retry(session, self.retry_interval)


    async def _do_work(self, task: RowMapping):
        """Main thing a task does. Calls the given handler_func on WFQEngine object creation.
        Any exception from either is caught and recorded as the task's failure_reason, so a task never gets
        stuck in 'running' because of an error we didn't anticipate."""

        log = _TaskLog(logger, {"task_id": task["id"], "context_id": task["context_id"]})
        attrs = {"table": self.table_name}
        if self.metrics_enabled:
            wfq_metrics.WFQ_TASKS_INFLIGHT.add(1, attrs)
        started = time.perf_counter()
        try:
            await self.handler_func(WFQTask(**task))
        except Exception as exc:
            reason = repr(exc)
            log.warning("task failed: %s", reason, exc_info=exc)
            if self.metrics_enabled:
                wfq_metrics.WFQ_TASKS_TOTAL.add(1, {**attrs, "status": "failed"})
            await self._update_task_state_and_get_count(
                task["id"], task["context_id"], WFQTaskStatus.FAILED, reason)
        else:
            if self.metrics_enabled:
                wfq_metrics.WFQ_TASKS_TOTAL.add(1, {**attrs, "status": "done"})
            counts = await self._update_task_state_and_get_count(
                task["id"], task["context_id"], WFQTaskStatus.DONE)
            log.info("task done (%s/%s in context)", counts.done + counts.failed, counts.total)
        finally:
            if self.metrics_enabled:
                wfq_metrics.WFQ_TASKS_INFLIGHT.add(-1, attrs)
                wfq_metrics.WFQ_TASK_DURATION.record(time.perf_counter() - started, attrs)


    async def _update_task_state_and_get_count(self, task_id: str, context_id: str,
                                               status: WFQTaskStatus, failure_reason: str = "") -> TaskContextProgress:
        logger.debug("update task_id=%s -> status=%s %s", task_id, status, failure_reason)
        async with self.session_factory.begin() as session:
            counts = await self.repo.update_state_and_count(session, task_id, context_id, status, failure_reason)
        logger.debug("update task_id=%s done, counts=%s", task_id, counts)
        return counts


    async def _fail_whole_context(self, failure_reason: str, context_id: str):
        async with self.session_factory.begin() as session:
            await self.repo.fail_whole_context(session, context_id, failure_reason)
