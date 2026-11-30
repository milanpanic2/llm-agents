import json

from sqlalchemy import RowMapping, text
from sqlalchemy.ext.asyncio import AsyncSession

from src.WFQEngine.wfq_models import FailureReasons, TaskContextProgress, WFQTask, WFQTaskStatus


class WFQRepository:
    def __init__(self, table_name: str):
        self.table_name = table_name

    async def add_tasks_bulk(self, session: AsyncSession, wfq_tasks: list[WFQTask], user_id: str) -> None:
        # payload is a dict in memory; the asyncpg jsonb codec encodes a JSON *string*, so dump it here.
        sql = text(f"""INSERT INTO {self.table_name} (context_id, status, payload, created_by)
                       VALUES (:context_id, 'pending', :payload, :created_by)""")
        await session.execute(sql,
                              [{"context_id": task.context_id,
                                "payload": json.dumps(task.payload),
                                "created_by": user_id}
                               for task in wfq_tasks])

    async def get_progress(self, session: AsyncSession, context_id: str) -> TaskContextProgress:
        sql = text(f"""SELECT max(created_by)                           AS created_by,
                              count(*)                                  AS total,
                              count(*) FILTER (WHERE status = 'done')   AS done,
                              count(*) FILTER (WHERE status = 'failed') AS failed
                       FROM {self.table_name}
                       WHERE context_id = :context_id""")
        counts = (await session.execute(sql, {"context_id": context_id})).mappings().one()
        return TaskContextProgress(**counts)

    async def get_failure_reasons(self, session: AsyncSession, context_id: str) -> list[FailureReasons]:
        sql = text(f"""SELECT id, failure_reason
                       FROM {self.table_name}
                       WHERE context_id = :context_id AND status = 'failed'
                       ORDER BY finished_at DESC""")
        rows = (await session.execute(sql, {"context_id": context_id})).mappings().all()
        return [FailureReasons(**row) for row in rows]

    async def retry_all_failed_tasks(self, session: AsyncSession, context_id: str) -> None:
        sql = text(f"""UPDATE {self.table_name}
                       SET status = 'pending', failure_reason = '', started_at = NULL, finished_at = NULL
                       WHERE context_id = :context_id AND status = 'failed'""")
        await session.execute(sql, {"context_id": context_id})

    async def claim_one(self, session: AsyncSession, sql_claim: str) -> RowMapping | None:
        """Calls the given sql_claim query on WFQEngine object creation - async safe"""
        sql = text(sql_claim.format(table_name=self.table_name))
        return (await session.execute(sql)).mappings().first()

    async def claim_for_retry(self, session: AsyncSession, retry_interval: float) -> RowMapping | None:
        """Outputs an element that is with 'running' status older than the given retry_interval
        Note: retry_interval should be longer than expected longest time for a task to finish.
        Otherwise, a running task is retried"""
        sql = text(f"""
            UPDATE {self.table_name} t
            SET started_at = now()
            WHERE t.id = (
                SELECT t2.id
                FROM {self.table_name} t2
                WHERE t2.status = 'running'
                  AND t2.started_at < now() - (:retry_interval * interval '1 minute')
                ORDER BY t2.started_at ASC
                FOR UPDATE OF t2 SKIP LOCKED
                LIMIT 1
            )
            RETURNING t.*;""")
        return (await session.execute(sql, {"retry_interval": retry_interval})).mappings().first()

    async def update_state_and_count(self, session: AsyncSession, task_id: str, context_id: str,
                                     status: WFQTaskStatus, failure_reason: str = "") -> TaskContextProgress:
        """Helper function that acquires lock on context_id,
        so no 2 or more concurrent taskiq can read same counts after updating. - async safe
        task_id - task to update status of, context_id - task is part of this context, so lock on it,
        status - to which status to update, failure_reason = is set only if task failed, for easier debug"""
        await session.execute(
            text("SELECT pg_advisory_xact_lock(hashtext(:context_id))"),
            {"context_id": context_id})
        await session.execute(
            text(f"""UPDATE {self.table_name}
                     SET status = :status, failure_reason = :failure_reason, finished_at = now()
                     WHERE context_id = :context_id AND id = :task_id"""),
            {"context_id": context_id, "task_id": task_id, "status": status, "failure_reason": failure_reason})
        counts = (await session.execute(
            text(f"""SELECT count(*)                                AS total,
                            count(*) FILTER (WHERE status = 'done')   AS done,
                            count(*) FILTER (WHERE status = 'failed') AS failed
                     FROM {self.table_name} WHERE context_id = :context_id"""),
            {"context_id": context_id})).mappings().one()
        return TaskContextProgress(**counts)

    async def fail_whole_context(self, session: AsyncSession, context_id: str, failure_reason: str) -> None:
        """Helper function used to set all taskiq' statuses to 'failed' for a given context_id"""
        sql = text(f"""UPDATE {self.table_name} t
                       SET status = 'failed', failure_reason = :failure_reason
                       WHERE t.context_id = :context_id""")
        await session.execute(sql, {"context_id": context_id, "failure_reason": failure_reason})
