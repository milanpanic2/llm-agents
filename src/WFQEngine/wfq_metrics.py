from opentelemetry import metrics

_meter = metrics.get_meter("wfq-engine")

WFQ_TASKS_TOTAL = _meter.create_counter(
    "wfq_tasks",
    description="WFQ tasks finished, labelled by table and status (done/failed)",
)
WFQ_TASK_DURATION = _meter.create_histogram(
    "wfq_task_duration", unit="s",
    description="Per-task handler wall time, labelled by table",
)
WFQ_TASKS_INFLIGHT = _meter.create_up_down_counter(
    "wfq_tasks_inflight",
    description="WFQ tasks currently being handled, labelled by table",
)
