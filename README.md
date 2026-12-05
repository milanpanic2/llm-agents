# LLM agents service

This service is for defining llm agents for working on concisely
divided tasks using pydantic AI and plain python code. It is designed
to deploy and run inside a kubernetes cluster similar to:
([homelab setup](https://github.com/milanpanic2/homelab-main)).


## Transcriptions agent

Transcribes handwritten or printed pages into text with a self-hosted vision LLM.
Upload a zip of photos, get back one text file — 70 pages in ~3 minutes instead of
weeks by hand. Built with FastAPI, pydantic-ai, a fair Postgres-backed task queue,
Garage S3 and llama-server, preferably running on Kubernetes.

**Highlights**
- [Fair task queue on PostgreSQL](#why-postgresql): `SKIP LOCKED` + per-user [longest idle scheduling](#licq-and-fifo-workers), no extra broker
- [Lazy result merge](#lazy-result-merge): per-image outputs stitched into one file on the first finished read, idempotent so re-reads and retries are safe
- [Measured](#performance): 70 handwritten pages in ~3 min on one GPU, ~150–350 MiB per pod


### C2 Diagram

```mermaid
flowchart TB
    user([User])

    subgraph pod["llm-agents pod · FastAPI process · PgFairQ workers"]
        direction LR
        api["API<br/>auth, zip validation, queuing, results"]
        pfq["PgFairQ<br/>LICQ + FIFO workers"]
        ts["Transcription Service<br/>handler + merge on read"]
        pfq -->|"runs per task"| ts
    end

    psql[("PostgreSQL<br/>task queue")]
    garage[("Garage S3<br/>images + transcripts")]
    llm["llama-server<br/>Qwen3.6-35B-A3B with vision"]

    user -->|"HTTPS + JWT"| api
    api -->|"queue tasks,<br/>read progress"| psql
    api -->|"upload images,<br/>stream output.txt"| garage
    pfq -->|"claim tasks,<br/>update status"| psql
    ts -->|"read image,<br/>write text, merge"| garage
    ts -->|"transcribe image"| llm
```

PgFairQ is generic: it's constructed on app startup (or
can be run as a separate deployment), receives the transcription logic as
a handler_func callback and the sql claim query as a parameter, so it can run a
wider range of tasks in a wide ordering range. See the
[PgFairQ README](https://github.com/milanpanic2/pgfairq)
for PgFairQ construction.


### Main workflows
#### Upload
```mermaid
sequenceDiagram
    actor User
    participant API
    participant Garage as Garage S3
    participant DB as PostgreSQL

    User->>API: POST /transcribe/zip (JWT + zip)
    break invalid or expired JWT
        API-->>User: 401
    end
    API->>API: validate zip (≤100 images, ≤40 MiB each, real JPEG/PNG/MPO)
    break invalid zip
        API-->>User: 400 (ZIP-01 / 02 / 03 / 04 / 05 / 06)
    end
    loop each image
        API->>Garage: put {context_id}/{0000_name}
    end
    break any upload failed
        API->>Garage: delete {context_id}/*
        API-->>User: 500 (TS-01)
    end
    API->>DB: insert one pending task per image
    API-->>User: 202 Accepted {context_id}
```
#### Processing
```mermaid
sequenceDiagram
    participant PFQ as PgFairQ
    participant DB as PostgreSQL
    participant T as Transcription Service
    participant Garage as Garage S3
    participant LLM as llama-server (Qwen3.6 vision)

    loop every worker, until cancelled
        PFQ->>DB: claim next task (LICQ or FIFO)
        PFQ->>+T: handler_func(task)
        T->>Garage: read image
        T->>LLM: transcribe image
        LLM-->>T: text
        T->>Garage: write outputs/{0000_name}.txt
        T-->>-PFQ: ok / raises
        PFQ->>DB: mark done or failed, count context progress
        Note over PFQ: continue loop - no completion step,<br/>outputs are merged later on the first finished read
    end
```

### State diagram of a task
```mermaid
stateDiagram-v2
    [*] --> pending: image uploaded
    pending --> running: claimed
    running --> done: success
    running --> failed: handler_func failed
    failed --> pending: retry failed
    done --> [*]
    failed --> [*]
    note left of running
        stale > time interval in min (worker died, or restarted)
        → reclaim and run again
    end note
```

### Design decisions

#### PostgreSQL as tasks queue
##### Why PostgreSQL

1. `FOR UPDATE SKIP LOCKED` lets many workers claim tasks concurrently without collisions or waiting.
2. The claim order is just an SQL `ORDER BY`, so fairness strategies (LICQ, FIFO, priority tiers) are one query each.
3. Tasks, progress and ownership live in the same transactional store; no second system to keep in sync.


##### Why not Redis:
1. Gives the ability to easily add and remove running tasks
instead of changing the status, BUT additionally needs to keep track of
pending tasks in PostgreSQL, which adds another source of truth
that need to be in-sync with Redis
2. With TaskIQ - gives the ability to run tasks
in separate workers, BUT its main use case is retryable
long-running tasks and waits for result, and the ordering is FIFO.


##### Why not RabbitMQ with TaskIQ:
1. Gives the ability to run tasks in separate workers,
BUT its main use case is retryable long-running tasks and waits
for result, and the ordering is FIFO.

##### Why not Kafka
1. Consumer groups give concurrent consumers, BUT delivery to external side effects
   (LLM call, S3 write) is at-least-once, so it needs an idempotent consumer: a
   deduplication table of processed message ids, checked on every consume.
   This queue is at-least-once too, but the task's
   `status` already is that deduplication record, updated in the same transaction as
   the claim, and handlers are idempotent (they overwrite the same output object).
2. A partition is an ordered log consumed by offset, so "take the task of the user who
   waited longest" (LICQ) can't be expressed. Here every claim strategy is one SQL
   `ORDER BY`.


#### Why PgFairQ with LICQ and FIFO workers

For agentic LLM work throughput and reliability are
the main concerns, instead of request latency. Constrained llm resources
makes it so that only few concurrent inferences can be run, and in
those cases, basic FIFO ordering does not cut it. e.g. users
with small number of images are waiting for a user with big number
of images to finish in order for their work to start.

PgFairQ provides a type that, given 2 params: a handler
function and a task claim query, makes it easy
to do any kind of task processing, and in any order desired.

##### LICQ and FIFO workers

The 2 different kinds of SQL query claims used are based on
LICQ (longest idle context queuing), and FIFO (first in, first out).

FIFO gives the system an ability to consistently work on oldest
submitted tasks, so that no user waits too long, while LICQ makes
it possible so that small contexts don't have to wait
behind big contexts before starting. It selects a task from
the context whose most recent started_at is the oldest, meaning
the context that was idle the longest compared to other contexts,
or is NULL, meaning never worked on this context's tasks.

##### Lazy result merge

Workers only ever write one per-image output; there is no completion step running inside
the worker loop. The single downloadable `output.txt` is produced lazily, the first time a
caller fetches results for a finished context (`get_results` →
`_finalize_transcription_result`), by stitching every `outputs/*` object into one file.

Doing the merge on read sidesteps the concurrency problem a worker-side completion callback
had: when two workers finish the last tasks of a context at the same moment, both (or
neither) could see "all tasks finished" and trigger the merge. On read a single reader does
it, and it is made idempotent with a cheap existence check — if `output.txt` already exists
the merge is skipped and returns immediately. Retrying a failed context drops the stale
`output.txt`, so the next finished read re-merges with the corrected results.

##### Stale tasks reclaim

Because the workers can be started and restarted whenever, a worker
can be interrupted while working on a 'running' task. So a reclaim
mechanism is needed that checks for 'running' tasks that are
in 'running' state for longer than a certain amount of time (reclaim time).
If such a task is found, the handler_func is called for it, and on
finishing, the worker loop is resumed.
`Note: the reclaim time should always be longer than 1 task
takes to complete with retry, so no currently 'running' tasks are reclaimed`


### Performance

The image below shows the metrics of the transcriptions agent
while running. The submitted zip file is 212 MiB,
has 70 jpeg images taken with an iPhone 17 around 3-4 MiB each.
Each page is downscaled with Pillow before transcription, which cuts the
vision tokens per page and gives a >2x speedup.
It is done in ~3 minutes, each image taking ~6-7 seconds.
4 concurrent workers, 2 FIFO and 2 LICQ are running.
![transcription agent metrics while running](./nvidia_metrics_helper_app/metrics.png)
- the GPU is saturated, and the bottleneck is prefill of ~1.8k image tokens per page (down from ~4k before downscaling), not the app
- the speedup's expense is memory and CPU: Pillow decodes each page into full-size raw pixels (much larger than the ~3-4 MiB compressed file) before downscaling, so CPU is higher and RAM spikes to ~350 MiB during concurrent decodes, then falls back to a ~150 MiB baseline
- ~23 images/min for a single zip; with 5 contexts running at once (350 images) ~35 images/min, ~10 min total


### API

| endpoint                                                            |                 purpose                  |                                    error codes |
|:--------------------------------------------------------------------|:----------------------------------------:|-----------------------------------------------:|
| POST: /llm-agents/v1/transcription-agent/transcribe/zip             | submit zip file for image transcriptions | ZIP-01, ZIP-02, ZIP-03, ZIP-04, ZIP-05, ZIP-06 |
| GET: /llm-agents/v1/transcription-agent/{context_id}                |   get progress of the submitted images   |                                          TS-04 |
| GET: /llm-agents/v1/transcription-agent/{context_id}/download       |    download transcribed file if ready    |              TS-07, TS-08, TS-09, TS-10, TS-11 |
| PATCH: /llm-agents/v1/transcription-agent/{context_id}/retry_failed | retry failed for context if failed tasks |                                          TS-05 |


### Future work
rate limiting / quotas, Stripe, presigned garage downloads,
alembic migrations, a retention job, tests.
