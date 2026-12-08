# Distributed Job Processing Engine

A queue-based backend for running asynchronous jobs across many worker processes. Clients submit jobs over a REST API and get an id back at once; workers on any number of machines pick the jobs up from **Redis**, run them, and record every state change in **PostgreSQL**. Failed jobs retry with exponential backoff and land in a dead-letter state after their last attempt.

Built with **Java 21**, **Spring Boot 3**, **Redis**, **PostgreSQL**, **Flyway** and **Docker**.

```
             POST /jobs                         ┌──────────── worker node 1 ───────────┐
 client ───────────────► API node               │  worker-1  worker-2  worker-3  ...   │
                          │  1. INSERT job       └───────▲──────────────────┬───────────┘
                          ▼     (QUEUED)                 │ 3. BRPOP id       │ 4. UPDATE ... WHERE status = 'QUEUED'
                    ┌──────────┐  2. LPUSH id   ┌────────┴──────┐           │    (atomic claim)
                    │PostgreSQL│◄───────────────│     Redis     │           ▼
                    │  jobs    │                │ jobs:ready    │◄── 6. promote due retries
                    └──────────┘◄──────────────│ jobs:delayed  │     (ZREM, then LPUSH)
                          5. SUCCEEDED, or RETRY_SCHEDULED + ZADD, or DEAD
```

## How it works

- **Submit.** `POST /jobs` writes the job to Postgres as `QUEUED`, then pushes its id onto the Redis list `jobs:ready`.
- **Claim.** Each worker thread blocks on `BRPOP`. When it gets an id it runs one conditional `UPDATE ... SET status = 'RUNNING', attempts = attempts + 1 WHERE status = 'QUEUED' ... RETURNING *`. Only one worker can win that update, so a job delivered twice still runs once.
- **Run.** The worker calls the `JobHandler` registered for the job's type.
- **Succeed or retry.** On success the job becomes `SUCCEEDED`. On failure it becomes `RETRY_SCHEDULED` with `next_run_at = now + backoff`, and its id goes into the Redis sorted set `jobs:delayed` scored by that time. Backoff is `base × 2^(attempt−1)`, capped, with ±20% jitter.
- **Promote.** Every 500 ms each node moves due ids from `jobs:delayed` to `jobs:ready`. `ZREM` returns 1 to exactly one node, so an id is promoted once even when every node runs the sweep.
- **Dead-letter.** After `maxAttempts` failures, or when a handler throws `NonRetryableJobException`, the job becomes `DEAD`. `POST /jobs/{id}/retry` gives it a fresh set of attempts.
- **Self-repair.** A sweep every 15 s re-queues jobs whose worker died mid-run (`RUNNING` past a 10-minute lease), and re-enqueues runnable jobs whose Redis entry was lost. Because claims are atomic, re-enqueueing is always safe.

Delivery is at-least-once: a handler can run again if its worker dies after doing the work but before saving the result, so real handlers should be idempotent.

## Run it

```bash
docker compose up --build --scale worker=3
```

This starts Postgres, Redis, one API node (no workers) and three worker nodes with four threads each.

```bash
# Submit a job that fails 60% of the time, so you can watch retries
curl -s -X POST localhost:8080/jobs -H 'Content-Type: application/json' \
  -d '{"type":"image.resize","payload":{"width":640,"durationMs":500,"failRate":0.6},"maxAttempts":4}'

curl -s localhost:8080/jobs/<id>                 # one job
curl -s 'localhost:8080/jobs?status=DEAD'         # dead-letter list
curl -s localhost:8080/jobs/stats                 # counts by status and queue depth
curl -s -X POST localhost:8080/jobs/<id>/retry   # retry a dead job
```

Demo job types: `email.send` (needs `payload.to`), `image.resize`, `report.build`. Each sleeps for `durationMs` and fails with probability `failRate`. Add your own by declaring a bean that implements `JobHandler`.

## API

| Method | Path | Result |
|---|---|---|
| POST | `/jobs` | 202 with the new job. Body: `type`, `payload` (any JSON), optional `maxAttempts` (1–20) |
| GET | `/jobs/{id}` | The job, including attempts, last error and result |
| GET | `/jobs?status=&limit=` | Newest jobs, optionally filtered by status |
| POST | `/jobs/{id}/retry` | 202; re-queues a `DEAD` job, 409 for any other status |
| GET | `/jobs/stats` | Counts by status, ready queue length, delayed retries |
| GET | `/actuator/health` | Health of the app, database and Redis |

Errors use RFC 7807 problem responses.

## Code layout

```
core/       framework-free engine: Job, JobStore, JobQueue, RetryPolicy, JobProcessor,
            WorkerPool, Maintenance, plus in-memory store and queue for tests
store/      PostgresJobStore (JdbcTemplate, conditional updates)
queue/      RedisJobQueue (list for ready jobs, sorted set for delayed retries)
config/     Spring wiring, settings, scheduled maintenance
web/        REST controller, service, error mapping
handlers/   demo job handlers
```

The `core` package has no Spring imports, so the scheduling, retry and concurrency logic is unit tested in milliseconds with in-memory adapters, and the same code runs against Redis and Postgres in production.

## Tests

```bash
mvn test -Pfast     # unit tests only, no Docker needed
mvn verify          # also runs the Testcontainers integration test against real Postgres and Redis
```

- `RetryPolicyTest`: backoff growth, cap and jitter bounds.
- `JobProcessorTest`: success, retry timing, early claims refused, dead-letter, non-retryable errors, duplicate delivery.
- `MaintenanceTest`: crashed workers, lost queue entries, retry promotion.
- `WorkerPoolTest`: 300 jobs, 6 threads, 35% random failures and duplicate deliveries. Checks every job finishes exactly once, never runs twice at the same moment, and never exceeds its attempts.
- `JobEngineIntegrationTest`: the full app over HTTP with Postgres and Redis containers.

## Settings

All under `jobs.*` in `application.yml`, most overridable by environment variables:

| Setting | Default | Env var |
|---|---|---|
| `worker.enabled` | true | `WORKER_ENABLED` |
| `worker.threads` | 4 | `WORKER_THREADS` |
| `default-max-attempts` | 3 | |
| `retry.base` / `retry.max` / `retry.jitter` | 1s / 5m / 0.2 | |
| `maintenance.running-lease` | 10m | |
| `maintenance.orphan-grace` | 30s | |
