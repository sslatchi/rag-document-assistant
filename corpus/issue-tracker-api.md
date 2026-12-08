# Developer Issue Tracker API

A REST API for tracking software issues across teams. Built with **FastAPI**, **SQLAlchemy 2.0** and **PostgreSQL**, with JWT authentication, role-based access control and a full activity history for every issue.

## Features

- **Auth:** register, log in, and get a signed JWT. Passwords are hashed with bcrypt.
- **Roles:** `admin`, `member` and `viewer`. The first account on a new install is the admin.
  | Action | viewer | member | admin |
  |---|:-:|:-:|:-:|
  | Read issues, teams, history | ✓ | ✓ | ✓ |
  | Create, edit, assign, comment | | ✓ | ✓ |
  | Delete issues, change roles | | | ✓ |
- **Teams:** group users. An issue's assignee must belong to the issue's team, and viewers can't be assigned.
- **Search:** full-text match on title and description, filters for status, priority, assignee, team and label, sorting, and pagination.
- **Activity history:** every change (status, priority, assignee, team, labels, comments) is recorded with who did it and when.
- **Tests:** 40 Pytest tests, run against PostgreSQL in CI and SQLite locally.
- **Shipping:** multi-stage Docker image, GitHub Actions CI, and a deploy workflow for AWS ECS Fargate with RDS.

## Run it

With Docker (API + PostgreSQL):

```bash
docker compose up --build
```

Open http://localhost:8000/docs for interactive Swagger docs.

Without Docker (uses a local SQLite file):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

## Try it with curl

```bash
# Register (first user becomes admin) and log in
curl -s -X POST localhost:8000/auth/register -H 'Content-Type: application/json' \
  -d '{"email":"sai@example.com","username":"sai","password":"correct-horse-1"}'
TOKEN=$(curl -s -X POST localhost:8000/auth/login -H 'Content-Type: application/json' \
  -d '{"email":"sai@example.com","password":"correct-horse-1"}' | python -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')

# Create and search issues
curl -s -X POST localhost:8000/issues -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"title":"Login fails with expired refresh token","priority":"high","labels":["auth","bug"]}'
curl -s "localhost:8000/issues?q=login&status=open&sort=-priority" -H "Authorization: Bearer $TOKEN"

# See the history of issue 1
curl -s localhost:8000/issues/1/activity -H "Authorization: Bearer $TOKEN"
```

## Endpoints

| Method | Path | Who |
|---|---|---|
| POST | `/auth/register` | anyone |
| POST | `/auth/login`, `/auth/token` | anyone |
| GET | `/auth/me` | signed in |
| GET | `/users` | signed in |
| PATCH | `/users/{id}/role` | admin |
| POST, GET | `/teams` | member+ to create |
| GET | `/teams/{id}` | signed in |
| POST, DELETE | `/teams/{id}/members[/{user_id}]` | admin or team member |
| POST, GET | `/issues` | member+ to create |
| GET, PATCH, DELETE | `/issues/{id}` | PATCH member+, DELETE admin |
| POST | `/issues/{id}/assign` | member+ |
| POST, GET | `/issues/{id}/comments` | member+ to post |
| GET | `/issues/{id}/activity` | signed in |
| GET | `/health` | anyone |

`GET /issues` query parameters: `q`, `status`, `priority`, `assignee_id`, `unassigned`, `team_id`, `label`, `sort` (`created_at`, `updated_at`, `priority`, each with optional `-` for descending), `limit` (1–100), `offset`.

## Project layout

```
app/
  main.py          app factory, routers, /health
  config.py        settings from environment variables
  database.py      engine, session, Base
  models.py        User, Team, Issue, Label, Comment, ActivityEvent
  schemas.py       Pydantic request and response models
  security.py      bcrypt hashing, JWT encode/decode
  deps.py          current user and role checks
  routers/         auth, users, teams, issues
tests/             Pytest suite
deploy/aws/        ECS task definition
.github/workflows/ CI (lint, tests on Postgres, Docker smoke test) and ECS deploy
```

## Data model

```
users ──< team_members >── teams
  │                          │
  ├── reporter ─┐            │
  └── assignee ─┴──< issues >┘──< issue_labels >── labels
                       ├──< comments
                       └──< activity_events
```

## Tests

```bash
pytest                                   # SQLite in memory
TEST_DATABASE_URL=postgresql+psycopg://tracker:tracker@localhost:5432/tracker_test pytest   # real Postgres
```

## Deploying to AWS

1. Create an RDS PostgreSQL instance and store its URL (`postgresql+psycopg://...`) and a long random `JWT_SECRET` in AWS Secrets Manager.
2. Create an ECR repository and an ECS Fargate cluster and service behind a load balancer.
3. Fill in the account, region and secret ARNs in `deploy/aws/task-definition.json`.
4. In GitHub, add the `AWS_ROLE_ARN` secret and the `AWS_REGION`, `ECR_REPOSITORY`, `ECS_CLUSTER`, `ECS_SERVICE` variables.
5. Run the **Deploy to AWS ECS** workflow from the Actions tab.

Tables are created on startup. For schema changes after launch, add Alembic migrations.
