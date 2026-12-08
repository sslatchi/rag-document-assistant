# AI Code Review and Security Assistant

Reviews code changes for security issues and likely bugs. A fast rule-based scanner runs first; an LLM pass then adds context-aware findings. Both merge into one report that a React app shows line by line, with a suggested fix for each finding.

**Stack:** Python, FastAPI, TypeScript, React, Vite, and the Anthropic or OpenAI API.

## What it does

- **Reviews a whole file or a `git diff`.** In diff mode only the lines the change adds are reported, the way a reviewer comments on a pull request.
- **Static rules (22 of them).** For Python they walk the syntax tree, so they see real calls and keyword arguments rather than text: comments and strings don't trigger them. If a diff fragment can't be parsed on its own, line patterns take over. Covers SQL injection, shell injection, `eval`, unsafe deserialization, unverified JWTs, weak hashes, disabled TLS checks, debug mode, hardcoded and known-format secrets (AWS, GitHub, Stripe, Slack, private keys), insecure randomness, XSS sinks, tokens in `localStorage`, mutable defaults, swallowed exceptions and more. Each has a severity, a CWE link and a suggested fix.
- **LLM pass.** The model gets the code with line numbers, the list of lines it may comment on, and the rule findings so it doesn't repeat them. It answers in JSON, which is validated: malformed items and findings on lines outside the change are dropped. The prompt treats the code as untrusted data so instructions hidden in it are ignored.
- **Merge.** Rule findings win when both flag the same line at the same severity. Results sort by severity, then file and line.
- **Fails soft.** With no API key, or if the model call fails, you still get the full rule report and a note saying why the AI pass is missing.
- **CLI for CI.** `git diff | python -m app.cli -` prints findings and exits non-zero on high-severity issues. This repo's own CI runs it on every pull request.

```
          code or diff
               │
     ┌─────────▼─────────┐        ┌──────────────────────┐
     │  rule engine      │        │  LLM reviewer        │
     │  Python AST,      │──────► │  numbered code +     │
     │  regex, secrets   │ rule   │  rule findings ──►   │
     └─────────┬─────────┘ hits   │  JSON, validated     │
               │                  └──────────┬───────────┘
               └──────────► merge ◄──────────┘
                              │
                     report: summary + findings
                              │
                     React UI  /  CLI exit code
```

## Run it

With Docker (builds the React app and serves it from the API):

```bash
docker build -t code-review .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... code-review
# open http://localhost:8000
```

For development, in two terminals:

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # add an API key, or leave it blank for rules only
uvicorn app.main:app --reload   # http://localhost:8000/docs

cd frontend
npm install
npm run dev                     # http://localhost:5173, forwards /api to :8000
```

## Use it from the command line

```bash
cd backend
python -m app.cli --file ../examples/vulnerable_app.py --no-llm
git diff main... | python -m app.cli -              # review your branch
python -m app.cli changes.diff --fail-on medium     # stricter CI gate
```

```
high   ../examples/vulnerable_app.py:20  PY001  SQL built with string formatting
       The query is built from strings at runtime, so user input can change the SQL (SQL injection).
high   ../examples/vulnerable_app.py:26  PY004  Unsafe deserialization
...
11 findings (5 high, 3 medium, 3 low). AI pass: skipped.
```

## API

`POST /api/review`

```json
{ "code": "import pickle\n...", "filename": "loader.py", "language": "auto", "llm": true }
```

or `{ "diff": "<output of git diff>" }`. Returns:

```json
{
  "summary": { "total": 2, "high": 1, "medium": 1, "low": 0, "files": 1 },
  "findings": [
    { "rule_id": "PY004", "source": "rule", "severity": "high", "title": "Unsafe deserialization",
      "message": "...", "fix": "data = json.loads(raw)", "cwe": "CWE-502",
      "file": "loader.py", "line": 5, "snippet": "return pickle.loads(request.data)" }
  ],
  "llm": { "enabled": true, "status": "ok", "model": "claude-sonnet-5-5", "detail": null }
}
```

`GET /api/rules` lists every rule. `GET /health` reports whether an LLM is configured.

## Settings

| Variable | Default | |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic`, `openai` (or any compatible server), or `none` |
| `ANTHROPIC_API_KEY` | | Turns on the AI pass with Anthropic |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | | For the OpenAI-compatible provider |
| `LLM_MODEL` | `claude-sonnet-5-5` | Model name for the chosen provider |
| `LLM_TIMEOUT_SECONDS` | `60` | |

## Tests

```bash
cd backend && pytest          # 81 tests: every rule (true and false positives), diff parsing,
                              # LLM output validation, provider requests, API and CLI
cd frontend && npm test       # sorting, grouping and highlighting helpers
```

LLM calls are tested with `httpx.MockTransport`, so the suite needs no network or API key.

## Layout

```
backend/app/
  main.py            FastAPI app; serves the built React app when present
  review.py          runs rules, then the LLM, then merges
  rules/catalog.py   every rule: severity, message, fix, CWE, fallback pattern
  rules/python_ast.py  syntax-tree checks for Python
  rules/engine.py    language detection, whole-file and diff scanning
  diff.py            unified diff parser (tracks new-file line numbers)
  llm.py             prompt, Anthropic and OpenAI clients, output validation, merge
  cli.py             command-line reviewer and CI gate
frontend/src/
  App.tsx            input, results, summary
  components/        CodeView (highlighted lines), FindingCard
  lib.ts             sorting and grouping helpers (unit tested)
examples/            a deliberately vulnerable file to try it on
```
