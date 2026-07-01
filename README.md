# SHL Assessment Recommender

A conversational agent that takes a hiring manager from a vague ask
("I'm hiring a Java developer") to a grounded shortlist of SHL **Individual
Test Solutions**, via dialogue. Built for the SHL Labs AI Intern take-home.

```
shl-recommender/
├── app/
│   ├── main.py          FastAPI app: GET /health, POST /chat
│   ├── agent.py         conversation policy (clarify/recommend/refine/compare/refuse)
│   ├── catalog.py        catalog loading + TF-IDF retrieval
│   ├── scope_guard.py     regex guardrails (off-topic / prompt injection)
│   ├── llm.py             provider-agnostic LLM wrapper (Anthropic/Groq/OpenAI)
│   └── schemas.py         pydantic request/response models (exact API spec)
├── scraper/
│   ├── scrape_catalog.py  scrapes shl.com -> data/catalog.json
│   └── eval_harness.py    replays conversation traces, computes Recall@10
├── data/
│   ├── catalog.json       ⚠️ SEED data (24 real items) - see "Catalog" below
│   └── traces/            drop the assignment's trace JSON files here
├── tests/test_api.py      pytest suite (schema compliance + 4 behaviors)
├── Dockerfile / render.yaml
└── APPROACH.md            2-page design write-up
```

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional: add an LLM key, see below
```

## 2. Build the full catalog (important - do this before submitting)

`data/catalog.json` in this repo ships with **24 real, hand-verified sample
items** so the service runs immediately, but the assignment requires the
**entire** SHL Individual Test Solutions catalog (~377 items across 32
listing pages). Run the scraper from a machine with normal internet access:

```bash
python scraper/scrape_catalog.py --out data/catalog.json
```

This is resumable (checkpoints every 20 detail pages) and takes ~10-15
minutes at the default politeness delay. If SHL's markup has shifted since
this was written, the script dumps unmatched pages to `scraper/debug/` so
you can patch the CSS selectors quickly - it's built defensively (multiple
fallback selectors) but table-scraping is inherently coupled to markup.

Two of the seed items (`OPQ32r`, `Verify General Ability`) and a few
Java-adjacent items were added by hand to have something to demo `compare`
and `recommend` against before the scraper is run - **re-verify their exact
URLs/slugs against the live catalog** once you've scraped for real; treat
them as placeholders, not verified data.

## 3. Configure an LLM (optional but recommended)

The agent works with **zero LLM key** (deterministic regex extraction +
templated replies - see `app/agent.py` / `app/llm.py`), which is what the
test suite exercises by default so grading never fully depends on an
external API being up. For more natural phrasing and better slot
extraction on messy input, set one of:

```
ANTHROPIC_API_KEY=...   # preferred
GROQ_API_KEY=...        # free tier, fast, good default
OPENAI_API_KEY=...
```

## 4. Run locally

```bash
uvicorn app.main:app --reload --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hiring a Java developer who works with stakeholders"}]}'
```

## 5. Test

```bash
pytest tests/ -v
```

10 tests covering: schema compliance, "no recommend on vague turn 1",
grounded-URL invariant, off-topic refusal, injection refusal, refine
behavior, and the turn-cap fallback.

## 6. Evaluate against conversation traces

```bash
# unzip the assignment's trace bundle into data/traces/ first
uvicorn app.main:app --port 8000 &
python scraper/eval_harness.py --base-url http://localhost:8000 --traces data/traces
```

Prints Recall@10 per trace and the mean across all traces, mirroring the
grading harness described in the assignment.

## 7. Deploy

**Docker (any host):**
```bash
docker build -t shl-recommender .
docker run -p 8000:8000 --env-file .env shl-recommender
```

**Render:** push this repo, connect it, and Render will pick up
`render.yaml` automatically (Docker env, `/health` health check, free
plan). Set your LLM key as a Render environment variable (not committed).

## API

```
GET  /health           -> {"status": "ok"}
POST /chat
  body:  {"messages": [{"role": "user"|"assistant", "content": "..."}]}
  reply: {"reply": str, "recommendations": [{"name","url","test_type"}] (0-10), "end_of_conversation": bool}
```

Stateless: every call includes the full history, the service holds no
per-conversation state (see `app/agent.py` docstring for how "refine" is
achieved without server-side state).

See `APPROACH.md` for the design write-up (retrieval, prompt design,
guardrails, evaluation, what didn't work).
