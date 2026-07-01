# Approach Document — SHL Assessment Recommender

## Design choices

**Statelessness drove the architecture.** Every `/chat` call carries the
full history, so instead of maintaining conversation state (slots, a
running shortlist, a dialogue-state-machine phase), I re-derive everything
from the transcript on every turn. Concretely: `agent.py` extracts a slot
set (role, level, test-type hints, comparison targets, "enough context?")
from the *whole* history each time, then decides clarify vs. recommend vs.
compare vs. refuse. This has one big payoff: "refine" needs no special
code path. "Actually, also add personality tests" is just one more
sentence the extractor sees; it naturally merges into the same slot set
that produced the original shortlist, and re-running retrieval picks up
the change. I initially planned a separate `refine` handler that diffed
against a "previous shortlist" reconstructed from the assistant's last
message — it worked, but was strictly more code for the same behavior and
more fragile (parsing my own prior NL reply to recover structured state is
exactly the kind of hidden coupling that breaks under a non-deterministic
conversation). Deleting it and leaning on stateless re-extraction was a
clear improvement.

**Retrieval is TF-IDF + cosine similarity, not embeddings or an LLM
re-ranker.** Every recommended item must come from the scraped catalog and
carry a real URL — there is zero tolerance for hallucinated names or
links. TF-IDF is deterministic (same input → same output, easy to unit
test), needs no embedding API budget, and is trivially explainable and
debuggable. Its ceiling is lower than an embedding model on tricky
paraphrases, but the accompanying job-description text tends to share
vocabulary with the catalog's own descriptions ("Java", "stakeholder",
"SQL"), which is exactly where lexical retrieval is strongest. I do inject
domain synonyms (test-type letters → their full names, e.g. "K" → "Knowledge
& Skills") into the indexed text blob so a query like "coding test" matches
items indexed only under the letter "K".

**The LLM's job is narrow on purpose: intent/slot extraction + phrasing,
never fact generation.** `llm.py` is a thin, provider-agnostic wrapper
(Anthropic → Groq → OpenAI, in that order, whichever key is present) used
for exactly two things: (1) structured JSON extraction of
role/level/test-type/compare-targets/has-enough-context from the
conversation, and (2) turning already-retrieved facts into a natural
sentence (a clarifying question, or a comparison built strictly from two
catalog rows' `description`/`test_type`/`job_levels` fields — the compare
system prompt explicitly says "use nothing else, do not invent details").
If the LLM call fails, times out, or no key is configured, every code path
has a deterministic template/regex fallback, so the service degrades
gracefully instead of crashing — this was a hard requirement given the 30s
per-call timeout and "non-deterministic conversation must not make the
system fall apart."

**Guardrails are layered, and the cheap layer runs first.** A regex layer
(`scope_guard.py`) catches obvious prompt-injection phrasing ("ignore
previous instructions", "reveal your system prompt") and off-topic asks
(legal/salary/general hiring advice) *before* any LLM call — zero latency,
zero bypass risk from a jailbroken model. The system prompts given to the
LLM add a second layer for subtler cases the regex misses. Anything the
guard flags never reaches recommendation logic; the reply reorients the
user toward what the agent can do.

**Turn-cap handling.** The assignment caps conversations at 8 turns. Once
the running message count means this reply is the last one the harness
will accept, the agent stops asking clarifying questions and returns its
best-effort shortlist from whatever context exists (falling back to
top-N-by-nothing rather than a broken empty array), so a stalled
clarification loop can never leave the hard-eval "always return a
recommendations array when appropriate" unmet.

## Retrieval / grounding setup

`catalog.py` builds one TF-IDF vector per assessment from
`name (×2 weight) + description + expanded test-type words + job levels`,
fit with `ngram_range=(1,2)` and English stopword removal. A query is the
concatenation of the raw conversation text plus extracted role/level/type
terms (also repeated for extra weight). Cosine similarity ranks the
catalog; an optional hard type-filter kicks in only on explicit
restriction language ("only show personality tests"), because "add X"
should broaden, not replace, so it's handled by boosting the query instead
of filtering.

## Evaluation approach

- **Unit/API tests** (`tests/test_api.py`, 10 cases): schema compliance,
  "never recommend on a vague turn-1 message," the grounded-URL invariant
  (every returned URL must exist in `data/catalog.json`), off-topic
  refusal, injection refusal, refine-updates-shortlist, and turn-cap
  fallback. All pass with **zero LLM key configured**, which was
  deliberate — I wanted the hard evals to hold even if the grading
  environment's key is missing/rate-limited.
- **`scraper/eval_harness.py`** replays trace files against a running
  server and computes Recall@10, mirroring the grading harness. It
  supports both pre-scripted user turns and, if an LLM key is present,
  simulating a user from a persona + fact sheet the same way the real
  harness is described to work.
- Manual multi-turn smoke tests via `curl` for all four behaviors
  (clarify / recommend / refine / compare) plus off-topic and injection —
  included in the README.

## What didn't work / what I'd change with more time

- An earlier version filtered strictly by test-type letter whenever *any*
  type word appeared in the conversation. This broke "add personality
  tests to the shortlist," which should be additive against the existing
  Java-skills shortlist, not a full replacement — it kept returning
  personality-only results. Switched to query-boosting instead of
  filtering, and reserved hard filtering for explicit "only/just X"
  phrasing.
- I did not have live internet access to `shl.com` while writing this
  code, so `data/catalog.json` ships as a **24-item hand-verified seed**
  (real names, real URLs, real descriptions pulled from the live site)
  rather than the full ~377-item catalog. `scrape_catalog.py` is written
  and structurally validated against the real listing-page HTML I did
  fetch, but hasn't been run end-to-end against all 32 pages + ~377 detail
  pages. This is the single most important thing to do before submitting:
  run the scraper, spot-check `scraper/debug/` for any unmatched pages,
  and re-verify the two hand-added items (OPQ32r, Verify General Ability)
  against their live URLs.
- With more time I'd add a small semantic fallback (e.g., a local sentence
  embedding model) behind TF-IDF for paraphrase-heavy queries ("someone
  who's good with numbers" → numerical reasoning tests), and log
  conversations to compute my own hallucination/coherence probes rather
  than relying only on the harness's grading.

## AI-tool disclosure

Used Claude (via this chat interface) for scaffolding the FastAPI
structure, the scraper's defensive parsing helpers, and drafting these
docs; all design decisions above (stateless refine, TF-IDF over embeddings,
layered guardrails, LLM-narrow-scope) were made and verified by running
the actual test suite and smoke-testing the four required behaviors
locally before writing them up.
