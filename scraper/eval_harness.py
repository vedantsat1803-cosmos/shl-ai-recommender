"""
eval_harness.py
----------------
Local stand-in for SHL's automated replay harness, so you can iterate before
submitting. Put the downloaded trace files (from the assignment's "10 public
conversation traces" zip) into data/traces/*.json - if a trace has
pre-scripted user turns, we just replay them; if a trace only has a
persona + fact sheet (no scripted turns), we simulate the user with an LLM
that answers truthfully from the fact sheet, exactly like the real harness
described in the assignment.

Expected trace schema (adjust the loader below if the real files differ -
these were not downloadable from inside the sandbox that wrote this code,
since the zip link needs a live browser session):

{
  "persona": "Hiring manager for a mid-level backend role",
  "facts": {"role": "Java developer", "level": "mid", "years_experience": 4, ...},
  "scripted_user_turns": ["Hiring a Java developer...", "Mid-level, ~4 years"],
  "expected_shortlist": ["Java 8 (New)", "OPQ32r"]
}

Usage:
    python scraper/eval_harness.py --base-url http://localhost:8000 --traces data/traces
"""
import argparse
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.llm import call_llm_text, llm_available  # noqa: E402

SIM_USER_SYSTEM = """You are role-playing a hiring manager in a conversation with an
assessment-recommendation chatbot. Your persona and known facts are given below.
Answer the assistant's latest question truthfully using ONLY these facts. If asked
about something not in your facts, say you have no preference. Keep replies short
(1-2 sentences), like a real user typing in a chat box. If the assistant has just
given you a shortlist of assessments, reply with something like "That looks good,
thanks!" and nothing else."""


def recall_at_k(expected: list[str], got: list[str], k: int = 10) -> float:
    if not expected:
        return 1.0
    expected_l = {e.lower() for e in expected}
    got_l = {g.lower() for g in got[:k]}
    hit = len(expected_l & got_l)
    return hit / len(expected_l)


def simulate_user_turn(persona: str, facts: dict, history: list[dict]) -> str:
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history)
    prompt = f"Persona: {persona}\nFacts: {json.dumps(facts)}\n\nConversation so far:\n{convo}\n\nYour next reply:"
    text = call_llm_text(SIM_USER_SYSTEM, prompt)
    return (text or "That works, thanks.").strip()


def run_trace(base_url: str, trace: dict, max_turns: int = 8) -> dict:
    history: list[dict] = []
    scripted = trace.get("scripted_user_turns")
    final_recs: list[str] = []
    end = False

    for turn in range(max_turns):
        if scripted and turn < len(scripted):
            user_text = scripted[turn]
        elif not scripted and llm_available():
            user_text = simulate_user_turn(trace.get("persona", ""), trace.get("facts", {}), history)
        else:
            break
        history.append({"role": "user", "content": user_text})

        resp = httpx.post(f"{base_url}/chat", json={"messages": history}, timeout=30)
        resp.raise_for_status()
        body = resp.json()
        history.append({"role": "assistant", "content": body["reply"]})
        if body["recommendations"]:
            final_recs = [r["name"] for r in body["recommendations"]]
        if body["end_of_conversation"]:
            end = True
            break

    expected = trace.get("expected_shortlist", [])
    return {
        "recall_at_10": recall_at_k(expected, final_recs, 10),
        "final_recs": final_recs,
        "expected": expected,
        "turns": len(history),
        "ended": end,
        "transcript": history,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--traces", default="data/traces")
    args = ap.parse_args()

    trace_dir = Path(args.traces)
    trace_files = sorted(trace_dir.glob("*.json"))
    if not trace_files:
        print(f"No trace files found in {trace_dir}. Download the assignment's trace zip "
              f"and unzip it there first.")
        return

    total_recall = 0.0
    for tf in trace_files:
        trace = json.loads(tf.read_text(encoding="utf-8"))
        result = run_trace(args.base_url, trace)
        total_recall += result["recall_at_10"]
        print(f"{tf.name}: recall@10={result['recall_at_10']:.2f} "
              f"turns={result['turns']} ended={result['ended']} "
              f"got={result['final_recs']}")

    print(f"\nMean Recall@10 across {len(trace_files)} traces: {total_recall / len(trace_files):.3f}")


if __name__ == "__main__":
    main()
