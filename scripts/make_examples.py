"""Build the example pool for retrieved few-shot prompting: eval/example_pool.jsonl

    python scripts/make_examples.py           # deterministic (seed 2026)

A pool example is a solved turn: the fields of a test case (see make_testset.py)
plus the answer the assistant should give. retriever.py picks the most similar
examples for each new turn and llm.py shows them to the LLM before the real turn.

The pool comes from the same generator as the test set, with a different seed.
That is the usual set-up for in-context learning (examples from a training
split, evaluation on a test split), but the generator only knows a few dozen
situations, so many test cases have a near-identical example. Three measures
keep the evaluation honest:

  1. Any example whose input is identical to a test case is removed.
  2. HELD_OUT question/place combinations never appear in the pool, neither as
     the turn nor in its history. run_evaluation.py reports the test cases with
     those combinations separately ("combination not in pool").
  3. The "copy" backend (python scripts/run_evaluation.py --backend copy
     --fewshot retrieved) returns the nearest example's answer without any LLM,
     which shows how much of a score the retriever explains on its own.

Extra fields per example
  solution        answer for the confidence-aware prompt (Model C). Follows the
                  documented policy: ask whenever asking is an acceptable outcome.
  solution_blind  answer for Model B, which never sees confidence: a direct
                  answer if the top-1 signs are correct, otherwise null (the
                  example is then not shown to Model B).

confident_wrong cases are left out: a wrong sign at high confidence looks
exactly like a correct one, so "ask" would be a misleading example.
"""
import argparse, json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm  # noqa: E402
from make_testset import generate, write_jsonl, TEST_SEED  # noqa: E402

POOL_SEED = 2026
HELD_OUT = [("ask_location", "DOCTOR"), ("ask_time", "WATER"), ("ask_who", "FOOD"), ("ask_time", "CLASSROOM")]
UNCLEAR = {"act": "unknown", "topic": "NONE"}


def answer(intent, history):
    return {"intent": intent, "interpretation": llm.intent_to_text(intent),
            "needs_clarification": False, "response": llm.kb_answer(intent, history)}


def solve(case):
    """The answer the confidence policy prescribes for this case."""
    segs = case["segments"]
    if "clarify" in case["acceptable"]:
        return {"intent": UNCLEAR, "interpretation": "Unclear", "needs_clarification": True,
                "response": llm.clarification_question(segs, llm.assess(segs)["weakest"])}
    return answer(case["gold_intent"], case["history"])


def solve_blind(case):
    """The answer of a system that cannot see confidence, or None if its top-1 reading is wrong."""
    if [s["gloss"] for s in case["segments"]] != case["true_glosses"]:
        return None
    return answer(case["gold_intent"], case["history"])


def intents_in(case):
    """Question/place combinations a case mentions: its own, and those in its history."""
    its = [case["gold_intent"]] + [m["intent"] for m in case["history"] if m.get("intent")]
    return {(i["act"], i["topic"]) for i in its}


def model_input(case):
    return json.dumps([case["segments"], case["history"]], sort_keys=True)


def twin_key(case):
    """Same recognised signs and same earlier turns, ignoring the confidence numbers."""
    return (tuple(s["gloss"] for s in case["segments"]),
            tuple(tuple(m.get("glosses") or [m["content"]]) for m in case["history"]))


def build(seed=POOL_SEED, scale=1, testset=None):
    test_inputs = {model_input(c) for c in (testset or [])}
    held_out, seen, pool = set(HELD_OUT), set(), []
    for case in generate(seed, scale):
        key = model_input(case)
        if case["category"] == "confident_wrong" or intents_in(case) & held_out \
                or key in test_inputs or key in seen:
            continue
        seen.add(key)
        pool.append({**case, "id": f"pool-{case['id']}", "solution": solve(case),
                     "solution_blind": solve_blind(case)})
    return pool


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=POOL_SEED)
    ap.add_argument("--scale", type=int, default=1, help="pool size multiplier (1 = about 150 examples)")
    ap.add_argument("--testset", default=os.path.join(ROOT, "eval", "testset.jsonl"))
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "example_pool.jsonl"))
    args = ap.parse_args()
    if args.seed == TEST_SEED:
        raise SystemExit(f"seed {TEST_SEED} is the test set; choose another seed for the pool")

    test = [json.loads(l) for l in open(args.testset)]
    pool = build(args.seed, args.scale, test)
    write_jsonl(pool, args.out)

    counts = {}
    for c in pool:
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    print(f"wrote {len(pool)} examples to {args.out}")
    for k, v in counts.items():
        print(f"  {k:20s} {v:4d}")
    print(f"  usable for Model B (confidence-blind): {sum(c['solution_blind'] is not None for c in pool)}")

    twins = {twin_key(c) for c in pool}
    combos = {(c["gold_intent"]["act"], c["gold_intent"]["topic"]) for c in pool}
    n_twin = sum(twin_key(c) in twins for c in test)
    n_new = sum((c["gold_intent"]["act"], c["gold_intent"]["topic"]) not in combos for c in test)
    print(f"test cases with an example that has the same signs and history: {n_twin}/{len(test)}")
    print(f"test cases whose question/place combination is not in the pool:  {n_new}/{len(test)}")


if __name__ == "__main__":
    main()
