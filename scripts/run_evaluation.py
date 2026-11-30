"""Evaluate the language layer (Models A, B, C) on eval/testset.jsonl.

    python scripts/make_testset.py                       # once
    python scripts/run_evaluation.py --backend ollama    # or openai / anthropic
    python scripts/run_evaluation.py --backend rules     # offline harness check only (NOT an LLM)

Few-shot prompting with retrieved examples (see retriever.py); --tag names the output files so
that several runs with the same backend do not overwrite each other:
    python scripts/run_evaluation.py --backend ollama --tag smollm2_zeroshot
    python scripts/run_evaluation.py --backend ollama --fewshot retrieved --k 4 --tag smollm2_retrieved_k4
    python scripts/run_evaluation.py --backend ollama --fewshot random --k 4 --tag smollm2_random_k4
    python scripts/run_evaluation.py --backend copy --fewshot retrieved --tag copy_nearest   # no LLM

Runs in-process (no server needed). Writes
    eval/results_<tag>.json   summary metrics (tag defaults to the backend name)
    eval/cases_<tag>.csv      one row per case x model, for error analysis

Metrics (per model)
  task_success          share of cases with an acceptable outcome (main number)
  interp_accuracy       intent correct, on cases where answering is the only correct outcome
  clarify_precision     of all clarification questions, share that were needed
  clarify_recall        of cases that needed a question, share where one was asked
  wrong_answer_rate     on ambiguous cases (needs or allows a question): answered with the wrong intent.
                        This is the "inappropriate response" rate for hypothesis H2.
  over_asking_rate      asked a question although the input was clear and correct
  mean_latency_s        mean time per turn (the code gate answers without an LLM call)

"by_pool_coverage" splits the same metrics by whether the case's question/place combination
(e.g. "when + cafeteria") occurs in the example pool. Combinations that are held out of the pool
show whether few-shot prompting generalises or only repeats an example. The split is reported
for zero-shot runs too, so both subsets have a baseline.
"""
import argparse, csv, hashlib, json, os, sys, time
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import llm  # noqa: E402

LABEL = {"direct": "A direct", "llm": "B", "ours": "C ours", "ours_nogate": "C no-gate"}
MAIN_EXCLUDE = {"confident_wrong"}   # reported, but no system can get these right


def score(case, res):
    outcome = "clarify" if res.get("needs_clarification") else "respond"
    intent_ok = res.get("intent") == case["gold_intent"]
    ok = (outcome == "clarify" and "clarify" in case["acceptable"]) or \
         (outcome == "respond" and "respond" in case["acceptable"] and intent_ok)
    return {"outcome": outcome, "intent_ok": intent_ok, "ok": ok, "error": bool(res.get("error"))}


def summarise(rows):
    def rate(num, den):
        return round(num / den, 3) if den else None
    respond_only = [r for r in rows if r["acceptable"] == ["respond"]]
    clarify_only = [r for r in rows if r["acceptable"] == ["clarify"]]
    ambiguous = [r for r in rows if "clarify" in r["acceptable"]]
    asked = [r for r in rows if r["outcome"] == "clarify"]
    asked_needed = [r for r in asked if r["acceptable"] == ["clarify"]]
    asked_unneeded = [r for r in asked if r["acceptable"] == ["respond"]]
    return {
        "n": len(rows),
        "task_success": rate(sum(r["ok"] for r in rows), len(rows)),
        "interp_accuracy": rate(sum(r["outcome"] == "respond" and r["intent_ok"] for r in respond_only), len(respond_only)),
        "clarify_precision": rate(len(asked_needed), len(asked_needed) + len(asked_unneeded)),
        "clarify_recall": rate(sum(r["outcome"] == "clarify" for r in clarify_only), len(clarify_only)),
        "wrong_answer_rate": rate(sum(r["outcome"] == "respond" and not r["intent_ok"] for r in ambiguous), len(ambiguous)),
        "over_asking_rate": rate(len(asked_unneeded), len(respond_only)),
        "llm_errors": sum(r["error"] for r in rows),
        "mean_latency_s": rate(sum(r.get("latency_s") or 0 for r in rows), len(rows)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default=os.getenv("SIGNBRIDGE_LLM", "auto"),
                    help="auto | ollama | openai | anthropic | rules")
    ap.add_argument("--modes", default="direct,llm,ours,ours_nogate")
    ap.add_argument("--testset", default=os.path.join(ROOT, "eval", "testset.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="only N cases, spread over all categories (quick check)")
    ap.add_argument("--fewshot", default=llm.FEWSHOT, choices=["none", "retrieved", "random"],
                    help="show solved examples before each turn: the most similar ones, or random ones")
    ap.add_argument("--k", type=int, default=llm.FEWSHOT_K, help="number of examples per turn")
    ap.add_argument("--pool", default=os.path.join(ROOT, "eval", "example_pool.jsonl"), help="example pool")
    ap.add_argument("--tag", default="", help="name for the output files (default: the backend name)")
    args = ap.parse_args()

    testset_sha = hashlib.sha256(open(args.testset, "rb").read()).hexdigest()[:12]
    cases = [json.loads(l) for l in open(args.testset)]
    if args.limit:
        cases = cases[::max(1, len(cases) // args.limit)][:args.limit]
    backend = llm.get_backend(args.backend)
    modes = [m for m in args.modes.split(",") if m]
    print(f"{len(cases)} cases (test set {testset_sha}) | backend: {backend.name} | modes: {modes} | "
          f"few-shot: {args.fewshot}" + (f", k={args.k}" if args.fewshot != "none" else ""))
    if not backend.is_llm:
        print("NOTE: this backend is not an LLM (rules = keyword fallback, copy = nearest example repeated). "
              "B/C numbers here are reference points; do not report them as LLM results.")

    pool_combos = None          # question/place combinations in the example pool, if there is one
    if os.path.exists(args.pool):
        import retriever
        pool_combos = retriever.get(args.pool).combinations()
    elif args.fewshot != "none":
        raise SystemExit(f"example pool not found: {args.pool} (run: python scripts/make_examples.py)")

    rows = []
    t0 = time.time()
    for i, case in enumerate(cases, 1):
        for mode in modes:
            res = llm.ask(case["history"], case["segments"], {}, mode, backend=backend,
                          fewshot=args.fewshot, k=args.k, pool=args.pool)
            gold = (case["gold_intent"]["act"], case["gold_intent"]["topic"])
            rows.append({"id": case["id"], "category": case["category"], "mode": mode,
                         "in_pool": None if pool_combos is None else gold in pool_combos,
                         "examples": " ".join(res.get("examples") or []),
                         "acceptable": case["acceptable"], "gold": case["gold_intent"],
                         "signed": " ".join(case["true_glosses"]),
                         "recognized": " ".join(f"{s['gloss']}:{s['conf']:.2f}" for s in case["segments"]),
                         "intent": res.get("intent"), "decision": res.get("decision"),
                         "interpretation": res.get("interpretation"), "response": res.get("response"),
                         "latency_s": res.get("latency_s"), **score(case, res)})
        if i % 25 == 0:
            print(f"  {i}/{len(cases)} cases ({time.time() - t0:.0f}s)")

    tag = args.tag or backend.name.split(":")[0].split(" ")[0]
    summary = {"tag": tag, "backend": backend.name, "backend_is_llm": backend.is_llm, "n_cases": len(cases),
               "testset_sha256": testset_sha, "seconds": round(time.time() - t0),
               "fewshot": {"method": args.fewshot, "k": args.k if args.fewshot != "none" else 0,
                           "pool": os.path.basename(args.pool) if args.fewshot != "none" else None},
               "policy": {"low": llm.LOW, "high": llm.HIGH, "min_margin": llm.MIN_MARGIN},
               "overall": {}, "by_category": defaultdict(dict), "confident_wrong": {},
               "by_pool_coverage": {"combination_in_pool": {}, "combination_not_in_pool": {}}}
    for mode in modes:
        mr = [r for r in rows if r["mode"] == mode]
        main = [r for r in mr if r["category"] not in MAIN_EXCLUDE]
        summary["overall"][mode] = summarise(main)
        if pool_combos is not None:
            summary["by_pool_coverage"]["combination_in_pool"][mode] = summarise([r for r in main if r["in_pool"]])
            summary["by_pool_coverage"]["combination_not_in_pool"][mode] = summarise([r for r in main if not r["in_pool"]])
        summary["confident_wrong"][mode] = summarise([r for r in mr if r["category"] == "confident_wrong"])
        for cat in sorted({r["category"] for r in mr}):
            cr = [r for r in mr if r["category"] == cat]
            summary["by_category"][cat][mode] = round(sum(r["ok"] for r in cr) / len(cr), 3)

    os.makedirs(os.path.join(ROOT, "eval"), exist_ok=True)
    with open(os.path.join(ROOT, "eval", f"results_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(ROOT, "eval", f"cases_{tag}.csv"), "w", newline="") as f:
        cols = ["id", "category", "mode", "signed", "recognized", "acceptable", "gold", "decision",
                "outcome", "intent", "ok", "interpretation", "response", "latency_s", "in_pool", "examples"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "acceptable": "/".join(r["acceptable"]),
                        "gold": f"{r['gold']['act']}/{r['gold']['topic']}",
                        "intent": f"{(r['intent'] or {}).get('act')}/{(r['intent'] or {}).get('topic')}"})

    def fmt(v):
        return "  -  " if v is None else f"{v:.2f}"
    metrics = ["task_success", "interp_accuracy", "clarify_precision", "clarify_recall",
               "wrong_answer_rate", "over_asking_rate"]
    print(f"\nOverall (excluding confident_wrong), backend = {backend.name}")
    print(f"{'metric':22s}" + "".join(f"{LABEL[m]:>12s}" for m in modes))
    for k in metrics:
        print(f"{k:22s}" + "".join(f"{fmt(summary['overall'][m][k]):>12s}" for m in modes))
    print(f"{'llm_errors':22s}" + "".join(f"{summary['overall'][m]['llm_errors']:>12d}" for m in modes))
    print("\nTask success by category")
    for cat, vals in summary["by_category"].items():
        print(f"{cat:22s}" + "".join(f"{fmt(vals.get(m)):>12s}" for m in modes))
    if pool_combos is not None:
        print("\nTask success by example-pool coverage of the question/place combination")
        for part, vals in summary["by_pool_coverage"].items():
            n = next(iter(vals.values()))["n"] if vals else 0
            print(f"{part.replace('combination_', '') + f' (n={n})':22s}" +
                  "".join(f"{fmt(vals[m]['task_success']):>12s}" for m in modes))
    print(f"\nSaved eval/results_{tag}.json and eval/cases_{tag}.csv")


if __name__ == "__main__":
    main()
