"""Put several evaluation runs side by side: one table per model (B, C, C no-gate).

    python scripts/compare_runs.py                       # every eval/results_*.json
    python scripts/compare_runs.py eval/results_smollm2_zeroshot.json eval/results_smollm2_retrieved_k4.json

Prints the comparison and writes it to eval/comparison.md (--out to change).
Works for any results file written by run_evaluation.py, so the other team
members' files can be dropped into eval/ and compared in the same table.
Runs on different test sets are flagged, because their numbers are not comparable.
"""
import argparse, glob, json, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODES = [("llm", "Model B (signs only, no confidence)"),
         ("ours", "Model C (confidence in the prompt + code policy)"),
         ("ours_nogate", "Model C without the code policy (the LLM decides alone)")]
METRICS = [("task_success", "task success"), ("interp_accuracy", "interp. accuracy"),
           ("clarify_recall", "clarify recall"), ("wrong_answer_rate", "wrong answers"),
           ("over_asking_rate", "over-asking")]


def pct(v):
    return "-" if v is None else f"{100 * v:.1f}%"


def label(res, path):
    name = res.get("tag") or os.path.basename(path)[len("results_"):-len(".json")]
    fs = res.get("fewshot") or {}
    how = "zero-shot" if fs.get("method", "none") == "none" else f"{fs['method']} examples, k={fs['k']}"
    return f"{name} ({res['backend']}; {how})" + ("" if res.get("backend_is_llm") else " [not an LLM]")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="*", help="results_*.json files (default: all in eval/, except smoke tests)")
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "comparison.md"))
    args = ap.parse_args()
    files = args.files or sorted(f for f in glob.glob(os.path.join(ROOT, "eval", "results_*.json"))
                                 if "smoke" not in os.path.basename(f))
    runs = [(f, json.load(open(f))) for f in files]
    if not runs:
        raise SystemExit("no results files found; run scripts/run_evaluation.py first")

    parts = ["# Comparison of evaluation runs", ""]
    hashes = {r.get("testset_sha256", "unknown") for _, r in runs}
    sizes = {r["n_cases"] for _, r in runs}
    parts.append(f"Runs: {len(runs)}. Cases per run: {', '.join(str(s) for s in sorted(sizes))}. "
                 f"Test set: {', '.join(sorted(hashes))}.")
    if len(hashes - {'unknown'}) > 1 or len(sizes) > 1:
        parts.append("\n**Warning: these runs did not use the same test cases, so their numbers are not comparable.**")
    parts.append("\nAll rates exclude the 10 `confident_wrong` cases, as in run_evaluation.py. "
                 "\"in pool\" / \"not in pool\" is task success on the cases whose question/place combination "
                 "does or does not occur in the few-shot example pool. Runs marked [not an LLM] are reference points.")

    for mode, title in MODES:
        rows = []
        for f, r in runs:
            m = r["overall"].get(mode)
            if not m:
                continue
            cov = r.get("by_pool_coverage") or {}
            inp = (cov.get("combination_in_pool") or {}).get(mode) or {}
            out = (cov.get("combination_not_in_pool") or {}).get(mode) or {}
            lat = m.get("mean_latency_s")
            rows.append([label(r, f)] + [pct(m.get(k)) for k, _ in METRICS] +
                        [str(m.get("llm_errors", "-")), pct(inp.get("task_success")), pct(out.get("task_success")),
                         "-" if lat is None else f"{lat:.2f}s"])
        if rows:
            parts += ["", f"## {title}", "",
                      table(["run"] + [n for _, n in METRICS] + ["invalid output", "in pool", "not in pool", "time/turn"], rows)]

    cats = sorted({c for _, r in runs for c in r.get("by_category", {})})
    for mode, title in MODES[1:]:
        rows = [[label(r, f)] + [pct(r["by_category"].get(c, {}).get(mode)) for c in cats]
                for f, r in runs if mode in r["overall"]]
        if rows:
            parts += ["", f"## Task success by category: {title}", "", table(["run"] + cats, rows)]

    text = "\n".join(parts) + "\n"
    print(text)
    with open(args.out, "w") as f:
        f.write(text)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
