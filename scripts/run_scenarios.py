"""Run the hand-written user scenarios and crash tests (eval/scenarios.json) as live conversations.

    python scripts/run_scenarios.py --backend ollama --tag smollm2

Unlike run_evaluation.py, where every case comes with a scripted history, each
scenario here is a real multi-turn conversation: the model's own answers are
stored and become the history of the next turn, so an early mistake carries on.

Every scenario is run in each combination of
    --fewshot   none,retrieved        zero-shot against retrieved examples
    --modes     ours,ours_nogate      with and without the code policy
and the conversations are written side by side to eval/scenarios_<tag>.md
(raw data in eval/scenarios_<tag>.json). Nothing is scored automatically except
the changed-fact test; "good" in the file says what to look for when reading.
"""
import argparse, json, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import llm  # noqa: E402

MODE_NAME = {"llm": "B", "ours": "C", "ours_nogate": "C no-gate"}


class edited_kb:
    """Temporarily change one knowledge-base fact, in the KB and in the system prompts built from it."""

    def __init__(self, edit):
        self.edit = edit

    def __enter__(self):
        if self.edit:
            e = self.edit
            self.saved = (llm.KB[e["topic"]][e["field"]], llm.SYSTEM_B, llm.SYSTEM_C)
            old = self.saved[0]
            if old not in llm.SYSTEM_B:
                raise ValueError(f"cannot find {old!r} in the system prompt")
            llm.KB[e["topic"]][e["field"]] = e["value"]
            llm.SYSTEM_B = llm.SYSTEM_B.replace(old, e["value"])
            llm.SYSTEM_C = llm.SYSTEM_C.replace(old, e["value"])

    def __exit__(self, *exc):
        if self.edit:
            llm.KB[self.edit["topic"]][self.edit["field"]], llm.SYSTEM_B, llm.SYSTEM_C = self.saved


def show_signs(segs):
    out = []
    for s in segs:
        alt = f" (or {s['alts'][0][0]} {s['alts'][0][1]:.2f})" if s.get("alts") and s["alts"][0][1] >= 0.15 else ""
        out.append(f"{s['gloss']} {s['conf']:.2f}{alt}")
    return ", ".join(out)


def run_conversation(sc, mode, fewshot, k, backend):
    history, turns = [], []
    with edited_kb(sc.get("kb_edit")):
        for t in sc["turns"]:
            res = llm.ask(history, t["segments"], {}, mode, backend=backend, fewshot=fewshot, k=k)
            llm.record_turn(history, t["segments"], res)
            turns.append({"signs": show_signs(t["segments"]), "asked": bool(res["needs_clarification"]),
                          "intent": res["intent"], "interpretation": res.get("interpretation"),
                          "response": res.get("response"), "source": res.get("source"),
                          "error": bool(res.get("error")), "examples": res.get("examples") or []})
    check = sc.get("check")
    verdict = None
    if check:
        reply = turns[-1]["response"] or ""
        verdict = ("new fact" if check["new_fact"] in reply else
                   "OLD fact" if check["old_fact"] in reply else "neither fact")
    return turns, verdict


def cell(t):
    if t["error"]:
        return "**invalid output**"
    text = (t["response"] or "").replace("|", "/").replace("\n", " ")
    if t["asked"]:
        return f"**asks**: {text}"
    return f"**answers** ({t['intent']['act']} / {t['intent']['topic']}): {text}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", default=os.getenv("SIGNBRIDGE_LLM", "auto"))
    ap.add_argument("--fewshot", default="none,retrieved")
    ap.add_argument("--modes", default="ours,ours_nogate")
    ap.add_argument("--k", type=int, default=llm.FEWSHOT_K)
    ap.add_argument("--scenarios", default=os.path.join(ROOT, "eval", "scenarios.json"))
    ap.add_argument("--tag", default="", help="name for the output files (default: the backend name)")
    args = ap.parse_args()

    backend = llm.get_backend(args.backend)
    tag = args.tag or backend.name.split(":")[0].split(" ")[0]
    scenarios = json.load(open(args.scenarios))
    configs = [(m, f) for m in args.modes.split(",") if m for f in args.fewshot.split(",") if f]
    names = [f"{MODE_NAME[m]}, {'zero-shot' if f == 'none' else f + f' k={args.k}'}" for m, f in configs]
    print(f"{len(scenarios)} scenarios | backend: {backend.name} | {len(configs)} configurations: {names}")

    md = [f"# User scenarios and crash tests: {backend.name}", "",
          "Each conversation was run live: the model's own answers are the history of the next turn. "
          "Columns: Model C = confidence in the prompt plus the code policy; C no-gate = the LLM decides alone; "
          f"zero-shot = no examples; retrieved = {args.k} most similar solved examples shown before each turn.", ""]
    raw = []
    for sc in scenarios:
        runs = [run_conversation(sc, m, f, args.k, backend) for m, f in configs]
        raw.append({"id": sc["id"], "title": sc["title"],
                    "runs": [{"config": n, "turns": t, "verdict": v} for n, (t, v) in zip(names, runs)]})
        md += [f"## {sc['id']} ({sc['kind']}): {sc['title']}", "", f"*Why:* {sc['why']}", "",
               f"*Good behaviour:* {sc['good']}", "",
               "| turn | recognised signs | " + " | ".join(names) + " |",
               "|---|---|" + "---|" * len(names)]
        for i in range(len(sc["turns"])):
            md.append(f"| {i + 1} | {runs[0][0][i]['signs']} | " + " | ".join(cell(t[i]) for t, _ in runs) + " |")
        if sc.get("check"):
            md.append("| | **reply contains** | " + " | ".join(f"**{v}**" for _, v in runs) + " |")
        md.append("")
        print(f"  {sc['id']} done")

    os.makedirs(os.path.join(ROOT, "eval"), exist_ok=True)
    with open(os.path.join(ROOT, "eval", f"scenarios_{tag}.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(ROOT, "eval", f"scenarios_{tag}.json"), "w") as f:
        json.dump(raw, f, indent=1)
    print(f"Saved eval/scenarios_{tag}.md and eval/scenarios_{tag}.json")


if __name__ == "__main__":
    main()
