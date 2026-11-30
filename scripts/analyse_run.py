"""Look inside one evaluation run: which kinds of mistakes were made, and are the reply texts right?

    python scripts/analyse_run.py smollm2_retrieved_k4                 # Model C without the code policy
    python scripts/analyse_run.py smollm2_zeroshot --mode ours --examples 5

run_evaluation.py scores two things: did the system ask or answer, and is the intent label right.
It does not look at the sentence the student actually reads. This script reads eval/cases_<tag>.csv
and adds two checks on that text:

  fact in answer    of the answers about a place that have the right intent, how many contain the
                    knowledge-base fact that was asked for (location, hours or who). The reference
                    text must appear literally (upper/lower case ignored), so a correct paraphrase
                    is counted as a miss: read the figure as a lower bound and look at the misses.
  options named     of the clarification questions, how many name the two signs that were really in
                    doubt: the least certain sign and its runner-up. Both the gloss ("food") and the
                    knowledge-base name ("cafeteria") are accepted.

It also sorts the failed cases by kind of mistake. Cases of the category confident_wrong are left
out, as in run_evaluation.py.
"""
import argparse, csv, json, os, re, sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
import llm  # noqa: E402

FACT_FIELD = {"ask_time": "hours", "ask_who": "who", "ask_info": "who"}     # everything else: location


def names(gloss):
    """Ways a sign can be referred to in a question: its gloss and its knowledge-base name."""
    out = {gloss.lower(), gloss.lower().replace("-", " "), llm.WORD.get(gloss, gloss.lower())}
    out |= {n.split()[-1] for n in out}                                   # "campus doctor" -> "doctor"
    return out | {n[:-1] for n in out if n.endswith("s")} | {n + "s" for n in out}


def mentions(text, gloss):
    """Is the sign named among the options of a question like: ... whether you signed "X" or "Y"?"""
    scope = text.lower().rsplit("signed", 1)[-1]      # the options follow "signed"; otherwise the whole text
    return any(re.search(rf"\b{re.escape(n)}\b", scope) for n in names(gloss))


def kind_of_mistake(row):
    gold_act, gold_topic = row["gold"].split("/")
    act, topic = row["intent"].split("/")
    if row["response"].startswith("(LLM error"):
        return "unreadable answer"
    if row["outcome"] == "clarify":
        return "asked although it should have answered"
    if "respond" not in row["acceptable"]:
        return "answered although it should have asked"
    if act != gold_act and topic != gold_topic:
        return "wrong kind of request and wrong place"
    return "wrong kind of request" if act != gold_act else "wrong place"


def load(tag, mode, testset=os.path.join(ROOT, "eval", "testset.jsonl")):
    """Scored rows of one run and mode, plus the test cases by id."""
    test = {c["id"]: c for c in map(json.loads, open(testset))}
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "eval", f"cases_{tag}.csv")))
            if r["mode"] == mode and r["category"] != "confident_wrong"]
    return rows, test


def fact_check(rows, test):
    """(correctly labelled answers about a place, those among them without the reference fact)."""
    answers = [r for r in rows if r["outcome"] == "respond" and r["ok"] == "True"
               and test[r["id"]]["gold_intent"]["topic"] in llm.KB]
    misses = []
    for r in answers:
        gold = test[r["id"]]["gold_intent"]
        fact = llm.KB[gold["topic"]][FACT_FIELD.get(gold["act"], "location")]
        if fact.lower() not in r["response"].lower():
            misses.append((r, fact))
    return answers, misses


def options_check(rows, test):
    """(clarification questions, those among them that do not name both signs in doubt)."""
    asked = [r for r in rows if r["outcome"] == "clarify"]
    wrong = []
    for r in asked:
        segs = test[r["id"]]["segments"]
        weak = segs[llm.assess(segs)["weakest"]]
        pair = [weak["gloss"]] + [a[0] for a in weak["alts"][:1]]
        if not all(mentions(r["response"], g) for g in pair):
            wrong.append((r, pair))
    return asked, wrong


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tag", help="name of the run, as in eval/cases_<tag>.csv")
    ap.add_argument("--mode", default="ours_nogate", choices=["llm", "ours", "ours_nogate"])
    ap.add_argument("--examples", type=int, default=3, help="how many examples to print per finding")
    ap.add_argument("--testset", default=os.path.join(ROOT, "eval", "testset.jsonl"))
    args = ap.parse_args()

    rows, test = load(args.tag, args.mode, args.testset)
    right = sum(r["ok"] == "True" for r in rows)
    print(f"{args.tag}, mode {args.mode}: {right} of {len(rows)} cases acceptable\n")

    failed = [r for r in rows if r["ok"] != "True"]
    print(f"Kinds of mistake ({len(failed)} failed cases)")
    kinds = Counter(kind_of_mistake(r) for r in failed)
    for kind, n in kinds.most_common():
        print(f"  {n:3d}  {kind}")
        for r in [r for r in failed if kind_of_mistake(r) == kind][:args.examples]:
            print(f"         {r['recognized']:34s} wanted {r['gold']:24s} got {r['intent']:24s} | {r['response'][:70]}")

    # ---- reply text of the correctly labelled answers about a place
    answers, misses = fact_check(rows, test)
    print(f"\nFact in answer: {len(answers) - len(misses)} of {len(answers)} correctly labelled answers about a "
          f"place contain the reference fact")
    for r, fact in misses[:max(args.examples, 0) or None]:
        print(f"     {r['gold']:22s} reply:    {r['response'][:110]}\n{'':28s}expected: {fact[:110]}")

    # ---- wording of the clarification questions
    asked, wrong = options_check(rows, test)
    by_code = sum(r["decision"] == "clarify" for r in asked) if args.mode == "ours" else 0
    print(f"\nOptions named: {len(asked) - len(wrong)} of {len(asked)} clarification questions name the two signs "
          f"in doubt" + (f" ({by_code} of the questions were written by the code policy)" if by_code else ""))
    for r, pair in wrong[:max(args.examples, 0) or None]:
        print(f"     in doubt: {' / '.join(pair):24s} question: {r['response'][:100]}")


if __name__ == "__main__":
    main()
