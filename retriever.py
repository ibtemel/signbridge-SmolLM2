"""Example retrieval for few-shot prompting (Member 4: "dynamic in-context example retriever").

For every new signed turn we look up the k most similar solved turns in the
example pool (eval/example_pool.jsonl, built by scripts/make_examples.py) and
show them to the LLM as earlier chat turns, each followed by the correct JSON
answer. The LLM then answers the real turn. Nothing is trained.

How similarity is computed
  Each turn is described by a short list of words, e.g.

      sign=WHERE sign=LIBRARY signs=2 history=topic earlier=LIBRARY
      confidence=medium runner-up=far weakest=LIBRARY alternative=OFFICE support=focus

  and two turns are compared by the cosine similarity of these lists, with
  rarer words counting more (IDF weights, as in TF-IDF / BM25 retrieval).

  Why not sentence embeddings? The input is a closed vocabulary of 23 glosses,
  so there are no paraphrases for an embedding model to bridge, and embeddings
  barely distinguish "confidence 0.45" from "confidence 0.90", which is exactly
  what decides whether the assistant should ask or answer. Writing the
  confidence as a word (high / medium / low) lets plain word overlap see it.

  Model B must not learn anything about confidence, so with blind=True the
  description contains only signs and history, and only examples that have a
  confidence-blind answer are used.

Controls (see README, "Few-shot prompting with retrieved examples")
  how="random"   k random examples: do examples help at all, or does picking matter?
  backend "copy" returns the nearest example's answer without an LLM.
"""
import json, math, os, random, zlib

import llm

POOL_PATH = os.getenv("SIGNBRIDGE_POOL",
                      os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval", "example_pool.jsonl"))
METHODS = ("none", "retrieved", "random")

# How much each kind of word counts, on top of its IDF weight. The situation (how sure is the
# recogniser, does the conversation back it up) counts more than which place was signed: the
# examples are there to show how to behave, the place facts are in the knowledge base.
# Chosen on a separate development set (make_testset.generate(seed=99)), not on the test set.
FIELD_WEIGHT = {"confidence": 2.0, "runner-up": 2.0, "support": 2.0, "history": 1.5,
                "sign": 1.0, "signs": 1.0, "earlier": 0.5, "weakest": 0.5, "alternative": 0.5}


def describe(segs, history, blind=False):
    """Describe a turn as a list of words. Similar situations share many words."""
    glosses = [s["gloss"].upper() for s in segs]
    words = [f"sign={g}" for g in glosses] + [f"signs={len(glosses)}"]
    earlier = llm.history_topic(history)
    if llm.pending_clarification(history):
        words.append("history=assistant-asked")
    else:
        words.append("history=topic" if earlier else "history=none")
    if earlier:
        words.append(f"earlier={earlier}")

    # the sign the turn hinges on: the uncertain one if there is one, otherwise the place
    focus = next((g for g in glosses if g in llm.KB), None)
    alternative = None
    if not blind and segs:
        gate = llm.assess(segs)
        words.append(f"confidence={gate['tier']}")
        words.append("runner-up=" + ("close" if gate["margin"] < llm.MIN_MARGIN else "far"))
        if gate["decision"] != "respond":
            weak = segs[gate["weakest"]]
            focus = weak["gloss"].upper()
            alternative = next((g for g, _ in llm._alts(weak)), None)
            words.append(f"weakest={focus}")
            if alternative:
                words.append(f"alternative={alternative}")

    # does the earlier conversation point to the same sign, to its runner-up, or elsewhere?
    if not earlier or not focus:
        words.append("support=none")
    elif earlier == focus:
        words.append("support=focus")
    elif earlier == alternative:
        words.append("support=alternative")
    else:
        words.append("support=other")
    return words


class Index:
    """IDF-weighted cosine similarity over word lists."""

    def __init__(self, docs):
        self.docs = [set(d) for d in docs]
        n, df = len(self.docs), {}
        for d in self.docs:
            for w in d:
                df[w] = df.get(w, 0) + 1
        self.default = math.log(n + 1) + 1                      # weight of a word no example has
        self.idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}
        self.norms = [self._norm(d) for d in self.docs]

    def _w(self, word):
        return self.idf.get(word, self.default) * FIELD_WEIGHT.get(word.split("=")[0], 1.0)

    def _norm(self, words):
        return math.sqrt(sum(self._w(w) ** 2 for w in words)) or 1.0

    def scores(self, query):
        q = set(query)
        qn = self._norm(q)
        return [sum(self._w(w) ** 2 for w in q & d) / (qn * dn) for d, dn in zip(self.docs, self.norms)]


class Retriever:
    def __init__(self, path=None):
        self.path = path or POOL_PATH
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"example pool not found: {self.path} (run: python scripts/make_examples.py)")
        self.pool = [json.loads(l) for l in open(self.path)]
        # two views of the pool: confidence-aware (Model C) and confidence-blind (Model B)
        self.views = {}
        for blind in (False, True):
            items = [e for e in self.pool if not blind or e.get("solution_blind")]
            self.views[blind] = (items, Index([describe(e["segments"], e["history"], blind) for e in items]))

    def combinations(self):
        """Question/place combinations that occur in the pool, as (act, topic)."""
        return {(e["gold_intent"]["act"], e["gold_intent"]["topic"]) for e in self.pool}

    def pick(self, segs, history, k=4, how="retrieved", blind=False):
        """Return k examples, most similar LAST (closest to the real turn in the prompt)."""
        items, index = self.views[blind]
        k = min(k, len(items))
        if how == "random":
            seed = zlib.crc32(json.dumps([segs, history], sort_keys=True).encode())
            return random.Random(seed).sample(items, k)
        if how != "retrieved":
            raise ValueError(f"unknown few-shot method {how!r}; use one of {METHODS}")
        scores = index.scores(describe(segs, history, blind))
        best = sorted(range(len(items)), key=lambda i: (-scores[i], i))[:k]
        return [items[i] for i in reversed(best)]

    def shots(self, mode, segs, history, k=4, how="retrieved"):
        """Examples as (user message, assistant message) pairs in the prompt format of `mode`."""
        blind = mode == "llm"
        key = "solution_blind" if blind else "solution"
        chosen = self.pick(segs, history, k, how, blind)
        pairs = [(llm.user_prompt(mode, e["segments"], {}, e["history"]), json.dumps(e[key])) for e in chosen]
        return pairs, [e["id"] for e in chosen]


_cache = {}


def get(path=None):
    path = path or POOL_PATH
    if path not in _cache:
        _cache[path] = Retriever(path)
    return _cache[path]
