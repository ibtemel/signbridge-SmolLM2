# SignBridge: confidence-aware conversational interface for isolated ASL signs

SignBridge recognises a small vocabulary of isolated ASL signs from a webcam and
uses an LLM to turn them into a conversation with a campus help desk. The
research question is whether giving the LLM the recogniser's **confidence and
alternative candidates**, plus a simple **clarification policy**, reduces wrong
answers when recognition is uncertain, without making the system ask too often.

## Pipeline

```
Webcam (browser)
  └─ MediaPipe Holistic (runs in the browser)
       └─ 149 features per frame: 2 hands x 21 x (x,y,z), 7 body points, brow and mouth ratios,
          normalised to shoulder centre and width
           └─ Segmentation: one sign per run of hand-visible frames (pause between signs)
               └─ BiGRU classifier (sign_model.py): top-3 glosses + temperature-scaled confidence
                   └─ Language layer (llm.py): Model A / B / C, see below
                       └─ Interpretation + intent {act, topic} + reply, or a clarification question
```

Vocabulary (23 signs): HELLO, GOODBYE, YES, NO, HELP, THANK-YOU, SORRY, UNDERSTAND,
NOT-UNDERSTAND, REPEAT, WHERE, WHAT, WHO, WHEN, LIBRARY, CLASSROOM, BATHROOM, FOOD,
WATER, DOCTOR, APPOINTMENT, TOMORROW, OFFICE.

## Experimental comparison

| | Input to the language layer | Confidence used? | History used? |
|---|---|---|---|
| **Model A** `direct` | top-1 glosses, joined into text | no | no |
| **Model B** `llm` | top-1 glosses → LLM | no | yes |
| **Model C** `ours` | top-3 candidates with confidence → LLM, plus a policy in code | yes | yes |
| C ablation `ours_nogate` | same prompt as C, without the code policy | yes (prompt only) | yes |

B and C use the same LLM, knowledge base and JSON output format. The only
difference is the confidence information and the policy, so B vs C measures
exactly that.

**Clarification policy (Model C)**, on the least confident sign in the turn:

| condition | action |
|---|---|
| confidence < 0.50, or top-2 margin < 0.10 | ask which candidate was meant (no LLM call) |
| 0.50 ≤ confidence < 0.80 | LLM decides: answer only if the conversation supports the top candidate, otherwise ask |
| confidence ≥ 0.80 | LLM answers |

The thresholds can be changed with `SIGNBRIDGE_LOW`, `SIGNBRIDGE_HIGH` and `SIGNBRIDGE_MIN_MARGIN`.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

### Choose an LLM for Models B and C

```bash
# local (free): Ollama
ollama pull qwen2.5:3b-instruct && ollama serve
export SIGNBRIDGE_LLM=ollama            # optional: OLLAMA_MODEL=...

# or an API
export SIGNBRIDGE_LLM=openai  OPENAI_API_KEY=...      # optional: OPENAI_MODEL, OPENAI_BASE_URL (any OpenAI-compatible API)
export SIGNBRIDGE_LLM=anthropic ANTHROPIC_API_KEY=... # optional: ANTHROPIC_MODEL
```

With `SIGNBRIDGE_LLM=auto` (default), an API key is used if set, otherwise Ollama if it is running.
If no LLM is found, B and C fall back to **keyword rules**. The UI shows this
("No LLM found") and every reply is labelled `rules (no LLM)`. Rules output is
not an LLM result and should not be reported as one.

## Running

```bash
./run.sh                                   # web app on http://localhost:8000
python tests/test_pipeline.py              # tests (LLM tests use a fake backend, no network needed)
```

The web app's "Try it without a camera" panel sends simulated recogniser output,
so you can demo the language layer (follow-ups, near-ties, clarification) without signing.

## Evaluating the language layer (Models A/B/C)

```bash
python scripts/make_testset.py                    # 208 scripted cases -> eval/testset.jsonl
python scripts/run_evaluation.py --backend ollama # or openai / anthropic
```

The test set takes known-correct sign sequences and adds recognition errors on purpose:

| category | n | what it tests | correct outcome |
|---|---|---|---|
| clear | 50 | correct signs, high confidence | answer with the right intent |
| context_followup | 24 | lone WHEN/WHERE/WHO/WHAT after a topic | answer, topic taken from history |
| clarify_answer | 18 | one-sign answer to "X or Y?" | answer the original question |
| medium_supported | 18 | correct, medium confidence, history supports it | answer |
| medium_unsupported | 18 | correct, medium confidence, no supporting history | answer or ask (both OK) |
| medium_wrong | 24 | wrong top-1 at medium confidence | ask (or answer correctly if history makes it clear) |
| near_tie | 26 | top two within 0.10 | ask |
| low_conf | 20 | confidence < 0.50 | ask |
| confident_wrong | 10 | wrong top-1 at high confidence | reported separately: no system can catch this |

Metrics (in `eval/results_<backend>.json`; per-case rows in `eval/cases_<backend>.csv`):

- **task_success**: share of cases with an acceptable outcome
- **interp_accuracy**: right intent, on cases where answering is the only correct outcome (H1)
- **clarify_precision / clarify_recall**: did the system ask when it should, and only then?
- **wrong_answer_rate**: on ambiguous cases, the share answered with the wrong intent (H2)
- **over_asking_rate**: asked although the input was clear and correct

Intent = `{act, topic}` with a fixed label set, so scoring is exact rather than
BLEU/ROUGE against one reference sentence. Model A is scored on a literal keyword
reading of its glosses, without context.

`eval/results_rules.json` comes from the keyword fallback and only shows that the
harness runs. Those numbers are close to perfect by construction. Report the
numbers from a real LLM backend.

## Few-shot prompting with retrieved examples (Member 4)

Question: can a model below 2 billion parameters (SmolLM2-1.7B-Instruct) compete when it is shown
a few solved examples that match the current turn? Nothing is trained. For each turn,
`retriever.py` picks the `k` most similar solved turns from an example pool and `llm.py` shows
them to the LLM as earlier chat turns, each followed by the correct JSON answer.

| part | choice | why |
|---|---|---|
| LLM | `smollm2:1.7b` through Ollama, JSON mode, temperature 0 | same runtime and settings as the other members; on 2026-11-21 this tag was the instruct model in 8-bit quantisation |
| example pool | 148 solved turns, `eval/example_pool.jsonl` | same generator as the test set with a different seed; see "Keeping it honest" |
| similarity | word overlap (IDF-weighted cosine) over a short description of the turn: signs, confidence as high/medium/low, runner-up close or far, earlier topic | the input is a closed vocabulary of 23 glosses, so there are no paraphrases for embeddings to bridge, and embeddings barely separate confidence 0.45 from 0.90 |
| prompt | examples as user/assistant turns before the real turn, most similar last | the usual few-shot format for chat models |
| Model B | description and examples without any confidence information | B stays the confidence-blind baseline, so B vs C still isolates the confidence |

```bash
ollama pull smollm2:1.7b && ollama serve
export SIGNBRIDGE_LLM=ollama OLLAMA_MODEL=smollm2:1.7b OLLAMA_NUM_CTX=8192 OLLAMA_NUM_PREDICT=400

python scripts/make_examples.py                                # example pool (already in the repo)
python scripts/run_evaluation.py --backend copy   --fewshot retrieved       --tag copy_nearest           # control, no LLM
python scripts/run_evaluation.py --backend ollama                           --tag smollm2_zeroshot       # baseline
python scripts/run_evaluation.py --backend ollama --fewshot random    --k 4 --tag smollm2_random_k4      # control
python scripts/run_evaluation.py --backend ollama --fewshot retrieved --k 4 --tag smollm2_retrieved_k4   # the method
python scripts/compare_runs.py                                 # all runs side by side -> eval/comparison.md
python scripts/run_scenarios.py --backend ollama --tag smollm2 # two user scenarios + nine crash tests
python scripts/analyse_run.py smollm2_retrieved_k4             # kinds of mistake + checks on the reply text
```

`colab/member4_colab.ipynb` runs all of this on a free Colab GPU: upload the notebook and
`colab/signbridge_colab.zip` (rebuild it with `sh colab/make_zip.sh` after changing code), then "Run all".
For the web app: `SIGNBRIDGE_FEWSHOT=retrieved ./run.sh`.

**Runs and what each one is for**

| run | examples shown | answers the question |
|---|---|---|
| zero-shot | none | how good is SmolLM2 with the plain prompt (Member 1's set-up on this model)? |
| random | 4 random ones | do examples help at all? |
| retrieved | the 4 most similar | does picking the examples add something? |
| copy (no LLM) | answer of the most similar example, unchanged | how much does the retriever explain without an LLM? |

**Keeping it honest.** The pool and the test set come from the same generator, which only knows a
few dozen situations, so a retrieved example can be very close to the test case.

- Examples whose input is identical to a test case are removed. 59 of the 208 test cases still have
  an example with the same signs and history (different confidence values).
- Four question/place combinations never occur in the pool (`HELD_OUT` in `scripts/make_examples.py`).
  The 34 scored test cases with such a combination are reported separately as "not in pool"; they show
  whether the model generalises from similar examples or only repeats one.
- The copy control reaches 69% task success for Model C without the code policy: the retriever finds
  the right ask-or-answer decision, but the intent still has to come from the LLM.
- The retriever's weights were chosen on separate development sets (seeds 99 and 123), not on the test set.
- `wrong top-1 at high confidence` cases are not in the pool, because "ask" would be a misleading example.

`eval/scenarios.json` holds two multi-turn user scenarios and nine crash tests. Three repeat Member 1's
crash tests for a direct comparison; the others target this technique: inputs with nothing similar in
the pool, a neighbour with a different confidence situation, and a fact that changed in the knowledge
base while the examples still show the old value.

### Results (SmolLM2-1.7B, run of 2026-11-21)

One run on a Colab T4 GPU: Ollama 0.40.16, `smollm2:1.7b` (Q8_0), context 8192, temperature 0, JSON mode
(`eval/run_info.txt`). All runs side by side are in `eval/comparison.md`, the per-case rows in
`eval/cases_<tag>.csv`, the live conversations in `eval/scenarios_smollm2.md`.

Task success on the 198 scored cases (`confident_wrong` excluded):

| run | Model B | Model C | C without the code policy |
|---|---|---|---|
| zero-shot | 0.0% | 32.3% | 17.7% |
| 4 random examples | 53.5% | 52.5% | 49.5% |
| copy the nearest example (no LLM) | 37.4% | 69.7% | 68.7% |
| **4 retrieved examples** | **62.1%** | **89.9%** | **89.4%** |
| rules reference (no LLM, `results_rules.json`) | 64.6% | 98.0% | 98.0% |

For C without the code policy, where the LLM decides alone:

| | zero-shot | random | retrieved |
|---|---|---|---|
| clarify recall (asked when it should) | 25.9% | 81.0% | 93.1% |
| wrong-answer rate on ambiguous cases | 71.6% | 18.2% | 4.5% |
| over-asking rate | 10.9% | 41.8% | 2.7% |
| invalid output (of 198) | 63 | 0 | 0 |

What the numbers show:

- Retrieved examples take the model from 17.7% to 89.4%. Random examples reach 49.5% and make the model
  over-ask (41.8%), so the choice of examples matters, not just their presence.
- The LLM adds about 20 points to copying the nearest example (68.7%).
- With retrieved examples the wrong-answer rate equals the rules reference (4.5%, the four `medium_wrong`
  cases whose history happens to support the wrong sign), and the code policy adds only 0.5 points.
- Zero-shot fails mostly on the output format: `intent` did not have the required shape in 63 of 198
  cases (180 of 198 for Model B). The raw text of invalid answers was not saved in this run. When the
  format was valid (135 cases), the outcome was acceptable in 35.
- Question/place combinations that are not in the pool: 82.4% (28 of 34) against 90.9% (149 of 164)
  with retrieved examples. With 34 cases this is a hint, not a result. All three over-asking errors
  are in one held-out combination (who + cafeteria).

What the score does not show (`python scripts/analyse_run.py smollm2_retrieved_k4`): task success only
checks the ask-or-answer decision and the intent label, not the sentence the student reads.

- Of 81 correctly labelled answers about a place, 68 contain the reference fact; most of the others
  answer a different question (the hours instead of who can help) or use another place's fact.
- Of 87 clarification questions written by the LLM, 68 name the two signs that were in doubt. With the
  code policy on, 82 of 88 do, because the policy writes the question for low-confidence and near-tie turns.
- In the live conversations the model asked whenever it should have (S2, X1-X4), but it invented facts
  for a sign without knowledge-base entry (X6), mixed facts of different places (X1, S2), did not cope
  with YES/NO, which have no similar example (X7, X8), and repeated the old opening hours from an example
  after the knowledge base had changed (X9).

Known limitations of this run: one run with fixed settings, so no measure of variation; recogniser output
is simulated; pool and test set share a generator (see above); one pool example
(`pool-medium_wrong-011`) shows "ask" although the visible history supports the top sign.

## Training the sign recogniser

```bash
python train.py                               # data/recorded/<GLOSS>/<signer>__*.npy
python train.py --holdout-signer anna         # test on a person the model never saw
python train.py --source synthetic            # smoke test only, see below
```

Record samples in the web app's "Collect" panel (enter a signer id and a gloss).
`train.py` splits the data into train/val/test, fits a softmax temperature on the
validation split so that confidence values are calibrated (Guo et al., 2017), and
writes accuracy, top-3 accuracy and expected calibration error (ECE) before and
after calibration to `model/metrics.json`.

### About the included model and data

- `data/synthetic/` is produced by `scripts/prepare_dataset.py` from hand-written
  motion paths, not from people signing, and several paths do not match the real
  ASL sign. Use it only to check that the pipeline runs.
- The included `model/sign_model.pt` was trained on that synthetic data. The UI
  shows "Trained on: synthetic" and it will not recognise real signing reliably.
  Retrain on recorded data before any live demo or recognition result.
- `sign_model.py` contains hand-written "kinematic priors" that add fixed bonuses
  to the network's scores. They are off by default because they override the
  network and make the confidence meaningless (`SIGNBRIDGE_KINEMATIC_PRIORS=1` to
  enable them for experiments).

## Limitations

- Isolated signs only, with a pause between signs; there is no continuous signing or ASL grammar.
- 23-sign vocabulary in a single help-desk domain.
- The language layer is evaluated on simulated recogniser output; the error rates in the test set are chosen by us, not measured.
- Confident recognition errors cannot be caught by the confidence policy (category `confident_wrong`).
- Facial cues are reduced to two simple ratios (eyebrow height, mouth opening).
- ASL was chosen for data availability; Dutch Sign Language (NGT) is the locally relevant future work.
- No Deaf users were involved yet; their evaluation would be the most important next step.

## Related work

- Duarte et al., *How2Sign: A Large-scale Multimodal Dataset for Continuous American Sign Language*, CVPR 2021.
- Li et al., *Word-level Deep Sign Language Recognition from Video (WLASL)*, WACV 2020.
- Gong et al., *LLMs are Good Sign Language Translators*, CVPR 2024.
- Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017.

These are background references. SignBridge does not use the How2Sign or WLASL
data, and it does not implement Gong et al.'s method.

## Files

```
app.py                     FastAPI server (status, interpret, collect, reset)
sign_model.py              landmark segmentation + BiGRU recogniser
llm.py                     language layer: policy, prompts, backends, Models A/B/C, few-shot option
retriever.py               picks the most similar solved examples for few-shot prompting
train.py                   training with signer hold-out + temperature calibration
static/index.html          web UI (camera, simulation panel, collection)
scripts/make_testset.py    builds eval/testset.jsonl
scripts/run_evaluation.py  scores A/B/C on the test set (--fewshot, --k, --tag)
scripts/make_examples.py   builds the few-shot example pool eval/example_pool.jsonl
scripts/compare_runs.py    puts several evaluation runs side by side
scripts/run_scenarios.py   runs eval/scenarios.json (user scenarios, crash tests) as live conversations
scripts/analyse_run.py     kinds of mistake in a run, and checks on the reply text
colab/                     notebook that runs the Member 4 experiment on a Colab GPU
scripts/prepare_dataset.py synthetic data generator (smoke tests only)
tests/test_pipeline.py     tests
```
