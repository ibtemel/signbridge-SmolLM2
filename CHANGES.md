# What changed (October 2026 cleanup)

## 1. Claims now match the code
- Removed the How2Sign / SignLLM / WLASL files, `/api/dataset/*`, `/api/translate_continuous` and the
  dataset strip in the UI. The "How2Sign glosses" were English words with stop-words removed, the
  retrieved "in-context examples" were unrelated sentences from fitness videos, and the other
  datasets were word lists that nothing used. They are now listed only as related work in the README.
- Removed "ChatGPT-grade", "100% Top-3 accuracy", "100% offline accuracy", "calibrated" and
  "Gong et al. CVPR 2024 CSLT" from the README, UI and code.
- Synthetic samples moved to `data/synthetic/`, and the generator is labelled as a smoke-test tool.
  Recorded samples go to `data/recorded/<GLOSS>/<signer>__<time>.npy`.
- The UI shows what the recogniser was trained on (the included model: synthetic) and which LLM
  backend is actually running.
- The evaluation script no longer prints "100% SUCCESS" unconditionally.

## 2. Recogniser
- Removed the duplicate `Recognizer` class.
- Kinematic priors (+2..+7 logit bonuses) are off by default; they overrode the network and made
  confidence meaningless.
- Confidence uses a temperature fitted by `train.py` on a validation split (temperature scaling).
- `train.py`: `--source recorded|synthetic|all`, `--holdout-signer`, train/val/test split, reports
  accuracy, top-3 and ECE before and after calibration (`model/metrics.json`). Augmentation no
  longer turns missing hands into non-zero noise.
- Tests no longer check accuracy on a training sample.

## 3. Language layer (llm.py)
- Models B and C call a real LLM (Ollama, any OpenAI-compatible API, or Anthropic). Before, without
  Ollama/OpenAI, B and C both ran the same if/else rules and gave identical output.
- B gets glosses + history; C additionally gets top-3 candidates with confidence and the policy.
  Same prompt base, knowledge base and output schema, so B vs C isolates the confidence information.
- One consistent policy (ask < 0.50 or margin < 0.10; LLM decides 0.50-0.80; answer >= 0.80). Before,
  the code used 0.40, the prompt 0.50, and the tiers 0.5/0.8, so HELP 0.45 vs HELLO 0.44 got an answer.
- Clarification asks about the least confident sign (before: always the first sign).
- New ablation mode `ours_nogate` (C's prompt without the code gate).
- Structured output: `intent {act, topic}` from a fixed label set, so answers can be scored exactly.
- The keyword fallback still exists for offline demos, but is labelled `rules (no LLM)` everywhere.
- History is stored per session and mode, and includes pending clarification questions.

## 4. Evaluation
- `scripts/make_testset.py`: 208 scripted cases with injected recognition errors in 9 categories.
- `scripts/run_evaluation.py`: runs in-process (no server), reports task success, interpretation
  accuracy, clarification precision/recall, wrong-answer rate and over-asking rate, overall and per
  category, plus a CSV with every case for error analysis.

## 5. Web UI
- LLM text is HTML-escaped before display.
- The page keeps working (simulation, status) when MediaPipe can't load from the CDN.
- The simulation panel replays a scripted conversation (follow-up, near-tie, clarification answer).
  Confidence and alternative apply to the last sign.
- The Collect panel asks for a signer id.

## Not verified here
PyTorch could not be installed in the environment where these changes were made, so `train.py`,
`sign_model.py` and the app tests that need torch were checked for syntax but not run. Please run
`python tests/test_pipeline.py` and `python train.py --source synthetic` once on your machine.
