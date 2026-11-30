# Comparison of evaluation runs

Runs: 4. Cases per run: 208. Test set: 799e1ff3bb76.

All rates exclude the 10 `confident_wrong` cases, as in run_evaluation.py. "in pool" / "not in pool" is task success on the cases whose question/place combination does or does not occur in the few-shot example pool. Runs marked [not an LLM] are reference points.

## Model B (signs only, no confidence)

| run | task success | interp. accuracy | clarify recall | wrong answers | over-asking | invalid output | in pool | not in pool | time/turn |
|---|---|---|---|---|---|---|---|---|---|
| copy_nearest (copy-nearest (no LLM); retrieved examples, k=4) [not an LLM] | 37.4% | 55.5% | 0.0% | 65.9% | 0.0% | 0 | 45.1% | 0.0% | 0.00s |
| smollm2_zeroshot (ollama:smollm2:1.7b; zero-shot) | 0.0% | 0.0% | 0.0% | 100.0% | 15.5% | 180 | 0.0% | 0.0% | 0.74s |
| smollm2_random_k4 (ollama:smollm2:1.7b; random examples, k=4) | 53.5% | 80.0% | 0.0% | 55.7% | 2.7% | 1 | 53.0% | 55.9% | 1.36s |
| smollm2_retrieved_k4 (ollama:smollm2:1.7b; retrieved examples, k=4) | 62.1% | 95.5% | 0.0% | 53.4% | 0.0% | 1 | 62.8% | 58.8% | 1.37s |

## Model C (confidence in the prompt + code policy)

| run | task success | interp. accuracy | clarify recall | wrong answers | over-asking | invalid output | in pool | not in pool | time/turn |
|---|---|---|---|---|---|---|---|---|---|
| copy_nearest (copy-nearest (no LLM); retrieved examples, k=4) [not an LLM] | 69.7% | 49.1% | 93.1% | 4.5% | 0.0% | 0 | 74.4% | 47.1% | 0.00s |
| smollm2_zeroshot (ollama:smollm2:1.7b; zero-shot) | 32.3% | 9.1% | 82.8% | 38.6% | 12.7% | 48 | 30.5% | 41.2% | 0.65s |
| smollm2_random_k4 (ollama:smollm2:1.7b; random examples, k=4) | 52.5% | 25.5% | 89.7% | 13.6% | 40.0% | 0 | 52.4% | 52.9% | 0.92s |
| smollm2_retrieved_k4 (ollama:smollm2:1.7b; retrieved examples, k=4) | 89.9% | 85.5% | 93.1% | 4.5% | 3.6% | 0 | 91.5% | 82.4% | 1.02s |

## Model C without the code policy (the LLM decides alone)

| run | task success | interp. accuracy | clarify recall | wrong answers | over-asking | invalid output | in pool | not in pool | time/turn |
|---|---|---|---|---|---|---|---|---|---|
| copy_nearest (copy-nearest (no LLM); retrieved examples, k=4) [not an LLM] | 68.7% | 49.1% | 89.7% | 6.8% | 0.0% | 0 | 73.2% | 47.1% | 0.00s |
| smollm2_zeroshot (ollama:smollm2:1.7b; zero-shot) | 17.7% | 11.8% | 25.9% | 71.6% | 10.9% | 63 | 17.1% | 20.6% | 0.78s |
| smollm2_random_k4 (ollama:smollm2:1.7b; random examples, k=4) | 49.5% | 24.5% | 81.0% | 18.2% | 41.8% | 0 | 50.0% | 47.1% | 0.92s |
| smollm2_retrieved_k4 (ollama:smollm2:1.7b; retrieved examples, k=4) | 89.4% | 84.5% | 93.1% | 4.5% | 2.7% | 0 | 90.9% | 82.4% | 0.93s |

## Task success by category: Model C (confidence in the prompt + code policy)

| run | clarify_answer | clear | confident_wrong | context_followup | low_conf | medium_supported | medium_unsupported | medium_wrong | near_tie |
|---|---|---|---|---|---|---|---|---|---|
| copy_nearest (copy-nearest (no LLM); retrieved examples, k=4) [not an LLM] | 27.8% | 68.0% | 0.0% | 41.7% | 100.0% | 27.8% | 100.0% | 83.3% | 100.0% |
| smollm2_zeroshot (ollama:smollm2:1.7b; zero-shot) | 0.0% | 6.0% | 0.0% | 8.3% | 100.0% | 27.8% | 27.8% | 12.5% | 100.0% |
| smollm2_random_k4 (ollama:smollm2:1.7b; random examples, k=4) | 27.8% | 24.0% | 50.0% | 33.3% | 100.0% | 16.7% | 77.8% | 66.7% | 100.0% |
| smollm2_retrieved_k4 (ollama:smollm2:1.7b; retrieved examples, k=4) | 100.0% | 84.0% | 0.0% | 87.5% | 100.0% | 72.2% | 100.0% | 83.3% | 100.0% |

## Task success by category: Model C without the code policy (the LLM decides alone)

| run | clarify_answer | clear | confident_wrong | context_followup | low_conf | medium_supported | medium_unsupported | medium_wrong | near_tie |
|---|---|---|---|---|---|---|---|---|---|
| copy_nearest (copy-nearest (no LLM); retrieved examples, k=4) [not an LLM] | 27.8% | 68.0% | 0.0% | 41.7% | 100.0% | 27.8% | 100.0% | 83.3% | 92.3% |
| smollm2_zeroshot (ollama:smollm2:1.7b; zero-shot) | 0.0% | 8.0% | 0.0% | 12.5% | 30.0% | 33.3% | 27.8% | 12.5% | 30.8% |
| smollm2_random_k4 (ollama:smollm2:1.7b; random examples, k=4) | 22.2% | 26.0% | 50.0% | 33.3% | 100.0% | 11.1% | 77.8% | 62.5% | 84.6% |
| smollm2_retrieved_k4 (ollama:smollm2:1.7b; retrieved examples, k=4) | 100.0% | 80.0% | 0.0% | 87.5% | 100.0% | 77.8% | 100.0% | 83.3% | 100.0% |
