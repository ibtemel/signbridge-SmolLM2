#!/bin/sh
# Pack what the Colab notebook needs: code, test set, example pool, scenarios.
# The recordings and the recogniser weights are not needed for the language-layer experiment.
cd "$(dirname "$0")/.." || exit 1
rm -f colab/signbridge_colab.zip
zip -q -r colab/signbridge_colab.zip llm.py retriever.py requirements.txt README.md scripts tests \
    eval/testset.jsonl eval/example_pool.jsonl eval/scenarios.json -x '*__pycache__*' \
  && echo "wrote colab/signbridge_colab.zip"
