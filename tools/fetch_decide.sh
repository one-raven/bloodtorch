#!/bin/sh
# Downloads a DistilBERT trained to judge whether one sentence follows from another into data/ (268 MB).
# Typeform published it without saying what licence it has.
set -eu
mkdir -p data/decide
for f in vocab.txt config.json tokenizer_config.json model.safetensors; do
  curl -fsSL -o "data/decide/$f" "https://huggingface.co/typeform/distilbert-base-uncased-mnli/resolve/cfa538a0fddbbd978fefe8966c1aeff7ad409c90/$f"
done
