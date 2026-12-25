#!/bin/sh
# Downloads a DistilBERT trained to tell positive sentences from negative ones into data/ (268 MB, Apache 2.0).
set -eu
mkdir -p data/sentiment
for f in vocab.txt config.json tokenizer_config.json model.safetensors; do
  curl -fsSL -o "data/sentiment/$f" "https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english/resolve/714eb0fa89d2f80546fda750413ed43d93601a13/$f"
done
# The 872 sentences people usually test it on: SST-2, from the GLUE benchmark.
curl -fsSL -o data/sst2.zip https://dl.fbaipublicfiles.com/glue/data/SST-2.zip
unzip -p data/sst2.zip SST-2/dev.tsv > data/sentiment/test.tsv
rm data/sst2.zip
