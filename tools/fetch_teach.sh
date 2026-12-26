#!/bin/sh
# Downloads what examples/teach needs into data/teach: DistilBERT before any fine-tuning (268 MB, Apache 2.0), and
# BANKING77, 13,083 messages to a bank sorted into 77 reasons (CC BY 4.0).
set -eu
mkdir -p data/teach
for f in vocab.txt config.json tokenizer_config.json model.safetensors; do
  curl -fsSL -o "data/teach/$f" "https://huggingface.co/distilbert/distilbert-base-uncased/resolve/12040accade4e8a0f71eabdb258fecc2e7e948be/$f"
done
for f in train test; do
  curl -fsSL -o "data/teach/banking-$f.csv" "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/$f.csv"
done
