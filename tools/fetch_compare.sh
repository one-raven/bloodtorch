#!/bin/sh
# Downloads what tools/compare_decide.py needs into data/compare: the RTE yes/no questions and four models (2.8 GB).
# The models come with their own Python code, which the comparison runs. The versions are pinned to the ones that were tested.
set -eu
mkdir -p data/compare
python3 - <<'PY'
import json, urllib.request
rows = []
for offset in range(0, 277, 100):
    url = f"https://datasets-server.huggingface.co/rows?dataset=nyu-mll/glue&config=rte&split=validation&offset={offset}&length=100"
    rows += [r["row"] for r in json.load(urllib.request.urlopen(url, timeout=60))["rows"]]
assert len(rows) == 277, len(rows)
with open("data/compare/rte.tsv", "w", encoding="utf8") as f:
    for r in rows:
        f.write("\t".join(["no" if r["label"] else "yes", *(" ".join(r[k].split()) for k in ("sentence1", "sentence2"))]) + "\n")
PY
fetch() {
  repo=$1 revision=$2 folder=data/compare/$(basename "$1")
  shift 2
  for f in "$@"; do
    mkdir -p "$(dirname "$folder/$f")"
    curl -fsSL -o "$folder/$f" "https://huggingface.co/$repo/resolve/$revision/$f"
  done
}
vela="config.json configuration_ultrabert.py modeling_ultrabert.py model.safetensors render31.py tokenizer.json tokenizer_config.json vela3_encoder.py"
fetch vllm-sr/vela3.1-pico-150m 8d64b784777d2cf7d5527a0edab769bc323c84c1 $vela
fetch vllm-sr/vela3.1-pico-380m 9070612837e3570184a1163813b85ca1e221a024 $vela
fetch fastino/GLiDE-0.4B 16fb9d63cc34d1b4b5a1fb7cbf2d9d4a3dd5ad71 LICENSE NOTICE config.json decision_config.json glide/__init__.py glide/encoder.py glide/images.py glide/model.py glide/nvfp4.py glide/prompt.py model-00001-of-00001.safetensors model.safetensors.index.json readout.safetensors render_tokenizer/chat_template.jinja render_tokenizer/tokenizer.json render_tokenizer/tokenizer_config.json special_tokens_map.json tokenizer.json tokenizer_config.json
fetch tasksource/UltraBERT-150M-nli 8b505fbafe49aacf7888093a36c7c54f636b00cc config.json configuration_ultrabert.py modeling_ultrabert.py model.safetensors tokenizer.json tokenizer_config.json
