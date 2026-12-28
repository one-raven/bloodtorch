#!/bin/sh
# Downloads the English part of Amazon's MASSIVE dataset (CC BY 4.0) into data/commands/massive, for `commands train`.
set -e
cd "$(dirname "$0")/.."
mkdir -p data/commands/massive
curl -fsSL https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz -o data/commands/massive/all.tar.gz
tar xzf data/commands/massive/all.tar.gz -C data/commands/massive --strip-components=1 1.1/data/en-US.jsonl 1.1/LICENSE 1.1/NOTICE.md
rm data/commands/massive/all.tar.gz
