#!/bin/sh
# Downloads MNIST into data/.
set -eu
mkdir -p data
for f in train-images-idx3 train-labels-idx1 t10k-images-idx3 t10k-labels-idx1; do
  curl -fsSL -o "data/$f-ubyte.gz" "https://ossci-datasets.s3.amazonaws.com/mnist/$f-ubyte.gz"
done
