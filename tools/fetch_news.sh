#!/bin/sh
# Downloads the AG News topic dataset into data/. It's free for non-commercial use.
set -eu
mkdir -p data
for f in train test; do
  curl -fsSL -o "data/news-$f.csv" "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/$f.csv"
done
