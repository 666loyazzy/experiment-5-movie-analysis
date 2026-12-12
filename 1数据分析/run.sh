#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if (( $# )); then
    input=$1
else
    if [[ ! -f ml-latest-small/movies.csv || ! -f ml-latest-small/ratings.csv ]]; then
        curl -fsSL https://files.grouplens.org/datasets/movielens/ml-latest-small.zip -o ml-latest-small.zip
        unzip -nq ml-latest-small.zip
    fi
    input=ml-latest-small
fi
spark-submit --master 'local[2]' analyze.py "$input" ../2可视化展示/result.json
