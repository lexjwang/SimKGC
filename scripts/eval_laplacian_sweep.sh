#!/usr/bin/env bash

set -x
set -euo pipefail

model_path="bert"
task="WN18RR"
if [[ $# -ge 1 && ! "$1" == "--"* ]]; then
    model_path=$1
    shift
fi
if [[ $# -ge 1 && ! "$1" == "--"* ]]; then
    task=$1
    shift
fi

DIR="$( cd "$( dirname "$0" )" && cd .. && pwd )"
echo "working directory: ${DIR}"
if [ -z "${DATA_DIR:-}" ]; then
  DATA_DIR="${DIR}/data/${task}"
fi

test_path="${DATA_DIR}/test.txt.json"
if [[ $# -ge 1 && ! "$1" == "--"* ]]; then
    test_path=$1
    shift
fi

neighbor_weight=0.05
rerank_n_hop=2
if [ "${task}" = "WN18RR" ]; then
  rerank_n_hop=5
fi
if [ "${task}" = "wiki5m_ind" ]; then
  neighbor_weight=0.0
fi

prefix=$(dirname "${model_path}")
basename=$(basename "${model_path}")
split=$(basename "${test_path}")

for weight in $(seq 0.1 0.1 0.5); do
  python3 -u "${DIR}/evaluate.py" \
    --task "${task}" \
    --is-test \
    --eval-model-path "${model_path}" \
    --neighbor-weight "${neighbor_weight}" \
    --rerank-n-hop "${rerank_n_hop}" \
    --train-path "${DATA_DIR}/train.txt.json" \
    --valid-path "${test_path}" \
    --laplacian-path "${DATA_DIR}/laplacian_vectors_k64.npz" \
    --laplacian-score-weight "${weight}" "$@"

  suffix="lap${weight}"
  metrics_file="${prefix}/metrics_${split}_${basename}.json"
  if [ -f "${metrics_file}" ]; then
    mv "${metrics_file}" "${metrics_file%.json}_${suffix}.json"
  fi
  for direction in forward backward; do
    eval_file="${prefix}/eval_${split}_${direction}_${basename}.json"
    if [ -f "${eval_file}" ]; then
      mv "${eval_file}" "${eval_file%.json}_${suffix}.json"
    fi
  done
done
