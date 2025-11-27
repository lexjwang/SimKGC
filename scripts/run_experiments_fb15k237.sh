#!/usr/bin/env bash

set -x
set -e

TASK="FB15k237"
DIR="$( cd "$( dirname "$0" )" && cd .. && pwd )"
echo "working directory: ${DIR}"
DATA_DIR="${DIR}/data/${TASK}"

# NOTE: Memory Release
# When the first python command finishes, its process exits and the OS automatically 
# reclaims all GPU memory. The second command starts with a fresh state.

# Experiment 2: Train with laplace-loss-weight=0.5 (Suffix 0.5)
echo "========================================================"
echo "Running Experiment 2: Laplacian Weight 0.5 (Output: ${TASK}_0.5)"
echo "========================================================"

OUTPUT_DIR="${DIR}/checkpoint/${TASK}_0.7"
LAPLACIAN_PATH="${DATA_DIR}/laplacian_vectors_k64.npz"

# Check if Laplacian file exists, if not, generate it
if [ ! -f "$LAPLACIAN_PATH" ]; then
    echo "Laplacian vectors not found at ${LAPLACIAN_PATH}. Generating..."
    python3 build_laplacian_embeddings.py \
      --train-path "${DATA_DIR}/train.txt.json" \
      --num-eigenvectors 64 \
      --output-path "${LAPLACIAN_PATH}"
fi

# Copy main.py to a temporary file with a unique name for process identification
EXP2_SCRIPT="wj_main_${TASK}_lap_0.7.py"
cp main.py "${EXP2_SCRIPT}"

python3 -u "${EXP2_SCRIPT}" \
--model-dir "${OUTPUT_DIR}" \
--pretrained-model models/bert-base-uncased \
--pooling mean \
--lr 1e-5 \
--use-link-graph \
--train-path "$DATA_DIR/train.txt.json" \
--valid-path "$DATA_DIR/valid.txt.json" \
--task ${TASK} \
--batch-size 450 \
--print-freq 200 \
--additive-margin 0.02 \
--use-amp \
--use-self-negative \
--finetune-t \
--pre-batch 2 \
--epochs 10 \
--workers 4 \
--max-to-keep 5 \
--laplacian-path "${LAPLACIAN_PATH}" \
--laplacian-loss-weight 0.7

# Cleanup
rm "${EXP2_SCRIPT}"

# Experiment 2: Train with laplace-loss-weight=0.8 (Suffix 0.5)
echo "========================================================"
echo "Running Experiment 2: Laplacian Weight 0.8 (Output: ${TASK}_0.5)"
echo "========================================================"

OUTPUT_DIR="${DIR}/checkpoint/${TASK}_0.8"
LAPLACIAN_PATH="${DATA_DIR}/laplacian_vectors_k64.npz"

# Check if Laplacian file exists, if not, generate it
if [ ! -f "$LAPLACIAN_PATH" ]; then
    echo "Laplacian vectors not found at ${LAPLACIAN_PATH}. Generating..."
    python3 build_laplacian_embeddings.py \
      --train-path "${DATA_DIR}/train.txt.json" \
      --num-eigenvectors 64 \
      --output-path "${LAPLACIAN_PATH}"
fi

# Copy main.py to a temporary file with a unique name for process identification
EXP2_SCRIPT="wj_main_${TASK}_lap_0.8.py"
cp main.py "${EXP2_SCRIPT}"

python3 -u "${EXP2_SCRIPT}" \
--model-dir "${OUTPUT_DIR}" \
--pretrained-model models/bert-base-uncased \
--pooling mean \
--lr 1e-5 \
--use-link-graph \
--train-path "$DATA_DIR/train.txt.json" \
--valid-path "$DATA_DIR/valid.txt.json" \
--task ${TASK} \
--batch-size 450 \
--print-freq 200 \
--additive-margin 0.02 \
--use-amp \
--use-self-negative \
--finetune-t \
--pre-batch 2 \
--epochs 10 \
--workers 4 \
--max-to-keep 5 \
--laplacian-path "${LAPLACIAN_PATH}" \
--laplacian-loss-weight 0.8

# Cleanup
rm "${EXP2_SCRIPT}"

# Experiment 3: Train with laplace-loss-weight=0.5 (Suffix 0.5)
echo "========================================================"
echo "Running Experiment 2: Laplacian Weight 0.5 (Output: ${TASK}_0.5)"
echo "========================================================"

OUTPUT_DIR="${DIR}/checkpoint/${TASK}_1"
LAPLACIAN_PATH="${DATA_DIR}/laplacian_vectors_k64.npz"

# Check if Laplacian file exists, if not, generate it
if [ ! -f "$LAPLACIAN_PATH" ]; then
    echo "Laplacian vectors not found at ${LAPLACIAN_PATH}. Generating..."
    python3 build_laplacian_embeddings.py \
      --train-path "${DATA_DIR}/train.txt.json" \
      --num-eigenvectors 64 \
      --output-path "${LAPLACIAN_PATH}"
fi

# Copy main.py to a temporary file with a unique name for process identification
EXP2_SCRIPT="wj_main_${TASK}_lap_1.py"
cp main.py "${EXP2_SCRIPT}"

python3 -u "${EXP2_SCRIPT}" \
--model-dir "${OUTPUT_DIR}" \
--pretrained-model models/bert-base-uncased \
--pooling mean \
--lr 1e-5 \
--use-link-graph \
--train-path "$DATA_DIR/train.txt.json" \
--valid-path "$DATA_DIR/valid.txt.json" \
--task ${TASK} \
--batch-size 450 \
--print-freq 200 \
--additive-margin 0.02 \
--use-amp \
--use-self-negative \
--finetune-t \
--pre-batch 2 \
--epochs 10 \
--workers 4 \
--max-to-keep 5 \
--laplacian-path "${LAPLACIAN_PATH}" \
--laplacian-loss-weight 1

# Cleanup
rm "${EXP2_SCRIPT}"

echo "All experiments completed successfully."
