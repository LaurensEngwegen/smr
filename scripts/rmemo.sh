#!/bin/bash

ENV=${1:-ft}
KL=${2:-3.0}
SEED=${3:-1409}

CHUNK=${4:-80}
BURNIN=${5:-20}

### RMeMo
ALGO="RMeMo"

python tools/train_ppo.py --cfg ./configs/${ENV}.yaml --no_context_in_state \
OUT_DIR ./output/"${ALGO}"/"${ENV}"/"${KL}"kl_"${CHUNK}"_"${BURNIN}"/"${SEED}" \
ENV.WALKER_DIR ./unimals_100/train \
RNG_SEED "${SEED}" \
MODEL.TRANSFORMER.EMBEDDING_DROPOUT False \
MODEL.TRANSFORMER.POS_EMBEDDING None \
PPO.KL_TARGET_COEF "${KL}" \
SEPARATE_CONTEXT True \
MODEL.RNN.LAYERS 1 \
MODEL.RNN.CHUNK_SIZE "${CHUNK}" \
MODEL.RNN.BURN_IN "${BURNIN}" \
MODEL.RNN.STORE_HIDDEN True \
MODEL.RNN.TYPE "LSTM" \
ENV_TYPE "${ENV}" \
ALGO "${ALGO}" \
# LOG_WANDB "${ALGO}" \
# Remove LOG_WANDB for no wandb logging
