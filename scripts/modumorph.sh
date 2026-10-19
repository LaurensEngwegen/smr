#!/bin/bash

ENV=${1:-ft}
KL=${2:-3.0}
SEED=${3:-1409}

### Modumorph
ALGO="Modumorph"

python tools/train_ppo.py --cfg ./configs/${ENV}.yaml \
OUT_DIR ./output/"${ALGO}"/"${ENV}"/"${KL}"kl/"${SEED}" \
ENV.WALKER_DIR ./unimals_100/train \
RNG_SEED "${SEED}" \
MODEL.TRANSFORMER.EMBEDDING_DROPOUT False \
MODEL.TRANSFORMER.POS_EMBEDDING None \
MODEL.TRANSFORMER.FIX_ATTENTION True \
MODEL.TRANSFORMER.HYPERNET True \
MODEL.TRANSFORMER.CONTEXT_ENCODER linear \
PPO.KL_TARGET_COEF "${KL}" \
ENV_TYPE "${ENV}" \
ALGO "${ALGO}" \
# LOG_WANDB "${ALGO}" \
# Remove LOG_WANDB for no wandb logging