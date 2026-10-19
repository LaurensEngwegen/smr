#!/bin/bash
# Run experiment in container image.sif (rmomo by default)

ENV="ft"
KL=5.0
SEED=1409

# Change accordingly
APPTAINER_ROOT="."
EXP="rmomo" # rmomo, rmemo, modumorph, metamorph

apptainer exec \
--writable-tmpfs \
--nv \
$APPTAINER_ROOT/apptainer/image.sif \
$APPTAINER_ROOT/scripts/$EXP.sh \
$ENV $KL $SEED
