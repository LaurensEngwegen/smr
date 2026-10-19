#!/bin/bash

python tools/evaluate.py \
--policy_path output/RMoMo/ft/5.0kl_80_20 \
--test_folder unimals_100/test70 \
--deterministic
