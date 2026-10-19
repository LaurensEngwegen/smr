# Shared Modular Recurrence
This is the code for the paper [Shared Modular Recurrence in Contextual MDPs for Universal Morphology Control](https://arxiv.org/abs/2506.08630).
Our work extends [MetaMorph](https://arxiv.org/abs/2203.11931) and [ModuMorph](https://arxiv.org/abs/2302.11070) by introducing shared modular recurrence to these state-of-the-art transformer architectures: Recurrent MetaMorph (R-MeMo) and Recurrent ModuMorph (R-MoMo). This enables the Reinforcement Learning agent to infer relevant unobservable context to learn a policy that can better generalize control to different robot morphologies.

<p align="center">
    <img src="images/morphologies.png" width="400" alt="Morphologies">
</p>

## UNIMAL benchmark
Experiments in our paper are performed on the UNIMAL benchmark, consisting of 100 training and 100 test robots. Follow the instructions provided in the [MetaMorph repository](https://github.com/agrimgupta92/metamorph/blob/main/README.md) to install the benchmark.
The benchmark will be located at `./unimals_100/`. The test robots can then be split in a validation and test set by running `python tools/make_val_test_set.py`.

## Setup, training and evaluation
For easy installation and reproducibility we provide `apptainer/recipe.def` to create an [Apptainer](https://apptainer.org/) image with: `./scripts/build_image.sh`.
Experiments can then be performed by running: `./scripts/run_experiment.sh`, where the algorithm can be specified (through EXP) and the algorithm hyperparameters can be set in `scripts/{algorithm}.sh`.

Alternatively, one can create a conda environment and run experiments (after installing MuJoCo 2.0):
```
conda env create -f apptainer/environment.yml
conda activate smr
python -m pip install -e .
./scripts/rmomo.sh
```

After training, learned policies can be evaluated on test robots with `scripts/evaluate.sh`, which will, by default, evaluate on seeds 1409-1418 unless a specific `--seed` is passed in the `tools/evaluate.py` call.


## Hyperparameters for experimentation

The KL hyperparameter value used for each algorithm-environment combination can be found in the paper.

To get familiar with the code and experiment with different settings, it can be helpful to reduce computational load by lowering the following hyperparameters:

- The total number of training steps: `PPO.MAX_STATE_ACTION_PAIRS` (default: 1e8 for Flat Terrain and Incline, 2e8 for Variable Terrain and Obstacles)
- The number of transformer layers: `MODEL.TRANSFORMER.NLAYERS` (default: 5)
- The number of parallel environments for rollouts: `PPO.NUM_ENVS` (default: 32)
- The number of rollout steps in each parallel environment: `PPO.TIMESTEPS` (default: 2560)
- The batch size for PPO updates: `PPO.BATCH_SIZE` (default: 5120, note that `NUM_ENVS`*`TIMESTEPS` should at least be `BATCH_SIZE`)

Results will then, however, be different from those reported in the paper.


## Acknowledgements
We have built on top of the [MetaMorph](https://github.com/agrimgupta92/metamorph/tree/main) and [ModuMorph](https://github.com/MasterXiong/ModuMorph/tree/main) code bases.
Our main contributions can be found in `metamorph/algos/ppo/buffer.py`, `metamorph/algos/ppo/model.py` and `metamorph/algos/ppo/ppo.py`.

