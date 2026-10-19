import argparse
import os
import torch
import numpy as np
import pickle
from scipy.stats import t

from metamorph.config import cfg
from metamorph.algos.ppo.ppo import PPO, RecurrentPPO
from metamorph.algos.ppo.envs import *

from tools.train_ppo import set_cfg_options

# To avoid gym/spaces/box.py RuntimeWarning from casting
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, module="gym")

torch.manual_seed(0)


# Evaluate on a single robot
def evaluate(policy, env):
    episode_return = np.zeros(cfg.PPO.NUM_ENVS)
    not_done = np.ones(cfg.PPO.NUM_ENVS)
    obs = env.reset()

    if cfg.ALGO in ['RMeMo', 'RMoMo']:
        prev_act = torch.zeros((cfg.PPO.NUM_ENVS, cfg.MODEL.MAX_LIMBS * policy.ac.mu_net.act_dim), device=cfg.DEVICE)
        policy.ac.init_rnn(batch_size=cfg.PPO.NUM_ENVS*cfg.MODEL.MAX_LIMBS)
        
    for t in range(2000):
        if cfg.ALGO in ['RMeMo', 'RMoMo']:
            _, act, _, _, _ = policy.act(obs, prev_act, return_attention=False, compute_val=False)
            prev_act = act
        else:
            _, act, _, _, _ = policy.act(obs, return_attention=False, compute_val=False)
        
        obs, reward, done, infos = env.step(act)
        
        # If an environment is done: add the return
        idx = np.where(done)[0]
        for i in idx:
            if not_done[i] == 1:
                not_done[i] = 0
                episode_return[i] = infos[i]['episode']['r']
        if not_done.sum() == 0:
            break
    
    return episode_return


def evaluate_model(
    model_path, 
    agent_path, 
    policy_folder, 
    suffix=None, 
    terminate_on_fall=True, 
    deterministic=False, 
    checkpoint=None
):
    '''
    model_path: the path of the .pt model file to evaluate
    agent_path: the path of the test agents
    policy_folder: the path to the folder which contains config.yaml (should be the same folder as model_path)
    suffix: suffix in the name of the file to save evaluation results
    terminate_on_fall: whether to early stop an episode if the agent's height is below some threshold value
    deterministic: whether take a deterministic action (mean of the Gaussian action distribution) or a random action
    '''

    test_agents = [x.split('.')[0] for x in os.listdir(f'{agent_path}/xml')]

    print (policy_folder)
    cfg.merge_from_file(f'{policy_folder}/config.yaml')
    cfg.PPO.CHECKPOINT_PATH = model_path
    cfg.ENV.WALKERS = []
    cfg.ENV.WALKER_DIR = agent_path
    cfg.OUT_DIR = './eval'
    cfg.TERMINATE_ON_FALL = terminate_on_fall
    cfg.DETERMINISTIC = deterministic
    cfg.PPO.NUM_ENVS = 32
    # Don't log evaluation
    cfg.LOG_WANDB = None

    set_cfg_options()

    if cfg.ALGO in ['RMeMo', 'RMoMo']:
        ppo_trainer = RecurrentPPO()
    else:
        ppo_trainer = PPO()
    
    policy = ppo_trainer.agent
    # change to eval mode as we may have dropout in the model
    policy.ac.eval()

    print('Proprioceptive obs types:', cfg.MODEL.PROPRIOCEPTIVE_OBS_TYPES)
    print('Contextual obs types:', cfg.MODEL.CONTEXT_OBS_TYPES)

    # set the output file name    
    folder_name = os.path.join(policy_folder.split('/')[0], policy_folder.split('/')[1], policy_folder.split('/')[2])
    if checkpoint is not None:
        folder_name = os.path.join(folder_name, f'cp_{checkpoint}')
    output_name = policy_folder.split('/')[3]
    
    if suffix is not None:
        output_name = f'{output_name}_{suffix}'
    # the evaluation result is saved in `eval/folder_name/file_name.pkl`
    output_name = folder_name + '/' + output_name

    os.makedirs(f'eval/{folder_name}', exist_ok=True)
    print (output_name)

    # load the evaluation results we may have generated before
    if os.path.exists(f'eval/{output_name}.pkl'):
        with open(f'eval/{output_name}.pkl', 'rb') as f:
            eval_result = pickle.load(f)
    else:
        eval_result = {}
    
    for i, agent in enumerate(test_agents):
        if agent in eval_result:
            continue
        
        envs = make_vec_envs(xml_file=agent, training=False, norm_rew=False, render_policy=True)
        set_ob_rms(envs, get_ob_rms(ppo_trainer.envs))
        
        episode_return = evaluate(policy, envs)
        
        envs.close()
        print (f'{i}. {agent}:\n\t{episode_return.mean():.2f} +- {episode_return.std():.2f}')
        eval_result[agent] = episode_return

        # Write every 100 robots (for large dynamics/kinematics robot dataset)
        if i % 100 == 0:
            with open(f'eval/{output_name}.pkl', 'wb') as f:
                pickle.dump(eval_result, f)
                
    with open(f'eval/{output_name}.pkl', 'wb') as f:
        pickle.dump(eval_result, f)

    avg_score = [np.mean(eval_result[agent]) for agent in test_agents]

    print(f'Avg. score across all test agents: {np.array(avg_score).mean()} +- {np.array(avg_score).std()}')

    return np.array(avg_score)


if __name__ == '__main__':
    # example command: python tools/evaluate.py --policy_path output/example --test_folder unimals_100/test --seed 1409
    parser = argparse.ArgumentParser(description="Evaluate a RL agent")
    parser.add_argument("--policy_path", default=None, type=str)
    parser.add_argument("--policy_name", default='Unimal-v0', type=str)
    parser.add_argument("--terminate_on_fall", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--seed", default=None, type=int)
    parser.add_argument("--test_folder", default='unimals_100/test70', type=str)
    
    parser.add_argument("--make_single_agents_folder", action="store_true")
    
    args = parser.parse_args()
    
    if args.make_single_agents_folder:
        def create_data(source_folder, target_folder):
            # os.mkdir(target_folder, exist_ok=True)
            agent_names = [x.split('.')[0] for x in os.listdir(f'{source_folder}/xml')]
            for agent in agent_names:
                # os.makedirs(f'{target_folder}/{agent}', exist_ok=True)
                os.makedirs(f'{target_folder}/{agent}/xml', exist_ok=True)
                os.makedirs(f'{target_folder}/{agent}/metadata', exist_ok=True)
                os.system(f'cp {source_folder}/xml/{agent}.xml {target_folder}/{agent}/xml/')
                os.system(f'cp {source_folder}/metadata/{agent}.json {target_folder}/{agent}/metadata/')
        create_data('unimals_100/train', 'unimals_single_task')
        create_data('unimals_100/test70', 'unimals_single_task')

    suffix = []
    if args.terminate_on_fall:
        suffix.append('terminate_on_fall')
    if args.deterministic:
        suffix.append('deterministic')
    if '/' in args.test_folder:
        suffix.append(args.test_folder.split('/')[1])
    else:
        suffix.append(args.test_folder)
    if 'checkpoint' in args.policy_name:
        checkpoint = args.policy_name.split('_')[1]
        suffix.append(f'cp_{checkpoint}')
    else:
        checkpoint = None
    if len(suffix) == 0:
        suffix = None
    else:
        suffix = '_'.join(suffix)
    print (suffix)

    if args.seed is not None:
        seeds = [str(args.seed)]
    else:
        seeds = [str(seed) for seed in range(1409, 1419)]

    policy_path = args.policy_path
    # `scores` saves each agent's average return in each seed
    scores = []
    for seed in seeds:
        seedsuffix = suffix+f'_{seed}'
        model_path = os.path.join(policy_path, seed, args.policy_name + '.pt')
        score = evaluate_model(
            model_path, 
            args.test_folder, 
            os.path.join(policy_path, seed), 
            suffix=seedsuffix, 
            terminate_on_fall=args.terminate_on_fall, 
            deterministic=args.deterministic,
            checkpoint=checkpoint
        )
        scores.append(score)
    scores = np.stack(scores)
    
    seed_scores = scores.mean(axis=1)
    print (f'\nReturn across all seeds (mean +- std): {seed_scores.mean()} +- {seed_scores.std()}')
    if len(seeds) > 1:
        sem = seed_scores.std() / np.sqrt(len(seeds))
        t_val = t.ppf(0.975, df=len(seeds)-1)
        ci_95 = sem * t_val
        print(f'95% CI: {ci_95}')

    flattened_scores = scores.flatten()
    
    print(f'min: {flattened_scores.min()}')
    print(f'max: {flattened_scores.max()}')
    print(f'median: {np.median(scores, axis=1)}')

    
