import gym
import torch
import numpy as np
from torch.utils.data.sampler import BatchSampler
from torch.utils.data.sampler import SubsetRandomSampler
from collections import defaultdict

from metamorph.config import cfg


class Buffer(object):
    def __init__(self, obs_space, act_shape):
        T, P = cfg.PPO.TIMESTEPS, cfg.PPO.NUM_ENVS

        if isinstance(obs_space, gym.spaces.Dict):
            self.obs = {}
            for obs_type, obs_space_ in obs_space.spaces.items():
                self.obs[obs_type] = torch.zeros(T, P, *obs_space_.shape)
        else:
            self.obs = torch.zeros(T, P, *obs_space.shape)

        self.act = torch.zeros(T, P, *act_shape)
        self.val = torch.zeros(T, P, 1)
        self.rew = torch.zeros(T, P, 1)
        self.ret = torch.zeros(T, P, 1)
        self.logp = torch.zeros(T, P, 1)
        self.masks = torch.ones(T, P, 1)
        self.timeout = torch.ones(T, P, 1)
        self.dropout_mask_v = torch.ones(T, P, 12, 128)
        self.dropout_mask_mu = torch.ones(T, P, 12, 128)
        self.unimal_ids = torch.zeros(T, P).long()

        self.step = 0

    def to(self, device):
        if isinstance(self.obs, dict):
            for obs_type, obs_space in self.obs.items():
                self.obs[obs_type] = self.obs[obs_type].to(device)
        else:
            self.obs = self.obs.to(device)
        self.act = self.act.to(device)
        self.val = self.val.to(device)
        self.rew = self.rew.to(device)
        self.ret = self.ret.to(device)
        self.logp = self.logp.to(device)
        self.masks = self.masks.to(device)
        self.timeout = self.timeout.to(device)
        self.dropout_mask_v = self.dropout_mask_v.to(device)
        self.dropout_mask_mu = self.dropout_mask_mu.to(device)
        self.unimal_ids = self.unimal_ids.to(device)

    def insert(self, obs, act, logp, val, rew, masks, timeouts, dropout_mask_v, dropout_mask_mu, unimal_ids):
        if isinstance(obs, dict):
            for obs_type, obs_val in obs.items():
                self.obs[obs_type][self.step] = obs_val
        else:
            self.obs[self.step] = obs
        self.act[self.step] = act
        self.val[self.step] = val
        self.rew[self.step] = rew
        self.logp[self.step] = logp
        self.masks[self.step] = masks
        self.timeout[self.step] = timeouts
        self.dropout_mask_v[self.step] = dropout_mask_v
        self.dropout_mask_mu[self.step] = dropout_mask_mu
        self.unimal_ids[self.step] = torch.LongTensor(unimal_ids)

        self.step = (self.step + 1) % cfg.PPO.TIMESTEPS

    def compute_returns(self, next_value):
        """
        We use ret as approximate gt for value function for training. When step
        is terminal state we need to handle two cases:
        1. Agent Died: timeout[step] = 1 and mask[step] = 0. This ensures
           gae is reset to 0 and self.ret[step] = 0.
        2. Agent Alive but done true due to timeout: timeout[step] = 0
           mask[step] = 0. This ensures gae = 0 and self.ret[step] = val[step].
        """
        gamma, gae_lambda = cfg.PPO.GAMMA, cfg.PPO.GAE_LAMBDA
        # val: (T+1, P, 1), self.val: (T, P, 1) next_value: (P, 1)
        val = torch.cat((self.val.squeeze(-1), next_value.t())).unsqueeze(2)
        gae = 0
        for step in reversed(range(cfg.PPO.TIMESTEPS)):
            delta = (
                self.rew[step]
                + gamma * val[step + 1] * self.masks[step]
                - val[step]
            ) * self.timeout[step]
            gae = delta + gamma * gae_lambda * self.masks[step] * gae
            self.ret[step] = gae + val[step]

    def get_sampler(self, adv):
        dset_size = cfg.PPO.TIMESTEPS * cfg.PPO.NUM_ENVS

        assert dset_size >= cfg.PPO.BATCH_SIZE

        sampler = BatchSampler(
            SubsetRandomSampler(range(dset_size)),
            cfg.PPO.BATCH_SIZE,
            drop_last=True,
        )

        for idxs in sampler:
            batch = {}
            batch["ret"] = self.ret.view(-1, 1)[idxs]

            if isinstance(self.obs, dict):
                batch["obs"] = {}
                for ot, ov in self.obs.items():
                    batch["obs"][ot] = ov.view(-1, *ov.size()[2:])[idxs]
            else:
                batch["obs"] = self.obs.view(-1, *self.obs.size()[2:])[idxs]

            batch["val"] = self.val.view(-1, 1)[idxs]
            batch["act"] = self.act.view(-1, self.act.size(-1))[idxs]
            batch["adv"] = adv.view(-1, 1)[idxs]
            batch["logp_old"] = self.logp.view(-1, 1)[idxs]
            batch["dropout_mask_v"] = self.dropout_mask_v.view(-1, 12, 128)[idxs]
            batch["dropout_mask_mu"] = self.dropout_mask_mu.view(-1, 12, 128)[idxs]
            batch["unimal_ids"] = self.unimal_ids.view(-1)[idxs]
            yield batch


class ChunkedEpisodicBuffer(object):
    def __init__(self, obs_space, act_shape):
        """
        Episodic rollout buffer that is (R2D2-style) chunked for training

        Note that: After rollout for cfg.PPO.TIMESTEPS, the environments are not reset.
        The first R steps contain the remainder of the episodes that started in the previous rollout,
        followed by cfg.PPO.TIMESTEPS new steps from the current rollout
        """
        self.R = cfg.MODEL.RNN.CHUNK_SIZE - 1
        self.T = self.R + cfg.PPO.TIMESTEPS
        self.N = cfg.PPO.NUM_ENVS

        if isinstance(obs_space, gym.spaces.Dict):
            self.obs = {k: torch.empty((self.T, self.N, *space.shape), dtype=torch.float32) for k, space in obs_space.spaces.items()}
        else:
            self.obs = torch.empty((self.T, self.N, *obs_space.shape), dtype=torch.float32)

        self.act = torch.empty((self.T, self.N, *act_shape))
        self.prev_act = torch.empty((self.T, self.N, *act_shape))
        self.rew = torch.empty((self.T, self.N, 1))
        self.val = torch.empty((self.T, self.N, 1))
        self.ret = torch.empty((self.T, self.N, 1))
        self.adv = torch.empty((self.T, self.N, 1))
        self.logp = torch.empty((self.T, self.N, 1))
        self.masks = torch.empty((self.T, self.N, 1))
        self.timeout = torch.empty((self.T, self.N, 1))
        self.dropout_mask_v = torch.empty((self.T, self.N, 128))
        self.dropout_mask_mu = torch.empty((self.T, self.N, 128))
        self.unimal_ids = torch.empty((self.T, self.N))
        
        # Dict for every env
        if cfg.MODEL.RNN.TYPE == 'LSTM':
            self.hidden_states = [
                {"v_h_states": [], "v_c_states": [], "mu_h_states": [], "mu_c_states": []} for _ in range (self.N)
            ]
        elif cfg.MODEL.RNN.TYPE == 'GRU':
            self.hidden_states = [
                {"v_h_states": [], "mu_h_states": []} for _ in range (self.N)
            ]
        self.chunked_buffer = None
        
        self.episode_pos = np.zeros(cfg.PPO.NUM_ENVS, dtype=np.int32)
        self.step = 0
    
    def to(self, device):
        if isinstance(self.obs, dict):
            for obs_type, obs_space in self.obs.items():
                self.obs[obs_type] = self.obs[obs_type].to(device)
        else:
            self.obs = self.obs.to(device)
        self.act = self.act.to(device)
        self.prev_act = self.prev_act.to(device)
        self.val = self.val.to(device)
        self.rew = self.rew.to(device)
        self.ret = self.ret.to(device)
        self.logp = self.logp.to(device)
        self.masks = self.masks.to(device)
        self.timeout = self.timeout.to(device)
        self.dropout_mask_v = self.dropout_mask_v.to(device)
        self.dropout_mask_mu = self.dropout_mask_mu.to(device)
        self.unimal_ids = self.unimal_ids.to(device)

    def reset(self):
        """
        Reset the buffer.
        Ongoing episodes (from previous rollout) are not reset and will be completed in the current rollout.
        The 'remainder' steps (at least BURN_IN steps, unless the episode started later), are moved to the front of the buffer,
        together with the stored RNN states.
        This remainder is only used for burn-in; loss is only calculated on new transitions.
        """
        self.chunked_buffer = None
        obs = list(self.obs.values()) if isinstance(self.obs, dict) else [self.obs]
        # Move remainder to front
        for x in obs + [self.act, self.prev_act, self.rew, self.val, self.ret, self.logp, self.masks, self.timeout,
                        self.dropout_mask_v, self.dropout_mask_mu, self.unimal_ids]:
            x[:self.R] = x[-self.R:]
        stride = cfg.MODEL.RNN.CHUNK_SIZE - cfg.MODEL.RNN.BURN_IN
        # Indices where chunks start per environment
        self.start_idx = []
        for env_id in range(self.N):
            # episode_pos is not reset between rollouts, so chunks keep starting every stride steps of an episode
            pos = int(self.episode_pos[env_id])
            # Calculate how many steps need to be 'carried over' to get complete chunk,
            # which is all steps since last chunk start or the one before that
            # in case the current chunk is still in burn-in
            rem = pos - max(0, (pos - cfg.MODEL.RNN.BURN_IN) // stride) * stride
            # Set episode start index accordingly
            self.start_idx.append([self.R - rem])
            # How many hidden states to keep
            n_keep = (rem + stride - 1) // stride
            for key, states in self.hidden_states[env_id].items():
                self.hidden_states[env_id][key] = states[len(states) - n_keep:]
        self.step = self.R
    
    def insert(self, obs, act, prev_act, logp, val, rew, masks, timeouts, dropout_mask_v, dropout_mask_mu, unimal_ids, rnn_states=None):
        '''
        Insert transitions into current episodes (for all enviroments).
        Store RNN states if given (only given at the start of a new chunk)
        '''
        if isinstance(obs, dict):
            for obs_type, obs_val in obs.items():
                self.obs[obs_type][self.step] = obs_val
        else:
            self.obs[self.step] = obs
        self.act[self.step] = act
        self.prev_act[self.step] = prev_act
        self.val[self.step] = val
        self.rew[self.step] = rew
        self.logp[self.step] = logp
        self.masks[self.step] = masks
        self.timeout[self.step] = timeouts
        self.dropout_mask_v[self.step] = dropout_mask_v
        self.dropout_mask_mu[self.step] = dropout_mask_mu
        self.unimal_ids[self.step] = torch.LongTensor(unimal_ids)

        self.step += 1
        
        # Must do per environment because of mis-aligned chunks resulting from varying episode lengths
        for env_id in range(cfg.PPO.NUM_ENVS):
            if cfg.MODEL.RNN.STORE_HIDDEN and rnn_states[env_id] is not None:
                if cfg.MODEL.RNN.TYPE == 'LSTM':
                    self.hidden_states[env_id]["v_h_states"].append(rnn_states[env_id]["v_net"][0])
                    self.hidden_states[env_id]["v_c_states"].append(rnn_states[env_id]["v_net"][1])
                    self.hidden_states[env_id]["mu_h_states"].append(rnn_states[env_id]["mu_net"][0])
                    self.hidden_states[env_id]["mu_c_states"].append(rnn_states[env_id]["mu_net"][1])
                elif cfg.MODEL.RNN.TYPE == 'GRU':
                    self.hidden_states[env_id]["v_h_states"].append(rnn_states[env_id]["v_net"])
                    self.hidden_states[env_id]["mu_h_states"].append(rnn_states[env_id]["mu_net"])
            
            self.episode_pos[env_id] += 1
            
            # Episode termination -> self.step will be first time step of new episode and we reset current epi pos (for hidden states)
            if masks[env_id].item() == 0.0:
                self.start_idx[env_id].append(self.step)
                self.episode_pos[env_id] = 0

    def pad_chunk(self, current_chunk_size, obs, act, prev_act, val, rew, ret, adv, logp, dropout_mask_v, dropout_mask_mu, unimal_ids):
        '''
        Pad chunks to size cfg.MODEL.RNN.CHUNK_SIZE
        '''        
        if isinstance(self.obs, dict):
            chunk_obs = {}
            for obs_type in obs.keys():
                chunk_obs[obs_type] = torch.zeros(cfg.MODEL.RNN.CHUNK_SIZE, *obs[obs_type].shape[1:], device=obs[obs_type].device, dtype=obs[obs_type].dtype)
                chunk_obs[obs_type][:current_chunk_size] = obs[obs_type]
        else:
            chunk_obs = torch.zeros(cfg.MODEL.RNN.CHUNK_SIZE, *obs.shape[1:], device=self.act.device, dtype=self.act.dtype)
            chunk_obs[:current_chunk_size] = obs
        chunk_act = torch.zeros(cfg.MODEL.RNN.CHUNK_SIZE, *act.shape[1:], device=act.device, dtype=act.dtype)
        chunk_prev_act = torch.zeros(cfg.MODEL.RNN.CHUNK_SIZE, *prev_act.shape[1:], device=prev_act.device, dtype=prev_act.dtype)
        chunk_val = torch.zeros(cfg.MODEL.RNN.CHUNK_SIZE, *val.shape[1:], device=val.device, dtype=val.dtype)
        chunk_rew = torch.zeros(cfg.MODEL.RNN.CHUNK_SIZE, *rew.shape[1:], device=rew.device, dtype=rew.dtype)
        chunk_ret = torch.zeros(cfg.MODEL.RNN.CHUNK_SIZE, *ret.shape[1:], device=ret.device, dtype=ret.dtype)
        chunk_adv = torch.zeros(cfg.MODEL.RNN.CHUNK_SIZE, *adv.shape[1:], device=adv.device, dtype=adv.dtype)
        chunk_logp = torch.zeros(cfg.MODEL.RNN.CHUNK_SIZE, *logp.shape[1:], device=logp.device, dtype=logp.dtype)
        chunk_dropout_mask_v = torch.zeros(cfg.MODEL.RNN.CHUNK_SIZE, *dropout_mask_v.shape[1:], device=dropout_mask_v.device, dtype=dropout_mask_v.dtype)
        chunk_dropout_mask_mu = torch.zeros(cfg.MODEL.RNN.CHUNK_SIZE, *dropout_mask_mu.shape[1:], device=dropout_mask_mu.device, dtype=dropout_mask_mu.dtype)
        chunk_unimal_ids = torch.zeros(cfg.MODEL.RNN.CHUNK_SIZE, *unimal_ids.shape[1:], device=unimal_ids.device, dtype=unimal_ids.dtype)
        
        chunk_act[:current_chunk_size] = act
        chunk_prev_act[:current_chunk_size] = prev_act
        chunk_val[:current_chunk_size] = val
        chunk_rew[:current_chunk_size] = rew
        chunk_ret[:current_chunk_size] = ret
        chunk_adv[:current_chunk_size] = adv
        chunk_logp[:current_chunk_size] = logp
        chunk_dropout_mask_v[:current_chunk_size] = dropout_mask_v
        chunk_dropout_mask_mu[:current_chunk_size] = dropout_mask_mu
        chunk_unimal_ids[:current_chunk_size] = unimal_ids
        
        return chunk_obs, chunk_act, chunk_prev_act, chunk_val, chunk_rew, chunk_ret, chunk_adv, chunk_logp, chunk_dropout_mask_v, chunk_dropout_mask_mu, chunk_unimal_ids

    def make_chunks(self, env_id, starts, hidden_states):
        '''
        Loop through all transitions from environment env_id to create chunks (with overlapping burn-in period of size cfg.MODEL.RNN.BURN_IN)
        starts: list of episode start indices (sorted), e.g. [0, 50, 200, 560, ...]
        hidden_states: stored RNN states for start of each chunk
        '''
        stride = cfg.MODEL.RNN.CHUNK_SIZE - cfg.MODEL.RNN.BURN_IN
        h_state_idx = -1
        
        chunks = {
            "obs": [],
            "act": [],
            "prev_act": [],
            "val": [],
            "rew": [],
            "ret": [],
            "adv": [],
            "logp": [],
            "dropout_mask_v": [],
            "dropout_mask_mu": [],
            "unimal_ids": [],
            "loss_padding": [],
        }
        if cfg.MODEL.RNN.STORE_HIDDEN:
            if cfg.MODEL.RNN.TYPE == 'LSTM':
                chunks.update(
                    {
                        "v_h_states": [],
                        "v_c_states": [],
                        "mu_h_states": [],
                        "mu_c_states": [],
                    }
                )
            elif cfg.MODEL.RNN.TYPE == 'GRU':
                chunks.update(
                    {
                        "v_h_states": [],
                        "mu_h_states": [],
                    }
                )
        
        for i, start in enumerate(starts):
            # End of current episode is start of next episode
            end_episode = starts[i+1] if i+1 < len(starts) else self.T
            t = start
            
            # Chunks after the first one must be larger than burn_in period (otherwise we don't update anyway)
            while t < end_episode:
                # Go to next stored hidden state (start at -1)
                h_state_idx += 1
                if t != start and t+cfg.MODEL.RNN.BURN_IN >= end_episode:
                    # The chunk is too small for an update
                    break
                
                current_chunk_size = min(cfg.MODEL.RNN.CHUNK_SIZE, end_episode-t)

                # Get data for current chunk
                if isinstance(self.obs, dict):
                    obs = {}
                    for obs_type in self.obs.keys():
                        obs[obs_type] = self.obs[obs_type][t:t+current_chunk_size,env_id]
                else:
                    obs = self.obs[t:t+current_chunk_size,env_id]
                act = self.act[t:t+current_chunk_size,env_id]
                prev_act = self.prev_act[t:t+current_chunk_size,env_id]
                val = self.val[t:t+current_chunk_size,env_id]
                rew = self.rew[t:t+current_chunk_size,env_id]
                ret = self.ret[t:t+current_chunk_size,env_id]
                adv = self.adv[t:t+current_chunk_size,env_id]
                logp = self.logp[t:t+current_chunk_size,env_id]
                dropout_mask_v = self.dropout_mask_v[t:t+current_chunk_size,env_id]
                dropout_mask_mu = self.dropout_mask_mu[t:t+current_chunk_size,env_id]
                unimal_ids = self.unimal_ids[t:t+current_chunk_size,env_id]

                # Pad if chunk is smaller than chunk size (e.g., end of episode or short episodes)
                if current_chunk_size < cfg.MODEL.RNN.CHUNK_SIZE:
                    obs, act, prev_act, val, rew, ret, adv, logp, \
                    dropout_mask_v, dropout_mask_mu, unimal_ids = \
                    self.pad_chunk(current_chunk_size, obs, act, prev_act, val, rew, ret, adv, logp, dropout_mask_v, dropout_mask_mu, unimal_ids)
                
                # Boolean to flag which transitions to consider for loss
                loss_padding = torch.zeros((cfg.MODEL.RNN.CHUNK_SIZE, 1), device=cfg.DEVICE, dtype=torch.int)
                if t == start:
                    # Episode start (or rollout boundary-crossing episode): don't multiply loss by 0
                    loss_padding[0:current_chunk_size] = 1
                else:
                    # Only consider losses from burn_in to end of chunk
                    loss_padding[cfg.MODEL.RNN.BURN_IN:current_chunk_size] = 1
                # Remainder of the previous rollout (already trained on) is only used for burn-in
                loss_padding[:max(self.R - t, 0)] = 0
                
                # Append all tensors of chunk to storage
                chunks["obs"].append(obs)
                chunks["act"].append(act)
                chunks["prev_act"].append(prev_act)
                chunks["val"].append(val)
                chunks["rew"].append(rew)
                chunks["ret"].append(ret)
                chunks["adv"].append(adv)
                chunks["logp"].append(logp)
                chunks["dropout_mask_v"].append(dropout_mask_v)
                chunks["dropout_mask_mu"].append(dropout_mask_mu)
                chunks["unimal_ids"].append(unimal_ids)
                chunks["loss_padding"].append(loss_padding)
                if cfg.MODEL.RNN.STORE_HIDDEN:
                    if cfg.MODEL.RNN.TYPE == "LSTM":
                        chunks["v_h_states"].append(hidden_states["v_h_states"][h_state_idx])
                        chunks["v_c_states"].append(hidden_states["v_c_states"][h_state_idx])
                        chunks["mu_h_states"].append(hidden_states["mu_h_states"][h_state_idx])
                        chunks["mu_c_states"].append(hidden_states["mu_c_states"][h_state_idx])
                    else:
                        chunks["v_h_states"].append(hidden_states["v_h_states"][h_state_idx])
                        chunks["mu_h_states"].append(hidden_states["mu_h_states"][h_state_idx])
                
                # Add chunk_size - burn_in to t for current episode chunking
                t += stride
        return chunks

    def chunk_buffer(self, adv):
        '''
        Create chunks of equal sizes from episodes in buffer.
        Done for all self.N environments separately, because of varying episodes lengths.
        '''        
        self.adv = adv
        
        chunk_lists = defaultdict(list)

        for n in range(self.N):
            env_chunks = self.make_chunks(n, self.start_idx[n], self.hidden_states[n])
            for key, value in env_chunks.items():
                chunk_lists[key].extend(value)
        
        # Dictionary containing for every key (num_chunks, chunk_size, ...)
        self.chunked_buffer = {}
        # Observations (can be dict)
        if isinstance(self.obs, dict):
            self.chunked_buffer["obs"] = {}
            for obs_key in self.obs.keys():
                self.chunked_buffer["obs"][obs_key] = torch.stack([x[obs_key] for x in chunk_lists["obs"]], dim=0)
        else:
            self.chunked_buffer["obs"] = torch.stack(chunk_lists["obs"], dim=0)
        # Everything else
        for key in chunk_lists.keys():
            if key == "obs":
                continue
            self.chunked_buffer[key] = torch.stack(chunk_lists[key], dim=0)

    def compute_returns(self, next_value):
        """
        We use ret as approximate gt for value function for training. When step
        is terminal state we need to handle two cases:
        1. Agent Died: timeout[step] = 1 and mask[step] = 0. This ensures
           gae is reset to 0 and self.ret[step] = 0.
        2. Agent Alive but done true due to timeout: timeout[step] = 0
           mask[step] = 0. This ensures gae = 0 and self.ret[step] = val[step].
        """
        gamma, gae_lambda = cfg.PPO.GAMMA, cfg.PPO.GAE_LAMBDA
        # val: (T+1, P, 1), self.val: (T, P, 1) next_value: (P, 1)
        val = torch.cat((self.val.squeeze(-1), next_value.t())).unsqueeze(2)
        gae = 0
        for step in reversed(range(self.R, self.T)):
            delta = (
                self.rew[step]
                + gamma * val[step + 1] * self.masks[step]
                - val[step]
            ) * self.timeout[step]
            gae = delta + gamma * gae_lambda * self.masks[step] * gae
            self.ret[step] = gae + val[step]
       
    def get_sampler(self):
        dset_size = cfg.PPO.TIMESTEPS * cfg.PPO.NUM_ENVS

        assert dset_size >= cfg.PPO.BATCH_SIZE
        
        n_chunks = self.chunked_buffer["act"].shape[0]
        # print(n_chunks)
        
        # Sample chunks (instead of single transitions)
        sample_ratio = cfg.PPO.BATCH_SIZE / (cfg.PPO.NUM_ENVS * cfg.PPO.TIMESTEPS)
        n_chunks_per_batch = int(n_chunks * sample_ratio)
        sampler = BatchSampler(
            SubsetRandomSampler(range(n_chunks)),
            n_chunks_per_batch,
            drop_last=True,
        )
        
        for idxs in sampler:
            batch = {}
            if isinstance(self.chunked_buffer["obs"], dict):
                batch["obs"] = {k: v[idxs] for k, v in self.chunked_buffer["obs"].items()}
            else:
                batch["obs"] = self.chunked_buffer["obs"][idxs]
            batch["act"] = self.chunked_buffer["act"][idxs]
            batch["prev_act"] = self.chunked_buffer["prev_act"][idxs]
            batch["val"] = self.chunked_buffer["val"][idxs]
            batch["ret"] = self.chunked_buffer["ret"][idxs]
            batch["adv"] = self.chunked_buffer["adv"][idxs]
            batch["logp_old"] = self.chunked_buffer["logp"][idxs]
            batch["dropout_mask_v"] = self.chunked_buffer["dropout_mask_v"][idxs]
            batch["dropout_mask_mu"] = self.chunked_buffer["dropout_mask_mu"][idxs]
            batch["unimal_ids"] = self.chunked_buffer["unimal_ids"][idxs]
            batch["loss_padding"] = self.chunked_buffer["loss_padding"][idxs]

            if cfg.MODEL.RNN.STORE_HIDDEN:
                layers, limbs, h = self.chunked_buffer["v_h_states"].shape[1:]
                if cfg.MODEL.RNN.TYPE == "LSTM":
                    v_h = self.chunked_buffer["v_h_states"][idxs]
                    v_c = self.chunked_buffer["v_c_states"][idxs]
                    mu_h = self.chunked_buffer["mu_h_states"][idxs]
                    mu_c = self.chunked_buffer["mu_c_states"][idxs]
                    batch["rnn_states"] = [
                        (
                            v_h.permute(1,2,0,3).reshape(layers, limbs * len(idxs), h),
                            v_c.permute(1,2,0,3).reshape(layers, limbs * len(idxs), h),
                        ),
                        (
                            mu_h.permute(1,2,0,3).reshape(layers, limbs * len(idxs), h),
                            mu_c.permute(1,2,0,3).reshape( layers, limbs * len(idxs), h),
                        ),
                    ]
                else:
                    v_h = self.chunked_buffer["v_h_states"][idxs]
                    mu_h = self.chunked_buffer["mu_h_states"][idxs]
                    batch["rnn_states"] = [
                        v_h.permute(1,2,0,3).reshape(layers, limbs * len(idxs), h),
                        mu_h.permute(1,2,0,3).reshape(layers, limbs * len(idxs), h),
                    ]
            yield batch
