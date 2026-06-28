import os
import copy
import datetime
import numpy as np
import torch
import gymnasium as gym
import gym_satellite_ca
import my_sat_env as environment

import utils

from PPO import PPO
from REINFORCE import REINFORCE
import networks as net


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def Test(RL, env, steps=10_000):

    state, _ = env.reset()

    total_reward = 0.0
    attempts = 0

    rew_list = [(0, 0)]

    for i in range(steps):

        action = RL.act(state)

        next_state, reward, terminated, truncated, _ = env.step(action)

        total_reward += reward

        state = next_state

        if terminated or truncated:

            attempts += 1

            rew_list.append((total_reward - np.sum([r[0] for r in rew_list]),i + 1 - np.sum([r[1] for r in rew_list]) ))
            state, _ = env.reset()

        if np.mod(i, 1000) == 0:
            print('#', end='', flush=True)

    print(f"\nMean reward: {total_reward / max(attempts,1)}")

    return total_reward, attempts, steps, rew_list[1:]


def main(render=False, train=True, disturbances = False, plot = False, test=False, alg = 'PPO', model_to_load = ''):

    MODEL_NAME = f"{alg}_agent_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')[:-3]}"
    
    randomize_episode = False   # to randomize the full initial satellite keplerian state
    randomize_target = False    # to randomize the target region 
    randomize_tran = True      # to randomize the initial true anomaly of the satellite, while keeping the rest of the keplerian state fixed
    CURRICULUM_LEARNING = True     # to use curriculum learning, where the agent is first trained on easier scenarios 
    
    # hyperparameters

    NUM_EPISODES = 1 # 51
    MAX_EPISODES_ROLLOUT = 5# 5 for PPO, 4 for REINFORCE
    MAX_STEPS_ROLLOUT = 1151* MAX_EPISODES_ROLLOUT #  originally 1152 , 8 days with 10 min step duration 
    
    GAMMA = 0.99
    HIDDEN_LAYER_1 = 256
    HIDDEN_LAYER_2 = 128
    
    
    # PPO
    MINI_BATCH = 512   # originally 128, suggested 512, 10 epoches, 11251 *4 max steps rollout
    EPOCHES = 7        # 7 for PPO
    LR = 1e-4
    #LR = 0.0
    GAE_LAMBDA = 0.97
    CLIP_EPS = 0.2
    ENTROPY_WEIGHT = 0.015
    
    # REINFORCE
    GRADIENT_CLIP = 1.0
    
    
    # setup

    reset_options = {"propagator": "numerical", "generate_sat": randomize_episode, "random_target": randomize_target, "random_tran": randomize_tran}

    BASE = os.path.dirname(os.path.abspath(__file__))

    DATA_PATH = os.path.join(BASE, "data")
    MODELS_PATH = os.path.join(BASE, "models")
    ALG_MODELS_PATH = os.path.join(MODELS_PATH, model_to_load if model_to_load != '' else MODEL_NAME)

    if model_to_load == '':
        os.makedirs(MODELS_PATH, exist_ok=True)
        os.makedirs(ALG_MODELS_PATH, exist_ok=True)

    sat_data_config = os.path.join(DATA_PATH, "default_sat_data_config.json")
    init_sat = utils.get_sat_data_env(sat_data_config, random_tran=randomize_tran)

    # init env
    
    env = environment.CollisionAvoidanceEnv(satellite=init_sat, print_flag = False, alg = alg, norm_obs = True, reset_options = reset_options, curriculum_learning = CURRICULUM_LEARNING, use_perturbations = disturbances, render = render)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    # init agents

    network = getattr(net, f"NN_{alg}")
    agent = network(n_inputs=obs_dim, n_outputs=act_dim, hidden_dim_1=HIDDEN_LAYER_1, hidden_dim_2=HIDDEN_LAYER_2).to(device)

    if alg == 'PPO':
        
        alg_train = PPO(net=agent, env=env, print_flag=False, lr=LR, gamma=GAMMA, lambda_=GAE_LAMBDA, clip =CLIP_EPS, entropy_weight = ENTROPY_WEIGHT, device= device, plot_flag = plot, name=os.path.join(ALG_MODELS_PATH, MODEL_NAME) if model_to_load == '' else ALG_MODELS_PATH)
        
    if alg == 'REINFORCE':
        
        alg_train = REINFORCE(net=agent, env=env, print_flag=False, lr=LR, gamma=GAMMA, entropy_weight = ENTROPY_WEIGHT, gradient_clip = GRADIENT_CLIP, device= device,plot_flag = plot, name=os.path.join(ALG_MODELS_PATH, MODEL_NAME) if model_to_load == '' else ALG_MODELS_PATH)
        
        
    # training
    
    if train:

        print(f" Started {alg} training")
        continue_prev_train = False
        if model_to_load != '':
            continue_prev_train = True

        try:
            
            if alg =="PPO":
                alg_train.train(episodes=NUM_EPISODES, mini_batch=MINI_BATCH, max_steps_rollouts=MAX_STEPS_ROLLOUT, epoch = EPOCHES, continue_prev_train=continue_prev_train)

            if alg =="REINFORCE":
                alg_train.train(episodes=NUM_EPISODES, max_steps_rollouts=MAX_STEPS_ROLLOUT, continue_prev_train=continue_prev_train)
                
        except KeyboardInterrupt:
            
            try:
                alg_train.save()
            except Exception as e:
                print("SAVE ERROR:", e)

            raise
                


    if test:

        print(f" Started {alg} testing")
        alg_train.load()
        rew, attempts, steps, rew_list = Test(RL=alg_train,env=env,steps=5000)
        print("Test completed")
    
    env.close()
    return


if __name__ == '__main__':

    #model_to_load= 'PPO_agent_2026-06-05_21-28/PPO_agent_2026-06-05_21-28'
    #model_to_load= 'PPO_agent_2026-06-06_02-51/PPO_agent_2026-06-06_02-51'
    #model_to_load = 'PPO_agent_2026-06-07_19-45/PPO_agent_2026-06-07_19-45'
   # model_to_load = 'PPO_agent_2026-06-08_18-48/PPO_agent_2026-06-08_18-48'  #BEST PPO MODEL (OLD LEVELLING SYSTEM)
   #model_to_load = 'PPO_agent_2026-06-13_09-40/PPO_agent_2026-06-13_09-40'  # BEST PPO MODEL 2 (OLD LEVELLING SYSTEM)
   #model_to_load = 'PPO_agent_2026-06-15_12-17/PPO_agent_2026-06-15_12-17' # BEST PPO MODEL 3 + DRAG (OLD LEVELLING SYSTEM)
    #model_to_load = 'PPO_agent_2026-06-16_15-41/PPO_agent_2026-06-16_15-41' # BEST PPO MODEL 3 + DRAG + SRP (OLD LEVELLING SYSTEM)
  #  model_to_load = 'PPO_agent_2026-06-16_16-21/PPO_agent_2026-06-16_16-21' # BEST PPO MODEL 3 + DRAG + SRP + SUN (NEW LEVELLING SYSTEM)
  #  model_to_load = 'PPO_agent_2026-06-17_15-49/PPO_agent_2026-06-17_15-49' # BEST PPO MODEL 3 + DRAG + SRP + SUN + MOON
    #model_to_load = 'REINFORCE_agent_2026-06-09_21-50/REINFORCE_agent_2026-06-09_21-50'
   # model_to_load = 'REINFORCE_agent_2026-06-10_21-01/REINFORCE_agent_2026-06-10_21-01'
   
    alg = 'PPO'
    model_to_load = 'PPO_agent_2026-06-27_11-08/PPO_agent_2026-06-27_11-08'
    main(render=False, train=True, disturbances = True, plot = True, test = False,alg = alg, model_to_load = model_to_load)