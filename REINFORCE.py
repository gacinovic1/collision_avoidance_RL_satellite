import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Beta, Normal
import plot


class REINFORCE():

    distribution: str = "Beta"

    def __init__(   self,
                    net: nn.Module,
                    env: gym.Env,
                    lr: float = 1e-3,
                    gamma: float = 0.99,
                    entropy_weight = 0.001,
                    gradient_clip = 1.0,
                    print_flag: bool = False,
                    save_interval: int = 20,
                    device=torch.device("cpu"),
                    plot_flag = False,
                    name="model") -> None:

        self.NN = net
        self.env = env
        self.lr = lr
        self.gamma = gamma
        self.entropy_weight = entropy_weight
        self.gradient_clip = gradient_clip
        self.device = device
        self.best_reward = -np.inf

        self.save_interval = save_interval
        self.model_name = name
        self.print_flag = print_flag
        self.plot_results = plot_flag
        
        self.NN.to(self.device)
        
    def mini_batch_manager(self,states,actions,returns, mini_batch=64):

        perm = np.random.permutation(len(returns))

        states  = [states[i] for i in perm]
        actions = [actions[i] for i in perm]
        returns = [returns[i] for i in perm]

        returns = torch.tensor(returns,dtype=torch.float32,device=self.device).reshape(-1,1)

        if len(returns) > 1:

            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        indices = [i for i in range(0, len(returns), mini_batch)]

        for index in indices:

            slicer = slice(index, index + mini_batch)

            yield (torch.cat(states[slicer],dim=0).to(self.device),torch.cat(actions[slicer],dim=0).to(self.device), returns[slicer])


    def _get_dist(self, par1, par2):

        if self.distribution == "Beta":
            return Beta(par1, par2)
        elif self.distribution == "Normal":
            return Normal(par1, par2)

    # method for running the evironment using state already converted in tensor
    def act(self, state):

        alpha, beta = self.NN.forward(state)
        dist = self._get_dist(alpha, beta)
        action = dist.sample()

        return action

    def compute_returns(self, rewards):

        G = 0
        returns = []

        for r in reversed(rewards):

            G = r + self.gamma * G
            returns.insert(0, G)

        return returns


    def rollOut(self, max_steps=1000):

        states = []
        actions = []
        rewards = []
        local_rewards = []
        dones = []
        returns = []
        
        s, _ = self.env.reset()
        steps = 0
        tranches = 0

        while steps < max_steps:

            with torch.no_grad():
                
                alpha, beta = self.NN(s.to(self.device))
                dist = self._get_dist(alpha,beta)
                action = dist.sample()

            states.append(s)
            actions.append(action)

            s, reward, terminated, truncated, _ = self.env.step(action)

            done = terminated or truncated

            rewards.append(reward)
            local_rewards.append(reward)
            dones.append(done)

            if done:
                
                keys = self.env.reward_contrib_ret_components[0].keys()
                totals = {k: sum(d[k] for d in self.env.reward_contrib_ret_components) for k in keys}
                steps_done = len(local_rewards)
                
                episode_summary = (
                    f"Steps: {steps_done} | "
                    f"StepsInsideTargetRegion: {self.env.steps_in_the_target_region} | "
                    f"CollisionAvoided={self.env._collision_avoided} | "
                    f"TargetOrbit={self.env._returned_to_target_orbit} | "
                    f"OutOfBounds={self.env._drifted_out_of_bounds} | "
                    f"FuelUsed={ self.env._fuel_used_perc:+.10f}% |\n "
                    f"CA_Rew={sum(self.env.reward_contrib_ca):+.3f} | "
                    f"RET_Rew={sum(self.env.reward_contrib_ret):+.3f} | "
                    f"FUEL_Rew={sum(self.env.reward_contrib_fuel):+.3f} | "
                    f"LEO_Rew={sum(self.env.reward_contrib_orbital):+.3f} |" 
                    f"FinalDist={self.env.final_distance:.3f} m | \n "
                    f"FinalDistSma={self.env.final_distance_from_target['sma']:.3f} m |"
                    f"FinalDistEcc={self.env.final_distance_from_target['ecc']:.3f}e-06 |"
                    f"FinalDistInc={self.env.final_distance_from_target['inc']:.3f}e-05 rad |"
                    f"FinalDistArgp={self.env.final_distance_from_target['argp']:.3f}e-05 rad |"
                    f"FinalDistRaan={self.env.final_distance_from_target['raan']:.3f}e-05 rad \n|"
                    f"TotalRewardSma={totals['sma']:.3f} | "
                    f"TotalRewardEcc={totals['ecc']:.10f} | "
                    f"TotalRewardInc={totals['inc']:.3f} | "
                    f"TotalRewardArgp={totals['argp']:.10f} | "
                    f"TotalRewardRaan={totals['raan']:.3f} |\n "
                    f"CurriculumLevel={self.env.current_level} | "
                    f"CurriculumExp={self.env.current_exp}/{self.env.levelling_system['exp_to_new_level']} | "
                    f"CurriculumLevelPert={self.env.current_level_perturbations} | "
                    f"CurriculumExpPert={self.env.current_exp_perturbations}/{self.env.levelling_system_perturbations['exp_to_new_level']} | ")

                print(episode_summary)
                tranches += 1
                print(f" | tranches: {tranches} | total reward: {sum(local_rewards)}")
                
                if self.env.truncated and self.plot_results:
                    
                    plot_dir = plot.create_plots_directory(model_name=self.model_name)
                    final_info = self.env.get_final_info()
                    name = "REINFORCE_" + str(self.env.episode_idx)
                    plot.create_evaluation_plots(env = self.env, game_final_info = final_info, plots_path_dir = plot_dir, plot_prefix= name)
                    self.env.render()
            
                returns.extend(self.compute_returns(local_rewards))
                local_rewards = []
                s, _ = self.env.reset()

            steps += 1

        if len(local_rewards) > 0:

            returns.extend(self.compute_returns(local_rewards))

        return states,actions,rewards,dones,returns
        

    def REINFORCE_update(self,states,actions,returns, mini_batch=128):

        mean_loss = 0
        mean_entropy = 0

        iters = len(returns)//(mini_batch+1)+1
        
        self.optim.zero_grad()

        for state, action, return_ in self.mini_batch_manager(states, actions, returns, min(mini_batch, len(returns))):

            alpha, beta = self.NN.forward(state)
            dist = self._get_dist(alpha,beta)

            entropy = dist.entropy().mean()
            log_prob = dist.log_prob(action).sum(dim=1).reshape(-1,1)

            actor_loss = -(log_prob * return_).mean()
            loss = (actor_loss - self.entropy_weight * entropy)#/ iters

            mean_loss += actor_loss.detach()
            mean_entropy += entropy.detach()

            loss.backward()
        
        # only 1 update per roll-out, as in the original REINFORCE
       # torch.nn.utils.clip_grad_norm_(self.NN.parameters(), self.gradient_clip)
        self.optim.step()

        if self.print_flag : print(f"\t| Loss: {(mean_loss/iters):>10.3f}"f" | E: {(mean_entropy/iters):>10.3f}"f" | i = {iters} |")


    def train(self, episodes=1024, mini_batch=128, max_steps_rollouts=4096,continue_prev_train=False):

        if continue_prev_train:
            self.load()

        self.optim = torch.optim.Adam(self.NN.parameters(),lr=self.lr)

        for episode in range(episodes):

            states_t = []
            actions_t = []
            returns_t = []

            steps = 0

            print(f"[T]: Starting rollout "f"{episode+1}\n",end="")
            
            # roll-out
            while steps < max_steps_rollouts:

                states, actions, rewards, dones, returns = self.rollOut(max_steps_rollouts - steps)

                states_t.extend(states)
                actions_t.extend(actions)
                returns_t.extend(returns)

                steps += len(rewards)

            # weights update
            self.REINFORCE_update(states_t,actions_t,returns_t,mini_batch)

            if np.mod(episode,self.save_interval) == 0:

                self.save()


    def save(self):

        checkpoint = {'model_state_dict': self.NN.state_dict(), 'curriculum_level': self.env.current_level, 'curriculum_exp' : self.env.current_exp,  'episodes': self.env.episode_idx,'current_exp_perturbations' : self.env.current_exp_perturbations, 'current_level_perturbations' : self.env.current_level_perturbations}
        torch.save(checkpoint,self.model_name + ".pt")

        print("** [PROGRESS SAVED] **")


    def load(self, model_name=None):

        if model_name is None:

            model_name = (self.model_name + ".pt")

        checkpoint = torch.load(model_name, map_location=self.device,weights_only=False)
        
        self.NN.load_state_dict(checkpoint["model_state_dict"])
        self.env.current_level = checkpoint["curriculum_level"]
        self.env.current_exp = checkpoint["curriculum_exp"]
        self.env.episode_idx = checkpoint["episodes"]
        self.env.current_exp_perturbations =  checkpoint['current_exp_perturbations']
        self.env.current_level_perturbations = checkpoint['current_level_perturbations']

        print("** [LOADED OLD MODEL] **")

    def to(self, device):
        ret = super().to(device)
        ret.device = device
        return ret