import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Beta
import plot

class PPO():

    distribution : str = 'Beta'

    def __init__(self,
                 net            : nn.Module,
                 env            : gym.Env,
                 lr             : float = 1e-3,
                 gamma          : float = 0.99,
                 lambda_        : float = 0.95,
                 clip           : float = 0.2,
                 critic_weight  : float = 0.5,
                 entropy_weight : float = 0.01,
                 print_flag     : bool  = True,
                 save_interval  : int   = 5,
                 device=torch.device('cpu'),
                 plot_flag = False,
                 name = 'model') -> None:

        self.NN = net
        self.env = env
        self.lr = lr
        self.gamma = gamma
        self.lambda_ = lambda_
        self.clip_param = clip
        self.critic_weight = critic_weight
        self.entropy_weight = entropy_weight
        self.device = device
        self.best_reward = -np.inf

        self.save_interval = save_interval
        self.model_name = name

        self.print_flag = print_flag
        self.plot_results = plot_flag

        self.NN.to(self.device)

    def _get_dist(self, par1, par2) -> torch.distributions:
        if self.distribution == 'Beta':
            dist = Beta(par1, par2)
        return dist

    # method for run the evironment using state already converted in tensor
    def act(self, state) -> list[float]:
        alpha, beta, _ = self.NN.forward(state)
        dist = self._get_dist(alpha, beta)
        actions = dist.sample()

        return actions

    # method for comute the GAE
    def compute_gae(self, last_v, rewards, values, dones) -> tuple[list[float], list[float]]:

        gae = 0
        returns, advantages = [], []

        for t in reversed(range(len(rewards))): # compute in backward
            delta = rewards[t] + (1 - dones[t]) * self.gamma * last_v - values[t] # d = r + gamma * V[t+1] * !done - value
            gae = delta + (1 - dones[t]) * self.gamma * self.lambda_ * gae # gae = d + gamma*lambda* !done *gae
            last_v = values[t]
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t]) # return = gae + V

        return returns, advantages

    # method for perform the rollouts
    def rollOut(self, max_steps = 1000) -> tuple[list, list, list, list, list, list, list]:
        states, actions, rewards, values, log_probs, dones = [], [], [], [], [], []

        done = False
        s, _ = self.env.reset()
        steps = 0
        terminated = False

        while steps < max_steps: # perform iterations on the environemnt

            # get the output of the actor/critic and generate the distribution
            alpha, beta, V = self.NN.forward(s.to(self.device))
            dist = self._get_dist(alpha, beta)

            # compute the action and save it
            action = dist.sample()

            log_prob = dist.log_prob(action).sum()

            states.append(s)
            actions.append(action)
            log_probs.append(log_prob)
            values.append(V.detach())

            # take a step in the environment
            s, reward, terminated, truncated, _ = self.env.step(action)

            # save the terminations and the rewards
            done = terminated or truncated

            dones.append(done)
            rewards.append(reward)

            if(self.print_flag and np.mod(steps, 50) == 0):
                print("#", end='', flush=True)

            if done:
                if self.print_flag: print("/", end='', flush=True)
                #s, _ = self.env.reset()
                break

            steps += 1
        if terminated: next_v = 0
        else:
          _, _, next_v = self.NN.forward(s.to(self.device))
          next_v = next_v.detach()

        if self.print_flag:
            print(' @', end = '')
            print(f"\t reward: {np.sum(rewards)}")
        return next_v, states, actions, rewards, values, log_probs, dones, steps

    # method to extract mini bach from the all trajectory
    def mini_batch_manager(self, states, actions, log_probs, returns, advantages, mini_batch = 16):

        lens = len(advantages)
        iters = lens//(mini_batch+1) + 1

        perm = np.random.permutation(lens)

        states     = [states[i]     for i in perm]
        actions    = [actions[i]    for i in perm]
        log_probs  = [log_probs[i]  for i in perm]
        returns    = [returns[i]    for i in perm]
        advantages = [advantages[i] for i in perm]

        adv_norm = torch.stack(advantages, dim=0).reshape(-1,1)
        if lens > 1:
          adv_norm = (adv_norm - adv_norm.mean(dim=0)) / (adv_norm.std(dim=0) + 1e-8)

        indices = [i for i in range(0, lens, mini_batch)]

        for _ in range(iters):
            index = np.random.choice(indices)
            indices.remove(index)

            slicer = slice(index, index + mini_batch)
            yield torch.cat(states[slicer],  dim=0).to(self.device),\
                  torch.cat(actions[slicer], dim=0).to(self.device),\
                  torch.stack(log_probs[slicer],  dim=0).reshape(-1,1).to(self.device),\
                  torch.stack(returns[slicer],    dim=0).reshape(-1,1).to(self.device),\
                  adv_norm[slicer].to(self.device)

    # method for update the actor/critic using PPO loss
    def PPO_update(self, states, actions, log_probs, returns, advantages, epoch=10, mini_batch=64) -> None:

        for e in range(epoch): # for each iteration of update
            if self.print_flag: print(f"\tPPO iteration: {e+1}", end='')

            mean_actor_loss = 0
            mean_critic_loss = 0
            mean_entropy_loss = 0
            mean_loss = 0
            iters = len(returns)//(mini_batch+1)+1

            # for each mini bach
            for state,  action,  log_prob,  return_, advantage in self.mini_batch_manager(
                states, actions, log_probs, returns, advantages, min(mini_batch, len(returns))):

                # extract the new value and the new disribution from actor/critic
                alpha, beta, V = self.NN.forward(state)

                dist = self._get_dist(alpha, beta)
                entropy = torch.clamp(dist.entropy().mean(), -10_000, 10_000) # compute entropy

                # compute new log prob using old actions
                new_log_prob = dist.log_prob(action).sum(dim=1)

                # compute the ratio of the log prob
                ratio = torch.exp(new_log_prob.reshape(-1,1) - log_prob)

                # compute the two item for the minimum on the loss
                a_loss = ratio * advantage
                a_loss_clip = ratio.clamp(min = 1 - self.clip_param, max = 1 + self.clip_param) * advantage # clipped

                # compute losses
                actor_loss  = -torch.min(a_loss, a_loss_clip).mean()
                critic_loss = torch.clamp(F.mse_loss(V.squeeze(1), return_.squeeze(1)), -10_000, 10_000)
                loss = actor_loss + self.critic_weight * critic_loss - self.entropy_weight * entropy

                mean_loss += loss
                mean_actor_loss += actor_loss
                mean_critic_loss += critic_loss
                mean_entropy_loss += entropy

                # backpropagate
                self.optim.zero_grad()
                loss.backward()
                self.optim.step()

            if self.print_flag: print(f"\t| Loss: {(mean_loss/iters):>10.3f} | A: {(mean_actor_loss/iters):>10.3f} | C: {(mean_critic_loss/iters):>10.3f} | E: {(mean_entropy_loss/iters):>10.3f} | i = {iters} |")

    # method for train the agent
    def train(self, episodes = 1024, epoch = 10, mini_batch = 128, max_steps_rollouts = 1024, continue_prev_train = False, brake_after_done = False) -> None:
        
        rewards_ = []
        if(continue_prev_train):
            self.load()

        self.optim = torch.optim.Adam(self.NN.parameters(), lr = self.lr, maximize=False)
        
        label1 = "episode" if max_steps_rollouts <= 1150 else "rollout"
        label2 = "tranches" if max_steps_rollouts <= 1150 else "episode"

        # repeat for the number of episodes
        for episode in range(episodes):
            states_t, actions_t, log_probs_t, returns_t, advantages_t = [], [], [], [], []

            steps = 0
            tranchs = 0
            mean_rew = 0
            done = False
            print(f"[T]: Starting "+label1+f" {episode+1}: \n", end='')

            while steps < max_steps_rollouts:

              # perform the rollout
              with torch.no_grad():
                  next_v, states, actions, rewards, values, log_probs, dones, steps_done = self.rollOut(max_steps_rollouts - steps)

              # compute the gae and take the return, compute the advantage
              with torch.no_grad():
                  returns, advantages = self.compute_gae(next_v, rewards, values, dones)

              states_t.extend(states)
              actions_t.extend(actions)
              log_probs_t.extend(log_probs)
              returns_t.extend(returns)
              advantages_t.extend(advantages)
            
              local_reward = np.sum(rewards)
              mean_rew += local_reward
              steps += steps_done
              tranchs += 1
              done = True if dones[-1] else False
              if brake_after_done: break
            
              if done:
                
                keys = self.env.reward_contrib_ret_components[0].keys()
                totals = {k: sum(d[k] for d in self.env.reward_contrib_ret_components) for k in keys}

                episode_summary = (
                    f"Episode: {self.env.episode_idx} | "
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
                total_reward= sum(self.env.total_reward)
                print(f" | " + label2 + f": {tranchs} | total reward: {total_reward}\n")

                
                if total_reward > self.best_reward:
                    self.best_reward = total_reward
                    self.save()
                
            
                if self.plot_results and self.env.truncated:
                    
                    plot_dir = plot.create_plots_directory(model_name=self.model_name)
                    final_info = self.env.get_final_info()
                    name = "PPO_" + str(self.env.episode_idx)
                    plot.create_evaluation_plots(env = self.env, game_final_info = final_info, plots_path_dir = plot_dir, plot_prefix= name)
                    self.env.render()
            
            if self.print_flag: print(f"[T]: end roll-outs {episode} ")
            
            rewards_.append(mean_rew/tranchs)

            # starting the iteration of PPO
            if self.print_flag: print("[T]: starting PPO iterations")
            self.PPO_update(states_t, actions_t, log_probs_t, returns_t, advantages_t, epoch, mini_batch)
            if self.print_flag: print("[T]: end PPO iterations")

            
            if (np.mod(episode, self.save_interval) == 0):
                self.save()
            

        self.state_queue = []
        
        return rewards_


    def save(self) -> None:
        checkpoint = {'model_state_dict': self.NN.state_dict(), 'curriculum_level': self.env.current_level, 'curriculum_exp': self.env.current_exp, 'episodes' : self.env.episode_idx, 'current_exp_perturbations' : self.env.current_exp_perturbations, 'current_level_perturbations' : self.env.current_level_perturbations, 'perturbations' : self.env.perturbations}

        torch.save(checkpoint, self.model_name + '.pt')
        print("** [PROGRES SAVED] **")

    def load(self, model_name = None) -> None:
        if model_name == None:
            model_name = self.model_name + '.pt'

        checkpoint = torch.load(model_name, map_location=self.device, weights_only=False)

        self.NN.load_state_dict(checkpoint['model_state_dict'])
        
        self.env.current_level = checkpoint['curriculum_level']
        self.env.current_exp = checkpoint['curriculum_exp']
        self.env.episode_idx = checkpoint['episodes']
        self.env.current_exp_perturbations =  checkpoint['current_exp_perturbations']
        self.env.current_level_perturbations = checkpoint['current_level_perturbations']
        self.env.perturbations = checkpoint['perturbations']
        
        print("** [LOADED OLD MODEL] **")


    def to(self, device):
        ret = super().to(device)
        ret.device = device
        return ret
