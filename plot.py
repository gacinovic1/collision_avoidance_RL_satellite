import copy
import os
import gymnasium as gym
import gym_satellite_ca
import matplotlib.pyplot as plt
import numpy as np
import datetime
import torch
import json
import shutil
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils
import models

import os
import shutil

def get_diff_between_hist_kepl_elem_and_initial_ones(env,historical_kepl_elem, init_kepl_elem):
    
    num_comp_steps = len(historical_kepl_elem)
    diff_sma = [historical_kepl_elem[x][0]- init_kepl_elem[0] for x in range(num_comp_steps)]
    diff_ecc = [historical_kepl_elem[x][1]- init_kepl_elem[1]  for x in range(num_comp_steps)]
    diff_inc = [env.reward_utils.angle_diff_rad(historical_kepl_elem[x][2] , init_kepl_elem[2]) for x in range(num_comp_steps)]
    diff_par = [env.reward_utils.angle_diff_rad(historical_kepl_elem[x][3] , init_kepl_elem[3]) for x in range(num_comp_steps)]
    diff_ran = [env.reward_utils.angle_diff_rad(historical_kepl_elem[x][4] , init_kepl_elem[4]) for x in range(num_comp_steps)]

    return diff_sma, diff_ecc, diff_inc, diff_par, diff_ran

def create_plots_directory(model_name: str):

    model_evaluation_path = "evaluation_plots"
    model_name_only =  model_name.rstrip("/").split("/")[-1]
    plots_dir_path = os.path.join(model_evaluation_path,f"{model_name_only}_final_plots")
    os.makedirs(plots_dir_path, exist_ok=True)

    return plots_dir_path 

def extract_component(idx, hist):
    values = []
    
    for step in hist:
        if step is not None:
         values.append(step[idx])
         
    return np.array(values)
    
    

def create_evaluation_plots(env,game_final_info, plots_path_dir, plot_prefix):

        # Relevant raw data from the game info
        
        init_kepl_elements = game_final_info["init_kepl_elements"]
        historical_actions = game_final_info["historical_actions"]
        hist_primary_at_collision_states = game_final_info["hist_primary_at_collision_states"]
        hist_kepl_elements= game_final_info["historical_primary_sequence"]
        collision_distance = game_final_info["collision_distance"]
        min_collision_distances = game_final_info["min_collision_distances"]
        hist_positions = game_final_info["hist_positions"]
        hist_velocities = game_final_info["hist_velocities"]
        hist_secondary_pv = game_final_info["hist_secondary_pv"]
        collision_idx = game_final_info["collision_idx"]
        target_region = game_final_info["target_region"]
        hist_fuel_used_at_step = game_final_info["hist_fuel_used_at_step"]

        # Reward contributions plot
        
        reward_contrib_ca = game_final_info["reward_contrib_ca"]
        reward_contrib_ret = game_final_info["reward_contrib_ret"]
        reward_contrib_fuel = game_final_info["reward_contrib_fuel"]

        diff_sma, diff_ecc, diff_inc, diff_par, diff_ran = get_diff_between_hist_kepl_elem_and_initial_ones(env,historical_kepl_elem=hist_kepl_elements, init_kepl_elem=init_kepl_elements)

        diff_ecc = [1e6 * x for x in diff_ecc]
        diff_inc = [1e5 * x for x in diff_inc]
        diff_par = [1e5 * x for x in diff_par]
        diff_ran = [1e5 * x for x in diff_ran]

  
        action_means = [np.mean(x) for x in historical_actions]
        actions_x = [x[0] for x in historical_actions]
        actions_y = [x[1] for x in historical_actions]
        actions_z = [x[2] for x in historical_actions]
        
        reward_contrib_plot, ax = plt.subplots(1, 1, figsize=(15, 5))
        x_axis_data = np.arange(len(reward_contrib_ca))
        x_label = 'Time steps [x10 min]'

        ax.scatter(x_axis_data, reward_contrib_ca, color='r', label="CA")
        ax.scatter(x_axis_data, reward_contrib_ret, color='navy', label="RET")
        ax.scatter(x_axis_data, reward_contrib_fuel, color='g', label="FUEL")

        ylabel_fontsize = 18
        xlabel_fontsize = 18

        ax.set_xlabel(x_label, fontsize=xlabel_fontsize)
        ax.set_ylabel('Reward Contributions', fontsize=ylabel_fontsize)
        ax.axvline(x=collision_idx, color='k', linestyle='--', label="TCA")
        ax.legend(loc='lower right', fontsize=18)
        # ax.set_title('Estimated Minimum Collision Distance over time', fontsize=16)
        ax.grid(True)

        reward_contrib_plot.savefig(os.path.join(plots_path_dir, f"{plot_prefix}_Reward_Contrib.png"))
        plt.close(reward_contrib_plot)


        # Min distances plots
        
        min_dist_plot, ax = plt.subplots(1, 1, figsize=(15, 5))
        x_axis_data = np.arange(len(min_collision_distances[:collision_idx]))
        x_label = 'Time steps [x10 min]'

        ax.plot(x_axis_data, min_collision_distances[:collision_idx], color='navy')

        ylabel_fontsize = 18
        xlabel_fontsize = 18

        ax.set_xlabel(x_label, fontsize=xlabel_fontsize)
        ax.set_ylabel('Absolute Distance [m]', fontsize=ylabel_fontsize)
        ax.axvline(x=collision_idx, color='k', linestyle='--', label="TCA")
        ax.legend(loc='upper left', fontsize=20)
        # ax.set_title('Estimated Minimum Collision Distance over time', fontsize=16)
        ax.grid(True)

        min_dist_plot.savefig(os.path.join(plots_path_dir, f"{plot_prefix}_Min_Coll_Dist.png"))
        plt.close(min_dist_plot)


        # Actions plots
        stretch = 1
        actions_plot, axs = plt.subplots(1, 3, figsize=(40, 5))  # initially 22
        x_axis_data = np.arange(len(action_means))* stretch
        x_label = 'Time steps [x10 min]'
        
        axs[0].plot(x_axis_data, actions_x, color='r')
        axs[1].plot(x_axis_data, actions_y, color='g')
        axs[2].plot(x_axis_data, actions_z, color='b')

        ylabel_fontsize = 18
        xlabel_fontsize = 18

        axs[0].set_ylabel('Thrust Level [x0.1 mN]', fontsize=ylabel_fontsize)
        axs[0].set_title('Radial Outward Direction', fontsize=xlabel_fontsize)

        axs[1].set_title('Prograde Direction', fontsize=xlabel_fontsize)
        axs[1].set_xlabel(x_label, fontsize=xlabel_fontsize)

        axs[2].set_title('Normal Direction (Orbital Momentum)', fontsize=xlabel_fontsize)

        #actions_plot.suptitle('Thrust Levels over time (LVLH Frame)', fontsize=16)
        
        for ax_idx in range(3):
            axs[ax_idx].grid(True)
            axs[ax_idx].axvline(x=collision_idx*stretch, color='k', linestyle='--', label="TCA")
            axs[ax_idx].legend(loc='upper right')

        actions_plot.savefig(os.path.join(plots_path_dir, f"{plot_prefix}_Actions_Plot.png"))
        plt.close(actions_plot)


        # Keplerian elements plots
    
        keplerian_plot, axs = plt.subplots(5, 1, figsize=(25, 20))
        x_axis_data = np.arange(len(diff_sma))
        x_label = 'Time steps [x10 min]'

        init_sma, init_ecc, init_inc, init_argp, init_raan, _ = init_kepl_elements

        plot_info = [(diff_sma,"sma","navy", "Semi-major-axis [m]", lambda x: x - init_sma),
                     (diff_ecc, "ecc","darkviolet", "Eccentricity\n[x1e-6]",lambda x: (x - init_ecc) * 1e6),
                     (diff_inc,"inc","darkred","Inclination\n[x1e-5 rad]",lambda x: (x - init_inc) * 1e5),
                     (diff_par,"argp","royalblue","Perigee Argument\n[x1e-5 rad]",lambda x: (x - init_argp) * 1e5),
                     (diff_ran,"raan","forestgreen","RAAN\n[x1e-5 rad]",lambda x: (x - init_raan) * 1e5)]

        for i, (data, key, color, ylabel, transform) in enumerate(plot_info):

            ax = axs[i]

            ax.plot(x_axis_data,data,color=color,linewidth=2.5,label="Trajectory")

            bound1 = transform(target_region[key][0])
            bound2 = transform(target_region[key][1])

            lower = min(bound1, bound2)
            upper = max(bound1, bound2)

            ax.fill_between(x_axis_data,lower,upper,color="#ffb6c1", alpha=0.35,label="Target region")

            ax.axhline(lower,color="red",linestyle="--",linewidth=2)
            ax.axhline(upper,color="red",linestyle="--",linewidth=2)

            ax.axvline(x=collision_idx,color="black",linestyle="--",linewidth=2,label="TCA")
            ax.set_ylabel(ylabel,fontsize=26,labelpad=24)

            ax.grid(True, alpha=0.3)
            ax.tick_params(axis='both', labelsize=22)

        axs[-1].set_xlabel(x_label,fontsize=32,labelpad=24)
        axs[0].legend(fontsize=18,loc="upper right")
        
        plt.tight_layout()
        keplerian_plot.savefig(os.path.join(plots_path_dir,f"{plot_prefix}_Keplerian_Diff.png"),bbox_inches="tight")
        plt.close(keplerian_plot)
        
        
        # Fuel remaining history

        hist_fuel_used_at_step = np.array(game_final_info["hist_fuel_used_at_step"])
        fuel_remaining = 100.0 - np.cumsum(hist_fuel_used_at_step)
        fuel_plot, ax = plt.subplots(figsize=(25, 8))
        x_axis_data = np.arange(len(fuel_remaining))

        ax.plot(x_axis_data,fuel_remaining,color="darkorange",linewidth=3,label="Remaining fuel [%]")
        ax.fill_between(x_axis_data,fuel_remaining,fuel_remaining.min(),color="orange",alpha=0.25)

 
        y_min = fuel_remaining.min()
        y_max = fuel_remaining.max()
        margin = max((y_max - y_min) * 0.05, 1e-8)
        ax.set_ylim(y_min - margin, y_max + margin)
        
        if collision_idx < len(hist_fuel_used_at_step):
            ax.axvline(x=collision_idx,color="black",linestyle="--",linewidth=2,label="TCA")

        ax.set_xlabel("Time steps [x10 min]",fontsize=28,labelpad=20)
        ax.set_ylabel("Fuel used [%]",fontsize=28,labelpad=20)
        ax.set_title("Fuel Consumption During Episode",fontsize=32, pad=20)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='both',labelsize=22)
        ax.ticklabel_format(axis='y', style='plain', useOffset=False)


        ax.legend(fontsize=20,loc="upper right")
        plt.tight_layout()
        fuel_plot.savefig(os.path.join(plots_path_dir,f"{plot_prefix}_Fuel_Usage.png"),bbox_inches="tight")
        plt.close(fuel_plot)
        
        
        # cartesian positions near the collision
        
      #  t = np.arange(len(hist_positions))
      
        fact = 4  # to plot only 4 steps

        px = extract_component( 0, hist_positions)
        py = extract_component( 1, hist_positions)
        pz = extract_component( 2, hist_positions)

        sx = extract_component( 0, hist_secondary_pv)
        sy = extract_component( 1, hist_secondary_pv)
        sz = extract_component( 2, hist_secondary_pv)
    
        half = len(sx)//fact
        
        if len(px) > collision_idx + half:
            over = half
        else:
            over =  len(px)- collision_idx
            
        px = px[collision_idx -half : collision_idx+over]
        py = py[collision_idx-half : collision_idx+over]
        pz = pz[collision_idx-half : collision_idx+over]
        
        sx = sx[(len(sx)//2) -half : (len(sx)//2)+over]
        sy = sy[(len(sy)//2)-half : (len(sy)//2)+over]
        sz = sz[(len(sz)//2)-half : (len(sz)//2)+over]
          
        t = np.arange(collision_idx- half, collision_idx+over)
        t_secondary = np.arange(collision_idx- half, collision_idx+ over)

        position_plot, axs = plt.subplots(3, 1, figsize=(14, 10))

        axs[0].plot(t, px, color="blue", label="Primary")
        axs[0].plot(t_secondary, sx, color="red", label="Secondary")
        axs[0].set_ylabel("X Axis GCRF [m]")
        axs[0].grid(True)

        axs[1].plot(t, py, color="blue", label="Primary")
        axs[1].plot(t_secondary, sy, color="red", label="Secondary")
        axs[1].set_ylabel("Y Axis GCRF [m]")
        axs[1].grid(True)

        axs[2].plot(t, pz, color="blue", label="Primary")
        axs[2].plot(t_secondary, sz, color="red", label="Secondary")
        axs[2].set_xlabel("Time step [x10 min]")
        axs[2].set_ylabel("Z Axis GCRF [m]")
        axs[2].grid(True)
   
        
        if collision_idx < len(hist_positions):
            axs[0].axvline(x=collision_idx,color="black",linestyle="--",linewidth=2,label="TCA")
            axs[1].axvline(x=collision_idx,color="black",linestyle="--",linewidth=2,label="TCA")
            axs[2].axvline(x=collision_idx,color="black",linestyle="--",linewidth=2,label="TCA")


        plt.tight_layout()
        position_plot.savefig(os.path.join(plots_path_dir,f"{plot_prefix}_Cartesian_Positions.png"),bbox_inches="tight")
        plt.close(position_plot)
        
        
        # cartesian velocities

        vx_p = extract_component(0, hist_velocities)
        vy_p = extract_component(1, hist_velocities)
        vz_p = extract_component(2,hist_velocities)

        vx_s = extract_component(3, hist_secondary_pv)
        vy_s = extract_component(4, hist_secondary_pv)
        vz_s = extract_component(5, hist_secondary_pv)
        
        vx_p = vx_p[collision_idx- half : collision_idx+over]
        vy_p = vy_p[collision_idx- half: collision_idx+over]
        vz_p = vz_p[collision_idx- half : collision_idx+over]
        
        vx_s = vx_s[(len(vx_s)//2)- half : (len(vx_s)//2)+over]
        vy_s = vy_s[(len(vy_s)//2)- half: (len(vy_s)//2)+over]
        vz_s = vz_s[(len(vz_s)//2)- half : (len(vz_s)//2)+over]
            

        velocity_plot, axs = plt.subplots(3, 1, figsize=(14, 10))

        axs[0].plot(t, vx_p, color="blue", label="Primary")
        axs[0].plot(t_secondary, vx_s, color="red", label="Secondary")
        axs[0].set_ylabel(r"$V_x$ [m/s]")
        axs[0].grid(True)

        axs[1].plot(t, vy_p, color="blue", label="Primary")
        axs[1].plot(t_secondary, vy_s, color="red", label="Secondary")
        axs[1].set_ylabel(r"$V_y$ [m/s]")
        axs[1].grid(True)

        axs[2].plot(t, vz_p, color="blue", label="Primary")
        axs[2].plot(t_secondary, vz_s, color="red", label="Secondary")
        axs[2].set_ylabel(r"$V_z$ [m/s]")
        axs[2].set_xlabel("Time step [x10 min]")
        axs[2].grid(True)
        
        if collision_idx < len(hist_velocities):
            axs[0].axvline(x=collision_idx,color="black",linestyle="--",linewidth=2,label="TCA")
            axs[1].axvline(x=collision_idx,color="black",linestyle="--",linewidth=2,label="TCA")
            axs[2].axvline(x=collision_idx,color="black",linestyle="--",linewidth=2,label="TCA")

        plt.tight_layout()
        velocity_plot.savefig(os.path.join(plots_path_dir,f"{plot_prefix}_Cartesian_Velocities.png"),bbox_inches="tight")
        plt.close(velocity_plot)
        

        # save a json with the plotted data
        dict_plotted_data = {"historical_actions": historical_actions,
                             "sma_hist": diff_sma,
                             "ecc_hist": diff_ecc,
                             "inc_hist": diff_inc,
                             "pa_hist": diff_par,
                             "raan_hist": diff_ran,
                             "init_kepl_elements": init_kepl_elements.tolist(),
                             "collision_idx": collision_idx,
                             "min_coll_dist": min_collision_distances[:collision_idx]}
        
        utils.save_json(dict_=dict_plotted_data,json_path=os.path.join(plots_path_dir, f"{plot_prefix}_plotted_data.json"))
