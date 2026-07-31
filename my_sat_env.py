########################################################################################################################

# Environment created for collision avoidance training of RL agents. This environment models the Low-Earth Orbit
# region, in which a PRIMARY satellite is about to collide with a SECONDARY satellite (piece of debris).
# This environment is created based on the one of the paper "Collision Avoidance and Return Manoeuvre optimization of Low- Thrust Satellites using Reinforcement Learning" 

# Modifications are made to:

# 1) the reward function, such that the problem is shifted to avoid the debris, and then to optimize the orbital transfer to the orbit belonging to a certain region w.r.t. which the fuel consumption is minimized:
#       it is implemented in a way such that the agent is encouraged to transfer the satellite there only after the collision avoidance, gradually receiving an higher reward as long as the satellite gets closer to the target. It is randomizible;;
# 2) the reward function, adding a term that encourages the agent to do not leave the LEO region (the one declared in the paper but not actually implemented by autors);
# 3) the reward function: now the distances between angular keplerian elements (inc, argp, raan) is computed with the atan2 formula instead of a simple subtraction;
# 4) the observations: now the observations include also the keplerian distances from the target region center (new dimention = 14);
# 5) the normalization of the observations;
# 6) the initial orbital condition of the primary satellite, that now is inside the LEO region (would not make sense to start outside and then givini both a penalty for being outside it and a reward for the orbital return)
# 7) the randomizations levels;
# 8) the reference frame in which the thrust is predicted by the agent, i.e. LVLH (Local Vertical Local Horizontal) instead of the GCRF inertial frame or the VNC frame, to make the learning process easier for the agent, as the thrust action is directly related to the orbital parameters and has physichal consistency with them;
# 9) the step() function: now at each time-step a new propagator for the primary satellite is created. This reduced the duration of a computation of an episode from 3/4 minutes to just a few seconds. Thanks to the Markovianity of the process, we are not interested in the dynamic evolution of the previous state (all information about it are stored somewhere else);
# 10) a curriculum learning system is implemented to simplify the orbital return and the disturbance rejection;
# 11) the rendering mode: it is implemented a way to visualize the evolutions of the PRIMARY and SECONDARY spacecrafts orbits along a single episode.

# Original Author: Alexandru Solomon | alexandru.solomon9999@gmail.com
# Modifier: Giulio Sartori  | sartori.1984916@studenti.uniroma1.it

########################################################################################################################

import copy

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch

import orekit

vm = orekit.initVM()

from org.hipparchus.geometry.euclidean.threed import Vector3D
from org.orekit.forces.maneuvers import ConstantThrustManeuver
from org.orekit.frames import Frame
from org.orekit.orbits import CartesianOrbit
from org.orekit.propagation import SpacecraftState
from org.orekit.time import AbsoluteDate
from org.orekit.time import TimeScalesFactory
from org.orekit.orbits import KeplerianOrbit
from org.orekit.utils import Constants
from org.orekit.utils import PVCoordinates
from org.orekit.frames import FramesFactory, LOFType
from org.orekit.propagation.numerical import NumericalPropagator
from orekit.pyhelpers import download_orekit_data_curdir, setup_orekit_curdir

import sat_data_class
import propag_utils
import reward_utils
import plot_orbit

# Orekit setup
download_orekit_data_curdir()
setup_orekit_curdir()

# Set up default parameters for the environment
UTC = TimeScalesFactory.getUTC()
DEFAULT_REF_TIME = AbsoluteDate(2026, 6, 15, 0, 0, 0.0, UTC)
DEFAULT_REF_FRAME = FramesFactory.getGCRF()
LOCAL_ORBITAL_FRAME = LOFType.LVLH
DEFAULT_RESET_OPTIONS = {"propagator": "numerical", "generate_sat": False, "random_target": False, "random_tran": False}


class CollisionAvoidanceEnv(gym.Env):
    """
    Class created for describing the collision avoidance environment. This environment models the Low-Earth Orbit
    region, in which a PRIMARY satellite is about to collide with a SECONDARY satellite (piece of debris).

    RESET: The event is created by first selecting a random position in the orbit of the PRIMARY object. The position
    of the SECONDARY satellite is created in the vicinity of the PRIMARY's position, ensuring collision. From these
    collision positions, both satellites are propagated backwards, to the starting position. This is the initial state,
    the beginning of an episode. Check the "reset" method.

    STEP: At every time step, an action is required. This action represents the thrust created by the PRIMARY satellite
    for the entire duration of the current time step. The thrust is applied to the satellite and its new position
    (or new orbit) is computed. A reward is computed basen on the action taken and the newly achieved state.
    Check the "step" method.

    STATE: The state of the environment is obtained from the "_get_obs" method.

    REWARD: The reward is computed in the "_get_reward" method.
    """
    # Propagation time constants
    # ("PRIMARY" is the satellite which is controlled by the agent. "SECONDARY" refers to the piece of debris)
    
    PRIMARY_ORBIT_PROPAGATION_PERIOD = 4.0  # days
    SECONDARY_ORBIT_PROPAGATION_PERIOD = 40.0  # minutes
    PROPAGATION_TIME_STEP = 60.0 * 10  # seconds (10 minutes)
    INTEGRATOR_MIN_STEP = 1.0
    INTEGRATOR_MAX_STEP = 200.0
    INTEGRATOR_ERR_THRESHOLD = 0.1  # meters

    # Secondary Satellite Data Constants
    SECONDARY_SC_MASS = 10.0  # kg
    SECONDARY_SC_AREA = 1.0  # m^2
    SECONDARY_REFLECTION_IDX = 2.0

    # Collision constants
    # The minimum distance between the PRIMARY and SECONDARY objects such that the collision is avoided.
    COLLISION_MIN_DISTANCE = 2000.0  # meters
    MINUTES_BEFORE_RETURN_REWARD_ACTIVATION = 60* 96  # 1 at the episode beginning

    # No rendering option is used
    metadata = {"render_modes": [None]}
    

    def __init__(self, satellite: sat_data_class.SatelliteData, ref_time: AbsoluteDate = DEFAULT_REF_TIME, ref_frame: Frame = DEFAULT_REF_FRAME, use_perturbations: bool = False, earth_degree: int = 16, earth_order: int = 16, print_flag = False, act_max = 1.0, act_min = -1.0, alg = 'PPO', norm_obs = False, reset_options = None, curriculum_learning = False, render = False):
        """
        Constructor method for the environment. Instantiates the action space, the observation space, historical
        recordings.
        :param satellite: Object of the satDataClass.SatelliteData class. It contains information about the
        characteristics of the PRIMARY satellite
        :type satellite: sat_data_class.SatelliteData
        :param ref_time: The time epoch at which the Keplerian Orbit of the PRIMARY satellite is initialised.
        :type: ref_time: org.orekit.time.AbsoluteDate
        :param ref_frame: The reference frame in which the orbit information is expressed.
        :type ref_frame: org.orekit.frames.Frame
        :param use_perturbations: Flag indicating whether the orbit propagation process takes into account special
        perturbations (such as the influence of the solar radiation pressure or third bodies like the Moon, Sun).
        :type use_perturbations: bool
        :param earth_degree: Parameter taken into account in computing the Earth's gravity field (only taken into
        account if "use_perturbations" is True)
        :type earth_degree: int
        :param earth_order: Parameter taken into account in computing the Earth's gravity field (only taken into
        account if "use_perturbations" is True)
        :type earth_order: int
        """
        super(gym.Env, self).__init__()
        self.random_target = False
        self._satellite = satellite
        self._ref_time = ref_time
        self._ref_frame = ref_frame
        self._use_perturbations = use_perturbations
        self._earth_degree = earth_degree
        self._earth_order = earth_order
        self.drag_coefficient = 0.0
        self.SRP = False
        self.moon_att = False
        self.sun_att = False
        self.print_flag = print_flag
        self.rendering = render
        self.episode_idx = 0
        self.act_max = act_max
        self.act_min = act_min
        self.act_diff = self.act_max - self.act_min
        self.alg = alg
        self.normalise_observations = norm_obs
        self.reset_options = reset_options
        self.curriculum_learning = curriculum_learning
        self.random_tran = reset_options["random_tran"] if reset_options else DEFAULT_RESET_OPTIONS["random_tran"]
        self.final_distance_from_target = {}
        self.minutes_before_return_reward_activation = self.MINUTES_BEFORE_RETURN_REWARD_ACTIVATION


        # instantiate the propagation and reward utilities classes
        self._propag_utils = propag_utils.PropagationUtilities(satellite=satellite, ref_time=ref_time,ref_frame=ref_frame, use_perturbations = self.use_perturbations)
        self._reward_utils = reward_utils.RewardUtils()

        # initialise the initial orbits and states for the primary and secondary satellites
        self._primary_init_kepl_orbit = None
        self._primary_initial_orbit = None
        self._primary_initial_state = None
        self._initial_primary_sc_state_sequence = None
        self._primary_initial_kepl_elements = None
        self._primary_current_state = None
        self._secondary_initial_orbit = None
        self._secondary_initial_state = None
        self._collision_diffs = None
        self._min_collision_diff = None

        # initialise time step and time bound
        self._time_discretisation_primary = None
        self._time_discretisation_secondary = None
        self._absolute_time_discretisation_primary = None
        self._absolute_time_discretisation_secondary = None
        self._time_step_idx_last_orbit = None

        # set the time step and time bound initialised above
        self.set_time_discretisation_variables()

        # instantiate the propagators for the primary and secondary satellites
        self._primary_propagator = None
        self._primary_keplerian_propagator = None
        self._secondary_propagator = None

        # set the action space
        
        self.action_space = spaces.Box(low=self.act_min,high=self.act_max, shape=(3,), dtype=np.float64)

        # set the observation space
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(14,),dtype=np.float64)
        self.normalise_observations = norm_obs

        # instantiate the components of the observation space
        self._primary_current_kepl = None
        self._secondary_current_kepl = None
        self._primary_sc_state_sequence = None
        self._secondary_sc_state_sequence = None
        self._tca_time_lapse = None
        self._satellite_mass = None
        self.initial_time_lapse = 0.0
        self.steps_in_the_target_region = 0
        self.discretisation_count_secondary = 0
        self.kepl_dist_from_target = []
        self.kepl_dist_from_target_center = []
        
        # initialise the region of interest for the return to the orbit objective (NEW!)
        
        self.target_keplerian_region = {}  
        self.target_center = {}
        
        # set of bounds for the target region for the return objective (NEW!)

        self.target_bounds = {}
        
        # set of scaling factors for the target region for the return objective (NEW!)
        
        self.scaling_1 = {  "sma" : 0.00002,      # percentages
                            "ecc" : 0.0001,          
                            "inc" : 0.000003,         
                            "argp": 0.0001,           
                            "raan": 0.0001 }          

        self.scaling_2 = {"sma" : 30.0,           # m
                          "ecc" : 1e-6,
                          "inc" : 0.00001,        # rad  
                          "argp": 0.00002,        # rad
                          "raan": 0.00001 }       # rad
        
        # set of alpha parameters for the bounds of the target region (NEW!)
        
        self.alpha = { "sma" : 0.10,               
                       "ecc" : 0.10,          
                       "inc" : 0.30,          
                       "argp": 0.10,           
                       "raan": 0.20 }  
         
         # tagrte region scaling parameter for curriculum learning
         
        self.initial_alpha = { "sma" : 0.10,               
                               "ecc" : 0.10,          
                               "inc" : 0.30,          
                               "argp": 0.10,           
                               "raan": 0.20 }    
        
        # set of coeffients for enlarging/shrinking the target region for the curriculum learning (NEW!)
        
        self.levelling_system = {'starting_level'   : 0,
                                 'max_level'        : 100,
                                 'exp_to_new_level' : 6,
                                 'exp_gain' : 2,
                                 'exp_loss' : 1} 
        
        self.current_level = self.levelling_system['starting_level']
        self.current_exp = 0
        self.max_enlargement_factor_curriculum = {"sma": 0.7, "ecc": 0.7,"inc": 0.5,"argp": 0.7,"raan": 0.6}

        # set of coefficients for perturbations curriculum learning (NEW!)
        
        self.levelling_system_perturbations = {'starting_level'    : 0,
                                                'max_level'        : 50,
                                                'exp_to_new_level' : 20,
                                                'exp_gain' : 2,
                                                'exp_loss' : 1} 
        
        self.current_level_perturbations = self.levelling_system_perturbations['starting_level']
        self.current_exp_perturbations = 0
        self.perturbations = {"earth_degree" : self.earth_degree, "earth_order" : self.earth_order, "drag_coefficient": self.drag_coefficient, "moon_att" : self.moon_att, "sun_att" : self.sun_att, "SRP" : self.SRP, "reflection_idx" : self.satellite.reflection_idx}
        
        
        # set seed for the random generation of the target region for the return objective (NEW!)
        
        self.random_target_seed = 10
        
        # normalization (NEW!)
        
        self.normalization_param ={"sma": 300, "ecc": 3e-6,"inc": 3e-6,"argp": 1e-4,"raan": 10e-6}
        self.normalization_dist_param ={"sma": 300, "ecc": 3e-6,"inc": 3e-6,"argp": 1e-4,"raan": 1e-5}
        

        # instantiate the historical recordings
        self._hist_actions = []
        self._hist_primary_states = []
        self._hist_cartesian_positions = []
        self._hist_cartesian_velocities = []
        self._hist_secondary_states = []
        self.traj_secondary = []
        self._hist_secondary_pv = []
        self._hist_kepl_elements = []
        self._hist_primary_at_collision_states = []
        self._hist_min_coll_dist = []
        self.fuel_used_perc_at_step = []
        self._time_step_idx = 0
        self.final_distance = 0.0
        self.total_reward = []
        self.historical_distances_from_target_center = []

        # instantiate conditions checkers
        self._collision_avoided = True
        self._returned_to_target_orbit = True
        self._drifted_out_of_bounds = False
        self._fuel_used_perc = 0.0

        self.reward_contrib_ca = []
        self.reward_contrib_ret = []
        self.reward_contrib_ret_components = []
        self.reward_contrib_fuel = []
        self.reward_contrib_orbital = []

        # set up some environment variables
        self._truncated = False
        self.window = None
        self.clock = None
        self.close()

    def _get_obs(self):
        
        
        if self.normalise_observations:
            data_dict = self.normalise_obs()
        else:
            data_dict = {"primary_current_kepl": self.primary_current_kepl, "min_collision_diff": np.array([self.min_collision_diff]),
                         "target_distances": self.kepl_dist_from_target_center,
                         "tca_time_lapse": np.array([self.tca_time_lapse]), "primary_sc_mass": np.array([self.satellite_mass])}
        observations = []
        for key in data_dict.keys():
            observations.extend(data_dict[key].tolist())
        return np.array(observations)

    def normalise_obs(self):
        
        norm_primary_current_kepl = self.normalise_kepl_elements(kepl_elements=self.primary_current_kepl, target = False)
        norm_target_dist = self.normalise_kepl_elements(kepl_elements=self.kepl_dist_from_target_center, target = True)
        norm_min_coll_dist = self.normalise_min_collision_distance(min_collision_distance=self.min_collision_diff)
        norm_tca_time_lapse = self.normalise_tca_time_laps(tca_time_lapse=self.tca_time_lapse)
        norm_satellite_mass = self.normalise_satellite_mass(satellite_mass=self.satellite_mass)
        norm_obs_dict = {"primary_current_kepl": norm_primary_current_kepl, "min_collision_diff": norm_min_coll_dist,
                         "target_dist": norm_target_dist,
                         "tca_time_lapse": norm_tca_time_lapse, "primary_sc_mass": norm_satellite_mass}
        
        return norm_obs_dict

    def get_intermediary_info(self):
        return {
            "time_step_idx": self.time_step_idx,
            "collision_avoided": self.collision_avoided,
            "returned_to_target_orbit": self.returned_to_target_orbit,
            "drifted_out_of_bounds": self.drifted_out_of_bounds,
            "fuel_used_perc": self.fuel_used_perc
        }

    def get_final_info(self):
        return {
            "init_kepl_elements": self.primary_initial_kepl_elements,
            "historical_actions": self.hist_actions,
            "historical_primary_sequence": self.hist_primary_states,
            "historical_secondary_sequence": self.hist_secondary_states,
            "hist_secondary_pv":self.hist_secondary_pv,
            "hist_primary_at_collision_states": self.hist_primary_at_collision_states,
            "hist_fuel_used_at_step": self.fuel_used_perc_at_step,
            "hist_positions": self.hist_cartesian_positions,
            "hist_velocities": self.hist_cartesian_velocities,
            "target_region": self.target_keplerian_region,
            "min_collision_distances": self.hist_min_coll_dist,
            "collision_distance": self.COLLISION_MIN_DISTANCE,
            "time_step_idx": self.time_step_idx,
            "collision_avoided": self.collision_avoided,
            "returned_to_target_orbit": self.returned_to_target_orbit,
            "fuel_used_perc": self.fuel_used_perc,
            "collision_idx": int(len(self.time_discretisation_primary) // 2),
            "reward_contrib_ca": self.reward_contrib_ca,
            "reward_contrib_ret": self.reward_contrib_ret,
            "reward_contrib_fuel": self.reward_contrib_fuel,
            "reward_contrib_orbital": self.reward_contrib_orbital
        }

    def _get_info(self):
        if self._is_done() or self._is_truncated():
            return self.get_final_info()
        return self.get_intermediary_info()

    def _get_reward(self) -> float:
        """
        Method used to compute the reward of the agent during the episode.

        The purpose of the agent, which manoeuvers the primary satellite, is to satisfy the following conditions:

            1.   Increase the minimum distance between the PRIMARY satellite and the SECONDARY object above a set
            threshold, for the entire period of intersection between the 2 objects.

            2.   Make the PRIMARY satellite to approach target region after the collision's avoidance.

            3.   Minimize the fuel consumption. This impies that the agent should choose the orbit of the target region such that the fuel consumption for the transfer is minimized. 

            4.   Modify the orbit of the PRIMARY satellite without exceeding its "orbital boundaries". By this it is
            referred to the necessity of the PRIMARY satellite to not exit Earth's orbit or crash into it. These are
            high margins of error which, in all trials performed, were never exceeded.

        :return: A floating point number representing the reward the agent receives at the end of the episode.
        """

        # I. Collision Avoidance

        # get the reward for avoiding the collision (punishment for not avoiding it)
        # "self.min_collision_diff" is an estimate of the minimum distance between the 2 Objects, computed regardless
        # of the current time step. If the estimated minimum distance is less than the threshold, then a punishment is
        # given to the agent
        collision_reward_contrib = - max((self.COLLISION_MIN_DISTANCE - self.min_collision_diff) / self.COLLISION_MIN_DISTANCE, 0)

        # determine if the collision has been avoided - set the corresponding flag and save it
        current_absolute_time = self.time_discretisation_primary[self.time_step_idx]
        if current_absolute_time in self.time_discretisation_secondary:
            if collision_reward_contrib < 0:
                self.collision_avoided = False

        # II. Orbital Transfer to the target region (NEW!)

        # get the negative reward for not transferring to the target orbital region by the end of the event. If the satellite is
        # returned to the target region, then the total reward is set to +1 (the only instance when the reward value is
        # positive). This is done to emphasise the importance of reaching this objective.
        # The reward for returning to the target region starts to be given 30 minutes before the TCA, to encourage the agent to start the transfer early on
        
        return_target_orbit_contrib_raw  = 0.0

        # index corresponding to the TCA
        collision_idx = int((len(self.time_discretisation_primary) - 1) // 2)
        end_episode_idx = int(len(self.time_discretisation_primary)-1)
        seconds_before_return_reward_activation = self.minutes_before_return_reward_activation * 60
        reward_activation_idx = collision_idx - int(seconds_before_return_reward_activation/self.PROPAGATION_TIME_STEP) 
        
        kepl_dist = self.historical_distances_from_target_center[-1] if len(self.historical_distances_from_target_center) > 0 else None
        prev_kepl_dist = self.historical_distances_from_target_center[-2] if len(self.historical_distances_from_target_center) > 1 else None
            
        if self.time_step_idx >= reward_activation_idx:

            # weighted reward contribution
            
            post_tca_progress = np.clip((self.time_step_idx - reward_activation_idx)/(self.time_step_idx_last_orbit - reward_activation_idx), 0.0, 1.0)
            return_target_orbit_contrib_raw, reward_return_components = self.reward_utils.compute_reward_for_orbit_target( current_kepl_elem=self.primary_current_kepl, target_region=self.target_keplerian_region, current_dist=kepl_dist, previous_dist=prev_kepl_dist)
            self.reward_contrib_ret_components.append(reward_return_components)
            
            return_target_orbit_contrib = return_target_orbit_contrib_raw
            
            # successful transfer to the target region
            
            if return_target_orbit_contrib_raw == 1.0:
                self.returned_to_target_orbit = True 
                self.steps_in_the_target_region += 1
                return_target_orbit_contrib += 1.0   # originally 10.0
                
                if  self.time_step_idx > collision_idx:
                    
                    arrival_idx = self.time_step_idx
                    delay = arrival_idx - collision_idx
                    return_target_orbit_contrib += 2000 * np.exp(-delay / self.reward_utils.tau)   
                    self.truncated = True              
            
            elif return_target_orbit_contrib_raw != 1.0:
                self.returned_to_target_orbit = False
                          
            # curriculum learning update
            
            self.check_updates_curriculum(end_episode_idx = end_episode_idx)
            self.check_updates_curriculum_perturbations(end_episode_idx = end_episode_idx)
                
                
        # III. Fuel Usage

        # get the negative reward for using fuel
        fuel_used_perc = ((self.primary_initial_state.getMass() - self.satellite_mass) / self.primary_initial_state.getMass())
        fuel_used_perc = ((self.primary_initial_state.getMass() - self.satellite_mass) / self.primary_initial_state.getMass())
        self.fuel_used_perc = 100.0* (1-self.reward_utils.min_max_norm(x=self.satellite_mass, min_x=99.99471837987426, max_x=self.primary_initial_state.getMass()))
        fuel_usage_contrib = - min(self.reward_utils.FUEL_USED_NORM_TERM * fuel_used_perc, 0.2)
        
        # IV. Leo Orbital Boundaries  (NEW!)
        
        current_pv = self.propag_utils.get_pv_from_state(self.primary_current_state)
        position = current_pv[:3]
        orbital_boundaries_contrib = 0
        if np.linalg.norm(position) < 6500000.0 or np.linalg.norm(position) > 8000000.0:  
            orbital_boundaries_contrib = self.reward_utils.penalty_LEO()
            self.drifted_out_of_bounds = True

        # compute the overall reward
        reward_ = collision_reward_contrib + return_target_orbit_contrib + fuel_usage_contrib + orbital_boundaries_contrib
        self.reward_contrib_ca.append(collision_reward_contrib)
        self.reward_contrib_ret.append(return_target_orbit_contrib_raw)
        self.reward_contrib_fuel.append(fuel_usage_contrib)
        self.reward_contrib_orbital.append(orbital_boundaries_contrib)
        self.total_reward.append(reward_)
        
        if self.print_flag:
            print(f"Step: {self.time_step_idx}\n Collision reward: {collision_reward_contrib:.4f}\n Return reward: {return_target_orbit_contrib:.4f}\n Fuel reward: {fuel_usage_contrib:.4f}\n Orbital boundaries reward: {orbital_boundaries_contrib:.4f}\n Total reward: {reward_:.4f}\n")

        return reward_

    def _is_done(self) -> bool:
        return self._time_step_idx >= len(self.absolute_time_discretisation_primary) - 1

    def _is_truncated(self) -> bool:
        return self.truncated

    def step(self, action):
        
        action = self._preprocess_action(action)
        
        # create a new propagator
        
        new_propagator = self.propag_utils.create_propagator(
                orbit=self.primary_current_state.getOrbit(),
                sc_mass=self.primary_current_state.getMass(),
                sc_area=self.satellite.area,
                sc_reflection=self.perturbations["reflection_idx"],
                sc_frame=self.ref_frame,
                earth_order=self.perturbations["earth_order"],
                earth_degree=self.perturbations["earth_degree"],
                use_perturbations=self.use_perturbations,
                int_min_step=self.INTEGRATOR_MIN_STEP,
                int_max_step=self.INTEGRATOR_MAX_STEP,
                int_err_threshold=self.INTEGRATOR_ERR_THRESHOLD,
                drag_coefficient = self.perturbations["drag_coefficient"],
                SRP = self.perturbations["SRP"],
                moon_att = self.perturbations["moon_att"],
                sun_att = self.perturbations["sun_att"])
        
        # The force in each direction cannot be greater than the maximum force of the thruster
        for action_idx in range(len(action)):
            if action[action_idx] <= 0:
                action[action_idx] = max(-1.0, action[action_idx])
            else:
                action[action_idx] = min(1.0, action[action_idx])

        # get the current and new time, with the time step increased
        current_time = self.absolute_time_discretisation_primary[self.time_step_idx]
        self.time_step_idx += 1
        new_time = self.absolute_time_discretisation_primary[self.time_step_idx]
        mass_before_action = self.primary_current_state.getMass()

        # Assume there are 3 pairs of thrusters, each of them can be used independently
        for i in range(3):
            
            direction = Vector3D(list((1.0 if action[i] > 0 else -1.0) if i == j else 0.0 for j in range(3)))
            force = self.satellite.thruster_max_force * float(abs(action[i]))
            manoeuvre = ConstantThrustManeuver(current_time, self.PROPAGATION_TIME_STEP, force, self.satellite.thruster_isp, direction)
            new_propagator.addForceModel(manoeuvre)

        # get the current state of the primary, at the new time
        new_propagator.resetInitialState(self.primary_current_state)
        self.primary_propagator = new_propagator
        self.primary_current_state = self.propag_utils.propagate_(propagator=self.primary_propagator, start_date=current_time, target_date=new_time)
       
        # get the estimated collision distance between the 2 objects
        # the estimated collision distance is estimated only before the last epoch at which the position of the
        # secondary is known. For future time steps, the estimated collision difference is set to a value above the
        # threshold, such that the reward computed from avoiding the collision is 0 (zero). Basically, this ensures
        # that the collision avoidance check is not performed after the collision passed.
        
        if new_time.offsetFrom(self.absolute_time_discretisation_secondary[-1], UTC) < 0:
            
            self.primary_keplerian_propagator.resetInitialState(self.primary_current_state)
            self.secondary_propagator.resetInitialState(self.secondary_initial_state)
            
            self.primary_sat_states, _ = self.propag_utils.propagate_sc_states(propagator=self.primary_keplerian_propagator, initial_state_for_reset=self.primary_current_state, time_discretisation=self.absolute_time_discretisation_secondary, UTC=UTC)
            self.secondary_sat_states, self.secondary_kepl_states = self.propag_utils.propagate_sc_states(propagator=self.secondary_propagator, initial_state_for_reset=self.secondary_initial_state, time_discretisation=self.absolute_time_discretisation_secondary, UTC=UTC)
            
            if len(self.secondary_sat_states) > len(self.primary_sat_states):
                self.secondary_sat_states = self.secondary_sat_states[-len(self.primary_sat_states):]
            self.collision_diffs = self.propag_utils.get_pv_diff_between_sequences_of_states(primary_sc_states=self.primary_sat_states, secondary_sc_states=self.secondary_sat_states)
        else:
            self.collision_diffs = [self.COLLISION_MIN_DISTANCE + 1]

        # compute the observations from this step
        mass_after_action = self.primary_current_state.getMass()
        mass_before_action_perc = 100*self.reward_utils.min_max_norm(x=mass_before_action, min_x=99.99471837987426, max_x=self.primary_initial_state.getMass())
        mass_after_action_perc = 100*self.reward_utils.min_max_norm(x=mass_after_action, min_x=99.99471837987426, max_x=self.primary_initial_state.getMass())
        
        self.fuel_used_perc_at_step.append(mass_before_action_perc - mass_after_action_perc) 
        self.primary_current_kepl = copy.deepcopy(self.propag_utils.get_kepl_elem_from_state(self.primary_current_state))
        self.secondary_current_kepl = copy.deepcopy(self.propag_utils.get_kepl_elem_from_state(self.secondary_initial_state))
        
        current_absolute_time = self.time_discretisation_primary[self.time_step_idx]
        if current_absolute_time in self.time_discretisation_secondary:
            self.discretisation_count_secondary += 1
  
        self.min_collision_diff = min(self.collision_diffs)
        self.satellite_mass = self.primary_current_state.getMass()
        self.tca_time_lapse = self.ref_time.offsetFrom(new_time, UTC)
        
        current_pv = self.propag_utils.get_pv_from_state(self.primary_current_state)
        position_primary = current_pv[:3]
        velocity_primary = current_pv[3:]

        # add to the historical recordings
        self.hist_actions.append(action)
        self.hist_primary_states.append(copy.deepcopy(self.primary_current_kepl))
        self.hist_secondary_states.append(copy.deepcopy(self.secondary_current_kepl))
        self.hist_cartesian_positions.append(position_primary)  
        self.hist_cartesian_velocities.append(velocity_primary)
        self.hist_min_coll_dist.append(self.min_collision_diff)
        
        if self.time_step_idx == 1:
            hist_secondary_pv = copy.deepcopy(self.secondary_sat_states)
            self.hist_secondary_pv = [step for step in hist_secondary_pv]
        
        kepl_dist_from_target = self.compute_distance_from_target_region()
        kepl_dist_from_target_center = self.compute_distance_from_target_center()
        
        self.kepl_dist_from_target = [kepl_dist_from_target["sma"], kepl_dist_from_target["ecc"], kepl_dist_from_target["inc"], kepl_dist_from_target["argp"],kepl_dist_from_target["raan"]]
        self.kepl_dist_from_target_center = [kepl_dist_from_target_center["sma"], kepl_dist_from_target_center["ecc"], kepl_dist_from_target_center["inc"], kepl_dist_from_target_center["argp"],kepl_dist_from_target_center["raan"]]
        self.historical_distances_from_target_center.append(kepl_dist_from_target_center)

        # compute the reward
        reward = self._get_reward()

        # set the observation and the additional information
        observation = self._get_obs()
        info = self._get_info()

        # check if the current state indicates the termination of the episode
        terminated = self._is_done()
        truncated = self._is_truncated()
        
        if terminated or truncated:
            
            current_pv = self.propag_utils.get_pv_from_state(self.primary_current_state)
            position = current_pv[:3]
            self.final_distance = np.linalg.norm(position) 
            
            # to better visualization of results
            kepl_dist = self.compute_distance_from_target_region()
            kepl_dist["sma"] = kepl_dist["sma"]*1
            kepl_dist["ecc"] = kepl_dist["ecc"]* (10**6)
            kepl_dist["inc"] = kepl_dist["inc"]* (10**5)
            kepl_dist["argp"] = kepl_dist["argp"] * (10**5)
            kepl_dist["raan"] = kepl_dist["raan"]* (10**5)
            
            self.final_distance_from_target = kepl_dist

        return self._postprocess_state(observation), reward, terminated, truncated, info

    def reset(self, seed=None):
        
        self.episode_idx += 1
        self.use_perturbations = self.use_perturbations and self.curriculum_learning and  (self.current_level == self.levelling_system["max_level"])
        
        # update curriculum learning
        
        if self.curriculum_learning:
            
            self.update_curriculum_parameters()
            
        if self.use_perturbations:
            
            self.update_curriculum_parameters_perturbations()
            
        # We need the following line to seed self.np_random
        if self.reset_options is None:
            self.reset_options = DEFAULT_RESET_OPTIONS
        super().reset(seed=seed)

        # regenerate satellite object if required
        if self.reset_options["generate_sat"]:
            # generate satellite object
            
            self.satellite = sat_data_class.generate_random_sat_class(sma_min=6785000.0, sma_max=6850000.0,
                                                                      ecc_min=0.01, ecc_max=0.2,
                                                                      inc_min=20, inc_max=40,
                                                                      argp_min=-180, argp_max=180,
                                                                      raan_min=-180, raan_max=180,
                                                                      tran_min=-180, tran_max=180)
        if self.reset_options["random_target"]:
            self.random_target = True

        # reset the info states
        self.truncated = False
        self.returned_to_target_orbit = False
        self.collision_avoided = True
        self.fuel_used_perc = 0.0
        self.reward_contrib_ca = []
        self.reward_contrib_ret = []
        self.reward_contrib_ret_components = []
        self.reward_contrib_fuel = []
        self.reward_contrib_orbital = []
        self.fuel_used_perc_at_step = []
        self.total_reward = []

        # reset the reference time and the position of the satellite in the orbit
        if self.random_tran: 
            self.satellite.set_random_tran()
        ref_time_offset_days = self.np_random.uniform(-10.0, 10.0)
        self.ref_time = self.ref_time.shiftedBy(ref_time_offset_days * 24.0 * 3600.0)

        # re-instantiate the propagation and reward utilities classes
        if self.use_perturbations:
            self.propag_utils = propag_utils.PropagationUtilities(satellite=self.satellite, ref_time= self.ref_time,ref_frame=self.ref_frame, use_perturbations = self.use_perturbations, earth_degree = self.perturbations["earth_degree"], earth_order = self.perturbations["earth_order"], sc_area = self.satellite.area, drag_coefficient = self.perturbations["drag_coefficient"])
        else:
            self.propag_utils = propag_utils.PropagationUtilities(satellite=self.satellite, ref_time=self.ref_time, ref_frame=self.ref_frame)
        self.reward_utils = reward_utils.RewardUtils()

        # reset the time discretisation variables
        self.set_time_discretisation_variables()

        # set the initial orbits and states for the primary and secondary objects
        self.primary_init_kepl_orbit, self.primary_initial_orbit, primary_tca_state = (self.propag_utils.get_orbit_state_from_sat())
        self.secondary_initial_orbit, secondary_tca_state = self.set_orbit_state_for_secondary_object(primary_tca_state=primary_tca_state, secondary_mass=self.SECONDARY_SC_MASS)

        # set the propagators for the primary and secondary satellites
        self.primary_propagator = self.propag_utils.create_propagator(
                                                orbit=self.primary_init_kepl_orbit,
                                                sc_mass=self.satellite.mass,
                                                sc_area=self.satellite.area,
                                                sc_reflection=self.perturbations["reflection_idx"],
                                                sc_frame=self.ref_frame,
                                                earth_order=self.perturbations["earth_order"],
                                                earth_degree=self.perturbations["earth_degree"],
                                                use_perturbations=self.use_perturbations,
                                                int_min_step=self.INTEGRATOR_MIN_STEP,
                                                int_max_step=self.INTEGRATOR_MAX_STEP,
                                                int_err_threshold=self.INTEGRATOR_ERR_THRESHOLD,
                                                drag_coefficient = self.perturbations["drag_coefficient"],
                                                SRP = self.perturbations["SRP"],
                                                moon_att = self.perturbations["moon_att"],
                                                sun_att = self.perturbations["sun_att"])
        
        self.primary_keplerian_propagator = self.propag_utils.create_keplerian_propagator(orbit=self.primary_initial_orbit,sc_mass=self.satellite.mass)

        self.secondary_propagator = self.propag_utils.create_keplerian_propagator(orbit=self.secondary_initial_orbit, sc_mass=self.SECONDARY_SC_MASS)

        # set the initial states of the propagators
        primary_propagator_initial_date = self.primary_propagator.getInitialState().getDate()
        primary_keplerian_propagator_initial_date = self.primary_keplerian_propagator.getInitialState().getDate()
        secondary_propagator_initial_date = self.secondary_propagator.getInitialState().getDate()

        self.primary_initial_state = self.propag_utils.propagate_(propagator=self.primary_propagator, start_date=primary_propagator_initial_date, target_date=self.absolute_time_discretisation_primary[0])
        primary_collision_state = self.propag_utils.propagate_(propagator=self.primary_keplerian_propagator, start_date=primary_keplerian_propagator_initial_date, target_date=self.absolute_time_discretisation_secondary[0])
        self.secondary_initial_state = self.propag_utils.propagate_(propagator=self.secondary_propagator, start_date=secondary_propagator_initial_date, target_date=self.absolute_time_discretisation_secondary[0])

        # reset the initial state of the propagator
        self.primary_propagator.resetInitialState(self.primary_initial_state)
        self.secondary_propagator.resetInitialState(self.secondary_initial_state)

        # compute the spacecraft's states at the times of collision
        self.primary_sat_states, _ = self.propag_utils.propagate_sc_states(propagator=self.primary_keplerian_propagator, initial_state_for_reset=primary_collision_state, time_discretisation=self.absolute_time_discretisation_secondary, UTC=UTC)
        self.secondary_sat_states, _ = self.propag_utils.propagate_sc_states(propagator=self.secondary_propagator, initial_state_for_reset=self.secondary_initial_state, time_discretisation=self.absolute_time_discretisation_secondary, UTC=UTC)
                                                               
        # compute the deltas of the states at the times of collision
        self.collision_diffs = self.propag_utils.get_pv_diff_between_sequences_of_states(primary_sc_states=self.primary_sat_states,secondary_sc_states=self.secondary_sat_states)

        # set the current state of the primary satellite
        self.primary_current_state = self.primary_initial_state
        self.primary_initial_kepl_elements = copy.deepcopy(self.propag_utils.get_kepl_elem_from_state(self.primary_initial_state))

        # set the components of the initial observation
        self.primary_current_kepl = copy.deepcopy(self.propag_utils.get_kepl_elem_from_state(self.primary_initial_state))
        self.min_collision_diff = min(self.collision_diffs)
        self.tca_time_lapse = self.ref_time.offsetFrom(self.absolute_time_discretisation_primary[0], UTC)
        self.satellite_mass = self.primary_initial_state.getMass()

        # reset the records
        self._hist_actions = []
        self._hist_primary_states = [self.primary_current_kepl]
        self._hist_secondary_states = []
        self._hist_secondary_pv = [] 
        self.traj_secondary = []
        self._hist_kepl_elements = []
        self._hist_primary_at_collision_states = []
        self._hist_min_coll_dist = []
        
        self.final_distance_from_target = {}
        self.time_step_idx = 0
        self.initial_time_lapse = self.ref_time.offsetFrom(self.absolute_time_discretisation_primary[0], UTC)
        self.historical_distances_from_target_center = []
        self.steps_in_the_target_region = 0
        self.discretisation_count_secondary = 0
        
        current_pv = self.propag_utils.get_pv_from_state(self.primary_initial_state)
        position_primary = current_pv[:3]
        velocity_primary = current_pv[3:]


        self.hist_cartesian_positions = [position_primary]
        self.hist_cartesian_velocities = [velocity_primary]

        # get the orbital period and the indexes in the time discretisation corresponding to it
        orbital_period = self.primary_initial_orbit.getKeplerianPeriod()
        num_time_steps_for_period = int(orbital_period // self.PROPAGATION_TIME_STEP)
        self.time_step_idx_last_orbit = int((len(self.time_discretisation_primary) - 1) // 2) + num_time_steps_for_period
            
        # set the target region for the return to the orbit objective, based on the initial Keplerian elements of the primary satellite. The target region is defined as a range of values for each of the Keplerian elements around SCALED and SHIFTEDinitial values.
        
        self.generate_random_target_region()
        

        kepl_dist_from_target = self.compute_distance_from_target_region()  
        kepl_dist_from_target_center = self.compute_distance_from_target_center()
        
        self.kepl_dist_from_target = [kepl_dist_from_target["sma"], kepl_dist_from_target["ecc"], kepl_dist_from_target["inc"], kepl_dist_from_target["argp"],kepl_dist_from_target["raan"]]
        self.kepl_dist_from_target_center = [kepl_dist_from_target_center["sma"], kepl_dist_from_target_center["ecc"], kepl_dist_from_target_center["inc"], kepl_dist_from_target_center["argp"],kepl_dist_from_target_center["raan"]]
        self.historical_distances_from_target_center.append(kepl_dist_from_target_center)
        
        # set the observation and the additional information
        observation = self._get_obs()
        info = self._get_info()
        
        current_pv = self.propag_utils.get_pv_from_state(self.primary_current_state)
        position = current_pv[:3]

        return self._postprocess_state(observation), info

    def render(self):
        if self.rendering is True:
            
            sat_seq = np.array(self.hist_primary_states)
            debris_seq = self.secondary_kepl_states
            dt_minutes = int(self.PROPAGATION_TIME_STEP/ 60.0)
            plotter = plot_orbit.OrbitTransferPlotter(sat_kepler_seq= sat_seq, debris_kepler_seq=debris_seq, dt_minutes=dt_minutes)
            plotter.animate("Episode "+str(self.episode_idx)+".mp4")
            return None

    def close(self):
        return None

    def set_orbit_state_for_secondary_object(self, primary_tca_state: SpacecraftState, secondary_mass: float = SECONDARY_SC_MASS, uncertainty_multiplier: float = 10.0):
        
        # Get the position and velocity of the initial state of the primary object
        init_primary_pos = np.array(primary_tca_state.getPVCoordinates().getPosition().toArray())
        init_primary_vel = np.array(primary_tca_state.getPVCoordinates().getVelocity().toArray())

        # Get the position and velocity of the initial state of the secondary object
        # 1. Position - Get the position difference between the secondary and primary objects sampled from a normal
        # distribution, mean 0, std 1. Multiply it by 10, so the obtained value is in the order of 10 and add it to
        # each component of the pos vector of the primary.
        # 2. Velocity - Get the velocity difference between the secondary and primary objects sampled from a
        # normal distribution, mean 0, std 1. Multiply it by 10, so the obtained value is in the order of 10 and
        # add it to each component of the inverse of the vel vector of the primary. The reason for choosing the
        # inverse is to have a head-on-collision.
        
        init_secondary_pos = uncertainty_multiplier * self.np_random.standard_normal(3) + init_primary_pos
        init_secondary_vel = uncertainty_multiplier * self.np_random.standard_normal(3) + (-1.0 * init_primary_vel)

        # Create the orbit object of the secondary sat
        sec_pos_vec, sec_vel_vec = Vector3D(init_secondary_pos.tolist()), Vector3D(init_secondary_vel.tolist())
        sec_pv_coord = PVCoordinates(sec_pos_vec, sec_vel_vec)
        secondary_orbit_cart = CartesianOrbit(sec_pv_coord, self.ref_frame, self.ref_time, Constants.WGS84_EARTH_MU)
        secondary_sc_state = SpacecraftState(secondary_orbit_cart, secondary_mass)

        return secondary_orbit_cart, secondary_sc_state

    def set_time_discretisation_variables(self):
        
        # the orbit of the primary will be propagated for a number of days, discretised with the
        # time step (PROPAGATION_TIME_STEP), before and after the TCA
        # the orbit of the secondary will be propagated for an half of an orbital period approximately, which is
        # around 40.0 minutes, with the same time step, before and after the TCA
        
        primary_propagation_time_sec = self.PRIMARY_ORBIT_PROPAGATION_PERIOD * 24.0 * 60.0 * 60.0
        secondary_propagation_time_sec = self.SECONDARY_ORBIT_PROPAGATION_PERIOD * 60.0

        self.time_discretisation_primary = self.propag_utils.get_time_discretisation(step_duration=self.PROPAGATION_TIME_STEP, time_upper_bound=primary_propagation_time_sec)
        self.time_discretisation_secondary = self.propag_utils.get_time_discretisation(step_duration=self.PROPAGATION_TIME_STEP, time_upper_bound=secondary_propagation_time_sec)

        self.absolute_time_discretisation_primary = self.propag_utils.get_absolute_time_discretisation(self.time_discretisation_primary)
        self.absolute_time_discretisation_secondary = self.propag_utils.get_absolute_time_discretisation(self.time_discretisation_secondary)

    def normalise_kepl_elements(self, kepl_elements, target = False):
        
        if not target:
            sma, ecc, inc, argp, ran, tan = copy.deepcopy(kepl_elements)
            init_sma, init_ecc, init_inc, init_argp, init_ran, init_tan = copy.deepcopy(self.primary_initial_kepl_elements)
            sma_norm    = np.tanh((sma-init_sma)/self.normalization_param["sma"])
            ecc_norm    = np.tanh((ecc-init_ecc)/self.normalization_param["ecc"])
            inc_norm    = np.tanh(self.reward_utils.angle_diff_rad(inc, init_inc)/self.normalization_param["inc"])
            argp_norm = np.tanh(self.reward_utils.angle_diff_rad(argp,init_argp)/self.normalization_param["argp"])
            ran_norm = np.tanh(self.reward_utils.angle_diff_rad(ran,init_ran)/self.normalization_param["raan"])
            tan_norm = tan/np.pi
            
        else:
            sma, ecc, inc, argp, ran = copy.deepcopy(kepl_elements)
            sma_norm    = np.tanh(sma/self.normalization_dist_param["sma"])
            ecc_norm    = np.tanh(ecc/self.normalization_dist_param["ecc"])
            inc_norm    = np.tanh(inc/self.normalization_dist_param["inc"])
            argp_norm = np.tanh(argp/self.normalization_dist_param["argp"])
            ran_norm = np.tanh(ran/self.normalization_dist_param["raan"])
            
            return np.array([sma_norm, ecc_norm, inc_norm, argp_norm, ran_norm])
        
        return np.array([sma_norm, ecc_norm, inc_norm, argp_norm, ran_norm, tan_norm])

    def normalise_min_collision_distance(self, min_collision_distance):
        
        # the formula was tested empirically to bring the values between -1 and 1
        return np.array([np.log(min_collision_distance + 1.0 / self.COLLISION_MIN_DISTANCE) / 5.0])

    def normalise_tca_time_laps(self, tca_time_lapse):
        return np.array([tca_time_lapse / self.initial_time_lapse])

    def normalise_satellite_mass(self, satellite_mass):
        
        # the minimum mass is obtained by running a full episode with all the engines running at all times
        # this should be recalculated if the thrust value or thrust isp change
        
        satellite_mass_norm = self.reward_utils.min_max_norm(x=satellite_mass, min_x=99.99471837987426, max_x=self.primary_initial_state.getMass())
        return np.array([satellite_mass_norm])
    
    def _postprocess_state(self, state) -> torch.tensor:
        return torch.tensor(state, dtype=torch.float32).reshape(1,-1)
    
    def _preprocess_action(self, action):
        
        action = action.squeeze(0).numpy()

        if self.alg == 'PPO' or self.alg == 'REINFORCE':
            action = action * self.act_diff + self.act_min
        
        return action.tolist()
    
    
    def generate_random_target_region(self):
            
        if self.random_target:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(self.random_target_seed)

        sma  = self.primary_initial_kepl_elements[0]
        ecc  = self.primary_initial_kepl_elements[1]
        inc  = self.primary_initial_kepl_elements[2]
        argp = self.primary_initial_kepl_elements[3]
        raan = self.primary_initial_kepl_elements[4]

        random_scaler_1_sma = rng.uniform(-self.scaling_1["sma"], self.scaling_1["sma"])
        random_scaler_1_ecc = rng.uniform(-self.scaling_1["ecc"], self.scaling_1["ecc"])
        random_scaler_1_inc = rng.uniform(-self.scaling_1["inc"], self.scaling_1["inc"])
        random_scaler_1_argp = rng.uniform(-self.scaling_1["argp"], self.scaling_1["argp"])
        random_scaler_1_raan = rng.uniform(-self.scaling_1["raan"], self.scaling_1["raan"])

        random_scaler_2_sma = rng.uniform(-self.scaling_2["sma"], self.scaling_2["sma"])
        random_scaler_2_ecc = rng.uniform(-self.scaling_2["ecc"], self.scaling_2["ecc"])
        random_scaler_2_inc = rng.uniform(-self.scaling_2["inc"], self.scaling_2["inc"])
        random_scaler_2_argp = rng.uniform(-self.scaling_2["argp"], self.scaling_2["argp"])
        random_scaler_2_raan = rng.uniform(-self.scaling_2["raan"], self.scaling_2["raan"])

        random_scaler_1 = { "sma" : random_scaler_1_sma,
                            "ecc" : random_scaler_1_ecc,
                            "inc" : random_scaler_1_inc,
                            "argp": random_scaler_1_argp,
                            "raan": random_scaler_1_raan }

        random_scaler_2 = { "sma" : random_scaler_2_sma,
                            "ecc" : random_scaler_2_ecc,
                            "inc" : random_scaler_2_inc,
                            "argp": random_scaler_2_argp,
                            "raan": random_scaler_2_raan }


        target_sma = sma*(1.0 + rng.choice([-1, 1])*random_scaler_1["sma"]) + rng.choice([-1, 1])*random_scaler_2["sma"]
        target_ecc = ecc*(1.0 + rng.choice([-1, 1])*random_scaler_1["ecc"]) + rng.choice([-1, 1])*random_scaler_2["ecc"]
        target_inc = inc*(1.0 + rng.choice([-1, 1])*random_scaler_1["inc"]) + rng.choice([-1, 1])*random_scaler_2["inc"]
        target_argp = argp*(1.0 + rng.choice([-1, 1])*random_scaler_1["argp"]) + rng.choice([-1, 1])*random_scaler_2["argp"]
        target_raan = raan*(1.0 + rng.choice([-1, 1])*random_scaler_1["raan"]) + rng.choice([-1, 1])*random_scaler_2["raan"]

        target_bounds = {
                    "sma": [self.alpha["sma"] * abs(target_sma - sma),  self.alpha["sma"] * abs(target_sma - sma)],
                    "ecc": [self.alpha["ecc"] * abs(target_ecc - ecc), self.alpha["ecc"] * abs(target_ecc - ecc)],
                    "inc": [self.alpha["inc"] * abs(self.reward_utils.angle_diff_rad(target_inc, inc)), self.alpha["inc"] * abs(self.reward_utils.angle_diff_rad(target_inc, inc))],
                    "argp": [self.alpha["argp"] * abs(self.reward_utils.angle_diff_rad(target_argp , argp)), self.alpha["argp"] * abs(self.reward_utils.angle_diff_rad(target_argp , argp))],
                    "raan": [self.alpha["raan"] * abs(self.reward_utils.angle_diff_rad(target_raan , raan)), self.alpha["raan"] * abs(self.reward_utils.angle_diff_rad(target_raan , raan))]}

                
        target_keplerian_region = {"sma": [target_sma - target_bounds["sma"][0], target_sma + target_bounds["sma"][1]],     # meters
                    "ecc":  [target_ecc - target_bounds["ecc"][0], target_ecc + target_bounds["ecc"][1]],
                    "inc":  [target_inc - target_bounds["inc"][0], target_inc + target_bounds["inc"][1]],                    # deg -> rad
                    "argp": [target_argp - target_bounds["argp"][0], target_argp + target_bounds["argp"][1]],                # deg -> rad
                    "raan": [target_raan - target_bounds["raan"][0], target_raan + target_bounds["raan"][1]]}                # deg -> rad
        
        self.target_bounds = target_bounds
        self.target_center = {"sma": target_sma, "ecc": target_ecc,"inc": target_inc, "argp": target_argp, "raan": target_raan}
        self.target_keplerian_region = target_keplerian_region
        
        

    def interval_distance(self, x, lower, upper):
        
        if lower <= x <= upper:
            return 0.0
        
        if x < lower:
            return x-lower
        
        return x-upper
    
    def compute_distance_from_target_region(self):

        dist = { "sma": self.interval_distance(self.primary_current_kepl[0],self.target_keplerian_region["sma"][0],self.target_keplerian_region["sma"][1]),
                "ecc": self.interval_distance(self.primary_current_kepl[1],self.target_keplerian_region["ecc"][0],self.target_keplerian_region["ecc"][1]),
                "inc": self.reward_utils.angular_interval_distance(self.primary_current_kepl[2],self.target_keplerian_region["inc"][0],self.target_keplerian_region["inc"][1]),
                "argp": self.reward_utils.angular_interval_distance(self.primary_current_kepl[3],self.target_keplerian_region["argp"][0],self.target_keplerian_region["argp"][1]),
                "raan": self.reward_utils.angular_interval_distance(self.primary_current_kepl[4],self.target_keplerian_region["raan"][0],self.target_keplerian_region["raan"][1])}
        return dist
    
    def compute_distance_from_target_center(self):

        dist = { "sma": self.primary_current_kepl[0]-self.target_center["sma"],
                "ecc": self.primary_current_kepl[1]-self.target_center["ecc"],
                "inc": self.reward_utils.angle_diff_rad(self.primary_current_kepl[2],self.target_center["inc"]),
                "argp": self.reward_utils.angle_diff_rad(self.primary_current_kepl[3],self.target_center["argp"]),
                "raan": self.reward_utils.angle_diff_rad(self.primary_current_kepl[4],self.target_center["raan"])}
        return dist


    def update_curriculum_parameters(self):
        
        level = 100 - self.current_level
        curriculum_parameter = {kepl : self.max_enlargement_factor_curriculum[kepl]*level/100 for kepl in ["sma", "ecc", "inc", "argp", "raan"]}
            
        self.alpha["sma"] = self.initial_alpha["sma"] + curriculum_parameter["sma"]
        self.alpha["ecc"] = self.initial_alpha["ecc"] + curriculum_parameter["ecc"]
        self.alpha["inc"] = self.initial_alpha["inc"] + curriculum_parameter["inc"]
        self.alpha["argp"] = self.initial_alpha["argp"] + curriculum_parameter["argp"]
        self.alpha["raan"] = self.initial_alpha["raan"] + curriculum_parameter["raan"]
        
        
    def update_curriculum_parameters_perturbations(self, drag_improvement = False):

        if self.current_level_perturbations == 0:
            self.perturbations["earth_degree"] = 0
            self.perturbations["earth_order"] = 0

        if (self.current_level_perturbations >= 1 and self.current_level_perturbations < 23) and drag_improvement:
            self.perturbations["drag_coefficient"] += 0.1
            
        if self.current_level_perturbations == 24:
            self.perturbations["SRP"] = True
            
        if self.current_level_perturbations == 30:
            self.perturbations["sun_att"] = True
            
        if self.current_level_perturbations == 35:
            self.perturbations["moon_att"] = True
            
        if self.current_level_perturbations == 40:
            self.perturbations["sc_reflection_idx"] = np.random.uniform(0.8 * self.satellite.reflection_idx, 1.2 * self.satellite.reflection_idx)
            
        if self.current_level_perturbations == 45:  
            self.perturbations["earth_degree"] = 2
            self.perturbations["earth_order"] = 0
             
        if self.current_level_perturbations == 46:
            self.perturbations["earth_degree"] = 2
            self.perturbations["earth_order"] = 2
             
        if self.current_level_perturbations == 47:
            self.perturbations["earth_degree"] = 3
            self.perturbations["earth_order"] = 3
        
        if self.current_level_perturbations == 48:
            self.perturbations["earth_degree"] = 4
            self.perturbations["earth_order"] = 4
            
        if self.current_level_perturbations == 49:
            self.perturbations["earth_degree"] = 8
            self.perturbations["earth_order"] = 8
            
        if self.current_level_perturbations == 50:
            self.perturbations["earth_degree"] = 16
            self.perturbations["earth_order"] = 16

             
    def check_updates_curriculum(self, end_episode_idx):
        
        if self.curriculum_learning and self.truncated:
            self.current_exp += self.levelling_system['exp_gain']
                    
            if self.current_exp >= self.levelling_system['exp_to_new_level']:
                self.current_exp = 0
                self.current_level += 1
                self.update_curriculum_parameters()
                        
            if self.current_level >= self.levelling_system['max_level']:
                self.current_level = self.levelling_system['max_level']
                
        elif self.curriculum_learning and self.time_step_idx == end_episode_idx and not self.truncated:
            self.current_exp -= self.levelling_system['exp_loss']
            if self.current_exp < 0:
                self.current_exp = 0
              

    def check_updates_curriculum_perturbations(self,end_episode_idx):
        
        if self.use_perturbations and self.truncated:
            self.current_exp_perturbations += self.levelling_system_perturbations['exp_gain']
                    
            if self.current_exp_perturbations >= self.levelling_system_perturbations['exp_to_new_level']:
                self.current_exp_perturbations = 0
                self.current_level_perturbations += 1
                drag_improvement = False
                if self.current_level_perturbations > 0 and self.current_level_perturbations < 23:
                    drag_improvement = True
                self.update_curriculum_parameters_perturbations(drag_improvement)
                        
            if self.current_level_perturbations >= self.levelling_system_perturbations['max_level']:
                self.current_level_perturbations = self.levelling_system_perturbations['max_level']
                
        elif self.use_perturbations and self.time_step_idx == end_episode_idx and not self.truncated:
            self.current_exp_perturbations -= self.levelling_system_perturbations['exp_loss']
            if self.current_exp_perturbations < 0:
                self.current_exp_perturbations = 0

                
        
    @property
    def satellite(self):
        return self._satellite

    @satellite.setter
    def satellite(self, x):
        self._satellite = x

    @property
    def ref_time(self):
        return self._ref_time

    @ref_time.setter
    def ref_time(self, x):
        self._ref_time = x

    @property
    def ref_frame(self):
        return self._ref_frame

    @ref_frame.setter
    def ref_frame(self, x):
        self._ref_frame = x

    @property
    def use_perturbations(self):
        return self._use_perturbations

    @use_perturbations.setter
    def use_perturbations(self, x):
        self._use_perturbations = x

    @property
    def earth_degree(self):
        return self._earth_degree

    @earth_degree.setter
    def earth_degree(self, x):
        self._earth_degree = x

    @property
    def earth_order(self):
        return self._earth_order

    @earth_order.setter
    def earth_order(self, x):
        self._earth_order = x

    @property
    def primary_current_kepl(self):
        return self._primary_current_kepl
    
    @property
    def secondary_current_kepl(self):
        return self._secondary_current_kepl

    @primary_current_kepl.setter
    def primary_current_kepl(self, x):
        self._primary_current_kepl = x
    @secondary_current_kepl.setter
    def secondary_current_kepl(self, x):
        self._secondary_current_kepl = x

    @property
    def primary_current_state(self):
        return self._primary_current_state

    @primary_current_state.setter
    def primary_current_state(self, x):
        self._primary_current_state = x

    @property
    def primary_initial_orbit(self) -> CartesianOrbit:
        return self._primary_initial_orbit

    @primary_initial_orbit.setter
    def primary_initial_orbit(self, x):
        self._primary_initial_orbit = x

    @property
    def primary_initial_state(self):
        return self._primary_initial_state

    @primary_initial_state.setter
    def primary_initial_state(self, x):
        self._primary_initial_state = x

    @property
    def primary_init_kepl_orbit(self):
        return self._primary_init_kepl_orbit

    @primary_init_kepl_orbit.setter
    def primary_init_kepl_orbit(self, x):
        self._primary_init_kepl_orbit = x

    @property
    def secondary_initial_orbit(self):
        return self._secondary_initial_orbit

    @secondary_initial_orbit.setter
    def secondary_initial_orbit(self, x):
        self._secondary_initial_orbit = x

    @property
    def secondary_initial_state(self):
        return self._secondary_initial_state

    @secondary_initial_state.setter
    def secondary_initial_state(self, x):
        self._secondary_initial_state = x

    @property
    def time_discretisation_primary(self):
        return self._time_discretisation_primary

    @time_discretisation_primary.setter
    def time_discretisation_primary(self, x):
        self._time_discretisation_primary = x

    @property
    def time_discretisation_secondary(self):
        return self._time_discretisation_secondary

    @time_discretisation_secondary.setter
    def time_discretisation_secondary(self, x):
        self._time_discretisation_secondary = x

    @property
    def primary_propagator(self) -> NumericalPropagator:
        return self._primary_propagator

    @primary_propagator.setter
    def primary_propagator(self, x):
        self._primary_propagator = x

    @property
    def primary_keplerian_propagator(self) -> NumericalPropagator:
        return self._primary_keplerian_propagator

    @primary_keplerian_propagator.setter
    def primary_keplerian_propagator(self, x):
        self._primary_keplerian_propagator = x

    @property
    def collision_diffs(self):
        return self._collision_diffs

    @collision_diffs.setter
    def collision_diffs(self, x):
        self._collision_diffs = x

    @property
    def min_collision_diff(self):
        return self._min_collision_diff

    @min_collision_diff.setter
    def min_collision_diff(self, x):
        self._min_collision_diff = x

    @property
    def primary_initial_kepl_elements(self):
        return self._primary_initial_kepl_elements

    @primary_initial_kepl_elements.setter
    def primary_initial_kepl_elements(self, x):
        self._primary_initial_kepl_elements = x

    @property
    def secondary_propagator(self):
        return self._secondary_propagator

    @secondary_propagator.setter
    def secondary_propagator(self, x):
        self._secondary_propagator = x

    @property
    def primary_sc_state_sequence(self):
        return self._primary_sc_state_sequence

    @primary_sc_state_sequence.setter
    def primary_sc_state_sequence(self, x):
        self._primary_sc_state_sequence = x

    @property
    def initial_primary_sc_state_sequence(self):
        return self._initial_primary_sc_state_sequence

    @initial_primary_sc_state_sequence.setter
    def initial_primary_sc_state_sequence(self, x):
        self._initial_primary_sc_state_sequence = x

    @property
    def secondary_sc_state_sequence(self):
        return self._secondary_sc_state_sequence

    @secondary_sc_state_sequence.setter
    def secondary_sc_state_sequence(self, x):
        self._secondary_sc_state_sequence = x

    @property
    def tca_time_lapse(self):
        return self._tca_time_lapse

    @tca_time_lapse.setter
    def tca_time_lapse(self, x):
        self._tca_time_lapse = x

    @property
    def satellite_mass(self):
        return self._satellite_mass

    @satellite_mass.setter
    def satellite_mass(self, x):
        self._satellite_mass = x

    @property
    def hist_actions(self):
        return self._hist_actions

    @hist_actions.setter
    def hist_actions(self, x):
        self._hist_actions = x
        
    @property
    def hist_cartesian_positions(self):
        return self._hist_cartesian_positions

    @hist_cartesian_positions.setter
    def  hist_cartesian_positions(self, x):
        self._hist_cartesian_positions = x
        
    @property
    def hist_cartesian_velocities(self):
        return self._hist_cartesian_velocities

    @hist_cartesian_velocities.setter
    def hist_cartesian_velocities(self, x):
        self._hist_cartesian_velocities = x

    @property
    def hist_primary_states(self):
        return self._hist_primary_states
    @property
    def hist_secondary_states(self):
        return self._hist_secondary_states
    @property
    def hist_secondary_pv(self):
        return self._hist_secondary_pv

    @hist_primary_states.setter
    def hist_primary_states(self, x):
        self._hist_primary_states = x
        
    @hist_secondary_states.setter
    def hist_secondary_states(self, x):
        self._hist_secondary_states = x
        
    @hist_secondary_pv.setter
    def hist_secondary_pv(self, x):
        self._hist_secondary_pv = x

    @property
    def hist_kepl_elements(self):
        return self._hist_kepl_elements

    @hist_kepl_elements.setter
    def hist_kepl_elements(self, x):
        self._hist_kepl_elements = x

    @property
    def hist_primary_at_collision_states(self):
        return self._hist_primary_at_collision_states

    @hist_primary_at_collision_states.setter
    def hist_primary_at_collision_states(self, x):
        self._hist_primary_at_collision_states = x

    @property
    def hist_min_coll_dist(self):
        return self._hist_min_coll_dist

    @hist_min_coll_dist.setter
    def hist_min_coll_dist(self, x):
        self._hist_min_coll_dist = x

    @property
    def time_step_idx(self):
        return self._time_step_idx

    @time_step_idx.setter
    def time_step_idx(self, x):
        self._time_step_idx = x

    @property
    def time_step_idx_last_orbit(self):
        return self._time_step_idx_last_orbit

    @time_step_idx_last_orbit.setter
    def time_step_idx_last_orbit(self, x):
        self._time_step_idx_last_orbit = x

    @property
    def collision_avoided(self):
        return self._collision_avoided

    @collision_avoided.setter
    def collision_avoided(self, x):
        self._collision_avoided = x

    @property
    def returned_to_target_orbit(self):
        return self._returned_to_target_orbit

    @returned_to_target_orbit.setter
    def returned_to_target_orbit(self, x):
        self._returned_to_target_orbit = x

    @property
    def drifted_out_of_bounds(self):
        return self._drifted_out_of_bounds

    @drifted_out_of_bounds.setter
    def drifted_out_of_bounds(self, x):
        self._drifted_out_of_bounds = x

    @property
    def fuel_used_perc(self):
        return self._fuel_used_perc

    @fuel_used_perc.setter
    def fuel_used_perc(self, x):
        self._fuel_used_perc = x

    @property
    def absolute_time_discretisation_primary(self):
        return self._absolute_time_discretisation_primary

    @absolute_time_discretisation_primary.setter
    def absolute_time_discretisation_primary(self, x):
        self._absolute_time_discretisation_primary = x

    @property
    def absolute_time_discretisation_secondary(self):
        return self._absolute_time_discretisation_secondary

    @absolute_time_discretisation_secondary.setter
    def absolute_time_discretisation_secondary(self, x):
        self._absolute_time_discretisation_secondary = x

    @property
    def propag_utils(self):
        return self._propag_utils

    @propag_utils.setter
    def propag_utils(self, x):
        self._propag_utils = x

    @property
    def reward_utils(self):
        return self._reward_utils

    @reward_utils.setter
    def reward_utils(self, x):
        self._reward_utils = x

    @property
    def truncated(self):
        return self._truncated

    @truncated.setter
    def truncated(self, x):
        self._truncated = x
