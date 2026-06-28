import numpy as np
import math

from org.orekit.orbits import KeplerianOrbit


class RewardUtils:

    # Constants definition
    COLLISION_AVOIDANCE_NORM_TERM = 1e-2
    RETURN_FAILURE_NORM_TERM = 1e-3
    MAX_PUNISHMENT_RETURN = 5.0
    BOUNDARY_EXIT_NORM_TERM = 1e-3
    MAX_PUNISHMENT_OUT_BOUND = 10
    FUEL_USED_NORM_TERM = 1000.0 # originally 10000.0

    # Orbital differences allowed between the initial orbit and final orbit
    
    MAX_SMA_DIFF_REGION = 8.0  # meters
    MAX_ECC_DIFF_REGION = 5*1e-7
    MAX_INC_DIFF_REGION = np.deg2rad(0.00011)  # deg -> rad
    MAX_ARGP_DIFF_REGION = np.deg2rad(0.00011)  # deg -> rad
    MAX_RAAN_DIFF_REGION = np.deg2rad(0.00011)  # deg ->rad
    
    MAX_SMA_DIFF = 2000.0      # 2 km
    MAX_ECC_DIFF = 0.005
    MAX_INC_DIFF = np.deg2rad(1.0)
    MAX_PAR_DIFF = np.deg2rad(1.0)
    MAX_RAN_DIFF = np.deg2rad(1.0)
    
    _penalty_LEO = -0.05
    tau = 200                # for final reward in case of succeful return to the target
    reward_for_return = 0.10001
    
    # reward weights
    
    wa = 1e-2
    we = 2 * 1e5
    wi = 2 * 1e4
    wpa = 2 * 1e4
    wran = 2 * 1e4
    
    # reward scaling for the distance from the target region
    
    wa_region   = 0.1
    we_region  =  0.1
    wi_region   = 0.1
    wpa_region  = 0.1
    wran_region = 0.1
    
    wa_gaussian = 0.25*(10**4)
    we_gaussian = 4*(10**-13) # originally 6
    wi_gaussian = 2.5*(10**-11)
    wpa_gaussian = 2*(10**-11)
    wran_gaussian = 2.5*(10**-11) # originally 1.7
    
    
    # reward scaling for the progress towards the target region
    
    wsma_v = 0.265   # originally 0.025, then 0.035, 0.665
    we_v = 7* (10**5)
    wi_v = 1000* (10**4)  # originally 800
    wargp_v = 2* (10**4)  # originally 2
    wran_v = 400* (10**4)  # originally 800

    def __init__(self):
        pass

    
    def angle_inside(self, x, a, b):
        return np.sin(x-a)*np.sin(b-x) >= 0
            
    def angular_interval_distance(self, x, a, b):
            
        x = np.arctan2(np.sin(x), np.cos(x))
        a = np.arctan2(np.sin(a), np.cos(a))
        b = np.arctan2(np.sin(b), np.cos(b))

        if self.angle_inside(x, a, b):
            return 0.0
            
        da = np.arctan2(np.sin(x-a), np.cos(x-a))
        db = np.arctan2(np.sin(x-b), np.cos(x-b))

        return min(da, db, key = abs)
    
    @staticmethod
    
    def get_diff_between_kepl_elem(kepl_orbit_1: KeplerianOrbit, kepl_orbit_2: KeplerianOrbit):

        # get the differences between keplerian elements
        sma_diff = kepl_orbit_1.getA() - kepl_orbit_2.getA()
        ecc_diff = kepl_orbit_1.getE() - kepl_orbit_2.getE()
        inc_diff = kepl_orbit_1.getI() - kepl_orbit_2.getI()
        par_diff = kepl_orbit_1.getPerigeeArgument() - kepl_orbit_2.getPerigeeArgument()
        ran_diff = kepl_orbit_1.getRightAscensionOfAscendingNode() - kepl_orbit_2.getRightAscensionOfAscendingNode()

        return sma_diff, ecc_diff, inc_diff, par_diff, ran_diff

    def compare_kepl_orbits(self, kepl_orbit_1: KeplerianOrbit, kepl_orbit_2: KeplerianOrbit):
        
        sma_diff, ecc_diff, inc_diff, par_diff, ran_diff = self.get_diff_between_kepl_elem(kepl_orbit_1, kepl_orbit_2)
        reward = 0

        if abs(sma_diff) > self.MAX_SMA_DIFF:
            reward -= self.wa * abs(sma_diff)
        if abs(ecc_diff) > self.MAX_ECC_DIFF:
            reward -= self.we * abs(ecc_diff)
        if abs(inc_diff) > self.MAX_INC_DIFF:
            reward -= self.wi * abs(inc_diff)
        if abs(par_diff) > self.MAX_PAR_DIFF:
            reward -= self.wpa * abs(par_diff)
        if abs(ran_diff) > self.MAX_RAN_DIFF:
            reward -= self.wran * abs(ran_diff)

        return reward

    def compute_reward_for_orbit_return(self, current_kepl_elem: np.array, initial_kepl_elem: np.array):
        local_reward = 0
        a_d, e_d, i_d, pa_d, ra_d, _ = current_kepl_elem - initial_kepl_elem
        pa_d = min(abs(current_kepl_elem[3] - initial_kepl_elem[3]), abs(2 * np.pi - abs(current_kepl_elem[3] - initial_kepl_elem[3])))
        if abs(a_d) > self.MAX_SMA_DIFF:
            local_reward -= min(self.wa * abs(a_d), 0.3)
        if abs(e_d) > self.MAX_ECC_DIFF:
            local_reward -= min(self.we * abs(e_d), 0.3)
        if abs(i_d) > self.MAX_INC_DIFF:
            local_reward -= min(self.wi * abs(i_d), 0.3)
        if abs(pa_d) > self.MAX_PAR_DIFF:
            local_reward -= min(self.wpa * abs(pa_d), 0.2)
        if abs(ra_d) > self.MAX_RAN_DIFF:
            local_reward -= min(self.wran * abs(ra_d), 0.2)

        return local_reward
    
    def compute_reward_for_orbit_target(self, current_kepl_elem: np.array, target_region: np.array, current_dist, previous_dist):
        
        local_reward = 0
        target = 0
        reward_final = {"sma": 0.0, "ecc": 0.0, "inc": 0.0, "argp": 0.0, "raan": 0.0}
        
        for i, kepl in enumerate(["sma","ecc","inc","argp","raan"]):
            
            lower = target_region[kepl][0]
            upper = target_region[kepl][1]
            current = current_kepl_elem[i]
            
            if kepl in ["sma", "ecc"]:
                
                        
                if current < lower:
                    region_dist = current - lower
        
                elif current > upper:
                    region_dist = current - upper
                else:
                    region_dist = 0.0
                    target += 1
            
            if kepl in ["inc", "argp", "raan"]:

                region_dist = self.angular_interval_distance(current, lower, upper)

                if region_dist == 0.0:   # inside the target region

                    target += 1
                
            # Gaussian reward shaping for each element, with a maximum reward of 0.1 for each element when the current value is within the target region
            center_dist = current_dist[kepl]
            
            match kepl:
                case "sma":
                    if abs(region_dist) > self.MAX_SMA_DIFF_REGION:
                        norm_sma = (center_dist**2) / (self.wa_gaussian)
                        reward_sma = np.exp(-(norm_sma))
                        reward_sma_final = self.wa_region * reward_sma
                        local_reward += reward_sma_final
                        reward_final["sma"] += reward_sma_final
                        
                        if current_dist is not None and previous_dist is not None:
                            
                            reward_progress_sma = (abs(previous_dist["sma"]) - abs(current_dist["sma"])) * self.wsma_v
                            local_reward += reward_progress_sma
                            reward_final["sma"] += reward_progress_sma
                            #print("reward_progress_sma:", reward_progress_sma)

                        #print("reward_sma:", reward_sma_final)
                    else:
                        local_reward += self.reward_for_return
                        reward_final["sma"] = self.reward_for_return
                        
                case "ecc":
                    if abs(region_dist) > self.MAX_ECC_DIFF_REGION:
                        norm_ecc = (center_dist**2) / (self.we_gaussian)
                        reward_ecc = np.exp(-(norm_ecc))
                        reward_ecc_final = self.we_region * reward_ecc
                        local_reward += reward_ecc_final
                        reward_final["ecc"] += reward_ecc_final
                        #print("reward_ecc:", reward_ecc_final)
                                                
                        if current_dist is not None and previous_dist is not None:
                            
                            reward_progress_ecc = (abs(previous_dist["ecc"]) - abs(current_dist["ecc"])) * self.we_v
                            local_reward += reward_progress_ecc
                            reward_final["ecc"] += reward_progress_ecc
                            #print("reward_progress_ecc:", reward_progress_ecc)
                    else:
                        local_reward += self.reward_for_return
                        reward_final["ecc"] = self.reward_for_return
                        
                case "inc":
                    if abs(region_dist) > self.MAX_INC_DIFF_REGION:
                        norm_inc = (center_dist**2) / (self.wi_gaussian)
                        reward_inc = np.exp(-(norm_inc))
                        reward_inc_final = self.wi_region * reward_inc
                        local_reward += reward_inc_final
                        reward_final["inc"] += reward_inc_final
                        #print("reward_inc:", reward_inc_final)
                
                        if current_dist is not None and previous_dist is not None:
                            
                            reward_progress_inc = (abs(previous_dist["inc"]) - abs(current_dist["inc"])) * self.wi_v
                            local_reward += reward_progress_inc
                            reward_final["inc"] += reward_progress_inc
                            #print("reward_progress_inc:", reward_progress_inc)
                    else:
                        local_reward += self.reward_for_return
                        reward_final["inc"] = self.reward_for_return
                        
                case "argp":
                    if abs(region_dist) > self.MAX_ARGP_DIFF_REGION:
                        norm_par = (center_dist**2) / (self.wpa_gaussian)
                        reward_par = np.exp(-(norm_par))
                        reward_par_final = self.wpa_region * reward_par
                        local_reward += reward_par_final
                        reward_final["argp"] += reward_par_final
                        #print("reward_par:", reward_par_final)
                        
                        if current_dist is not None and previous_dist is not None:
                            
                            reward_progress_argp = (abs(previous_dist["argp"]) - abs(current_dist["argp"])) * self.wargp_v
                            local_reward += reward_progress_argp
                            reward_final["argp"] += reward_progress_argp
                            #print("reward_progress_argp:", reward_progress_argp)
                    else:
                        local_reward += self.reward_for_return
                        reward_final["argp"] = self.reward_for_return
                        
                case "raan":
                    if abs(region_dist) > self.MAX_RAAN_DIFF_REGION:
                        norm_ran = (center_dist**2) / (self.wran_gaussian)
                        reward_ran = np.exp(-(norm_ran))
                        reward_ran_final = self.wran_region * reward_ran
                        local_reward += reward_ran_final
                        reward_final["raan"] += reward_ran_final
                        #print("reward_ran:", reward_ran_final)
                        
                        if current_dist is not None and previous_dist is not None:
                            
                            reward_progress_ran = (abs(previous_dist["raan"]) - abs(current_dist["raan"])) * self.wran_v
                            local_reward += reward_progress_ran
                            reward_final["raan"] += reward_progress_ran
                            #print("reward_progress_ran:", reward_progress_ran)
                    else:
                        local_reward += self.reward_for_return
                        reward_final["raan"] = self.reward_for_return

        if target == len(target_region):
            
            return 1.0, reward_final
        
        return local_reward, reward_final
    
                
    
    def penalty_LEO(self):
        return self._penalty_LEO
    
    def angle_diff_rad(self,a, b):
        return np.arctan2(np.sin(a - b),np.cos(a - b))

    @staticmethod
    def compute_sequence_of_distances_between_state_seq(primary_sc_state_seq: np.array,
                                                        secondary_sc_state_seq: np.array) -> np.array:
        seq_of_distances = []
        for idx, orb_pos_primary in enumerate(primary_sc_state_seq):
            seq_of_distances.append(np.linalg.norm(orb_pos_primary - secondary_sc_state_seq[idx]))

        return np.array(seq_of_distances)

    @staticmethod
    def compute_dist_between_states(primary_sc_state: np.array,
                                    secondary_sc_state: np.array) -> float:
        return np.linalg.norm(primary_sc_state - secondary_sc_state)

    @staticmethod
    def min_max_norm(x, min_x, max_x):
        return (x - min_x)/(max_x - min_x)
