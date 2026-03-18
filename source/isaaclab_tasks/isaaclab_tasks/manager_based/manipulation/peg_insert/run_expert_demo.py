import argparse
from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Expert Demo for Peg Insertion")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Launch!
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch
import isaaclab.utils.math as math_utils  # <--- CRITICAL IMPORT FOR QUATERNIONS

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.markers.config import FRAME_MARKER_CFG
from data_recorder import DataRecorder



from peg_cfg2 import PegInsertEnvCfg

def main():
    print("[INFO] Setting up Expert Demo...")
    env_cfg = PegInsertEnvCfg()
    

    env_cfg.scene.num_envs = 1

    # env_cfg.events.reset_peg_position = None 
    
    env = ManagerBasedRLEnv(cfg=env_cfg)
    
    print("[INFO] Resetting environment...")
    obs, _ = env.reset()


    robot = env.scene["robot"]
    hole = env.scene["hole"]
    peg = env.scene["peg"]

    # marker_cfg = FRAME_MARKER_CFG.copy()
    # marker_cfg.markers["frame"].scale = (0.05, 0.05, 0.05) 
    # target_marker = VisualizationMarkers(marker_cfg)

    desired_euler = torch.tensor([0.0, 68.0, 90.0]) * 3.14159 / 180.0 # Convert to Radians
    recorder = DataRecorder(output_dir="dataset_peg_insertion_many", task_description="insert yellow peg into hole")
# Convert using Isaac Lab's standard 'XYZ' convention
    quat = math_utils.quat_from_euler_xyz(desired_euler[0], desired_euler[1], desired_euler[2])

    print("\n" + "="*40)
    print(f"FOR EULER (0, 68, 90), USE THIS QUATERNION:")
    print(f"rot=({quat[0]:.4f}, {quat[1]:.4f}, {quat[2]:.4f}, {quat[3]:.4f})")
    print("="*40 + "\n")
    print("[INFO] Starting Simulation Loop...")
    step_count = 0
    max_episodes = 5000
    curr_ep = 0
    while simulation_app.is_running():

        if curr_ep >= max_episodes:
            break

        hole_pos = hole.data.root_pos_w[0, :3].squeeze()
        peg_pos = peg.data.root_pos_w[0, : 3].squeeze()
      
        target_pos = hole_pos.clone()
        target_pos[2] += 0.0  

        hand_body_idx = robot.find_bodies("panda_hand")[0]
        hand_pos = robot.data.body_pos_w[0, hand_body_idx, :3].squeeze()
        hand_quat = robot.data.body_quat_w[0, hand_body_idx, :].squeeze() # Shape: (4,)

        error_vec = target_pos - hand_pos
        error_peg = target_pos - peg_pos
        
    
 
        action = torch.zeros((env.num_envs, 7), device=env.device)
        if step_count == 0:
            z_random = (torch.rand(1).item() * 0.01)
            if z_random < 0:
                z_random = z_random*-1
        
        if step_count < 1:
            action[0, :] = 0.0 
            action[0, 6] = -1.0
            # print("less")

        else:
        
            target_quat = torch.tensor([0.0, 1.0, 0.0, 0.0], device=env.device)

            quat_err = math_utils.quat_mul(target_quat, math_utils.quat_conjugate(hand_quat))
            

            rot_vec = math_utils.axis_angle_from_quat(quat_err)
 
            action[0, 3:6] = rot_vec * 0.6
            
            

            steps_since_start = step_count - 15
            ramp_factor = min(1.0, steps_since_start / 10.0) 
            
            

            xy_dist = torch.norm(error_vec[:2])
            alignment_tolerance = 0.0008  
            xy_peg = torch.norm(error_peg[:2])
            z_peg = peg_pos[2] - target_pos[2]
            # print(f"xy peg:{xy_peg}")
            # print(f"z peg:{z_peg}")


            base_gain = 0.6 if xy_dist > 0.05 else 0.4
            

            final_gain = base_gain * ramp_factor


            if xy_dist > alignment_tolerance:
                # Adaptive Gain: Move fast when far, slow when close
                gain = 0.6 if xy_dist > 0.05 else 0.35
                
                action[0, 0] = error_vec[0] * final_gain
                action[0, 1] = error_vec[1] * final_gain
   
                hover_z = target_pos[2] + 0.177 + z_random
                z_err = hover_z - hand_pos[2]
                action[0, 2] = z_err * 2.0 
                # print(f"phase 1 : {gain}")
                    
 
            else:
                # Stop XY movement to lock position
                action[0, 0] = 0.0
                action[0, 1] = 0.0
                # print("Phase 2")

                if hand_pos[2] > target_pos[2]:   #+0.15
                    action[0, 2] = -0.015 # Descent speed (15cm/s)
                else:
                    action[0, 2] = 0.0 # Arrived at bottom


            action[0, 6] = -1.0 



            alignment_noise = 0.0001  # 1.5cm jitter during approach
            insertion_noise = 0.000001  # Almost no jitter during insertion


            if xy_dist > alignment_tolerance:
                current_noise_std = alignment_noise
            else:
                current_noise_std = insertion_noise

          
            noise = torch.randn(3, device=env.device) * current_noise_std
            action[0, 0:3] += noise
                        

        # current_proprio = obs['policy']['proprio'][0]
        # print(current_proprio)
        
        
        

        # current_joints = robot.data.joint_pos[0] 

        # joint_names = robot.joint_names
        # joint_dict = {name: f"{val.item():.4f}" for name, val in zip(joint_names, current_joints)}


        # print("-" * 30)
        # print(f"STEP: {step_count}")
        # print(f"ROBOT ROOT POS: {robot.data.root_pos_w[0].tolist()}")
        # print(f"ROBOT ROOT QUAT (w,x,y,z): {robot.data.root_quat_w[0].tolist()}")
        # print(f"HAND POS: {hand_pos.tolist()}")
        # print(f"JOINT POSITIONS: {joint_dict}")
        # print("-" * 30)
        
        
        
                
        recorder.add_step(obs, action)
        
        obs, rew, terminated, truncated, info = env.step(action)
        
        
        step_count += 1
        if terminated.any() or truncated.any():
            print("[INFO] Episode done. Resetting...")

            recorder.save_episode(curr_ep)
            print(f"episode: {curr_ep}")
            curr_ep += 1
            step_count = 0
            #env.reset()


    env.close()

if __name__ == "__main__":
    main()