import argparse
import torch
import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Expert Demo for Pick and Place")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Launch!
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.utils.math as math_utils
from isaaclab.envs import ManagerBasedRLEnv
from data_recorder import DataRecorder
from stack_cfg import StackEnvCfg


RECORD_EVERY_N_STEPS = 3      
MAX_EPISODES         = 2500    
NOISE_APPROACH       = 0.008    
NOISE_INSERT         = 0.001    


def flush_camera_pipeline(env):
    """
    Feeds zero-velocity actions to let the camera rendering buffer 
    catch up to the physics teleports after a reset.
    """
    zero_action = torch.zeros((env.num_envs, 7), device=env.device)
    zero_action[:, 6] = 1.0 
    
    for _ in range(2):
        obs, _, _, _, _ = env.step(zero_action)
        
    return obs

def compute_expert_action(phase, wait_steps, step_count,
                           hand_pos, hand_quat, cube_pos, target_pos,
                           z_random, xy_random, device):
    """
    Returns the raw single-step expert action for the current phase.
    Orientation control is always applied.
    """
    action = torch.zeros(7, device=device)


    target_quat = torch.tensor([0.0, 1.0, 0.0, 0.0], device=device)
    quat_err = math_utils.quat_mul(target_quat, math_utils.quat_conjugate(hand_quat))
    rot_vec = math_utils.axis_angle_from_quat(quat_err)
    action[3:6] = rot_vec * 0.8

    dist_to_cube_xy   = torch.norm(cube_pos[:2]   - hand_pos[:2])
    dist_to_target_xy = torch.norm(target_pos[:2] - hand_pos[:2])

    if phase == 0:
   
        action[6] = 1.0   # open
        action[0:2] = (cube_pos[:2] - hand_pos[:2] + xy_random) * 2.0
        action[2]   = (cube_pos[2] + 0.15 + z_random - hand_pos[2]) * 2.0

    elif phase == 1:
   
        action[6]   = 1.0  
        action[0:2] = (cube_pos[:2] - hand_pos[:2]) * 3.0
        action[2]   = -0.05

    elif phase == 2:
     
        action[6]   = -1.0  # close
        action[0:3] = 0.0

    elif phase == 3:
  
        action[6]   = -1.0  
        action[0:2] = 0.0
        action[2]   = 0.06

    elif phase == 4:

        action[6]   = -1.0 
        action[0:2] = (target_pos[:2] - hand_pos[:2]) * 2.0
        action[2]   = (0.15 - hand_pos[2]) * 2.0

    elif phase == 5:
  
        action[6]   = -1.0 
        action[0:2] = (target_pos[:2] - hand_pos[:2]) * 3.0
        action[2]   = -0.04

    elif phase == 6:
  
        action[6]   = 1.0   
        action[0:3] = 0.0

    elif phase == 7:
       
        action[6] = 1.0
        action[2] = 0.05

  
    if phase in [0, 1, 4]:
        action[0:3] += torch.randn(3, device=device) * NOISE_APPROACH
    elif phase in [5]:
        action[0:3] += torch.randn(3, device=device) * NOISE_INSERT

    return action


def update_phase(phase, wait_steps, hand_pos, cube_pos, target_pos):
    """
    Evaluates whether to advance to the next phase.
    Returns (new_phase, new_wait_steps).
    """
    dist_to_cube_xy   = torch.norm(cube_pos[:2]   - hand_pos[:2])
    dist_to_target_xy = torch.norm(target_pos[:2] - hand_pos[:2])

    if phase == 0:
        if dist_to_cube_xy < 0.015 and abs((cube_pos[2] + 0.15) - hand_pos[2]) < 0.02:
            return 1, 0

    elif phase == 1:

        diff = abs(hand_pos[2] - cube_pos[2])
        if diff < 0.12:
            return 2, 0

    elif phase == 2:
        if wait_steps > 10:
            return 3, 0

    elif phase == 3:
        if hand_pos[2] > 0.15:
            return 4, 0

    elif phase == 4:
        if dist_to_target_xy < 0.015:
            return 5, 0

    elif phase == 5:

        diff = abs(hand_pos[2] - target_pos[2])
        if diff < 0.14:
            return 6, 0

    elif phase == 6:
        if wait_steps > 10:
            return 7, 0

    return phase, wait_steps


def main():
    print("[INFO] Setting up Expert Demo...")
    env_cfg = StackEnvCfg()
    env_cfg.scene.num_envs = 1
    env = ManagerBasedRLEnv(cfg=env_cfg)

    recorder = DataRecorder(
        output_dir="dataset_pick_place",
        task_description="pick up the green cube and place it on the red target"
    )

    print("[INFO] Resetting environment...")
    obs, _ = env.reset()

    obs = flush_camera_pipeline(env)

    robot  = env.scene["robot"]
    cube   = env.scene["cube"]
    target = env.scene["target"]

    print("[INFO] Starting Simulation Loop...")

    step_count = 0
    curr_ep    = 0
    saved_eps  = 0

    phase      = 0
    wait_steps = 0

  
    action_accumulator = torch.zeros(7, device=env.device)
    obs_at_window_start = obs  


    z_random  = torch.rand(1).item() * 0.02
    xy_random = torch.randn(2, device=env.device) * 0.005

    while simulation_app.is_running():
        if saved_eps >= MAX_EPISODES:
            break
      
        cube_pos   = cube.data.root_pos_w[0, :3].squeeze()
        target_pos = target.data.root_pos_w[0, :3].squeeze()

        hand_body_idx = robot.find_bodies("panda_hand")[0]
        hand_pos  = robot.data.body_pos_w[0, hand_body_idx, :3].squeeze()
        hand_quat = robot.data.body_quat_w[0, hand_body_idx, :].squeeze()


        single_action = compute_expert_action(
            phase, wait_steps, step_count,
            hand_pos, hand_quat, cube_pos, target_pos,
            z_random, xy_random, env.device
        )

    
        action_accumulator[:6] += single_action[:6]
        action_accumulator[6]   = single_action[6]


        action_tensor        = torch.zeros((env.num_envs, 7), device=env.device)
        action_tensor[0, :]  = single_action
        
        obs, rew, terminated, truncated, info = env.step(action_tensor)
        
    
        step_count += 1

        hand_pos  = robot.data.body_pos_w[0, hand_body_idx, :3].squeeze()
        cube_pos  = cube.data.root_pos_w[0, :3].squeeze()
        target_pos = target.data.root_pos_w[0, :3].squeeze()

        if phase in [2, 6]:
            wait_steps += 1

        new_phase, new_wait = update_phase(phase, wait_steps, hand_pos, cube_pos, target_pos)
        phase      = new_phase
        wait_steps = new_wait

    
        if step_count % RECORD_EVERY_N_STEPS == 0:
            recorder.add_step(obs_at_window_start, action_accumulator.unsqueeze(0))

            action_accumulator  = torch.zeros(7, device=env.device)
            obs_at_window_start = obs

        if terminated.any() or truncated.any():
            is_success = terminated[0].item()

            if is_success:
            
                if step_count % RECORD_EVERY_N_STEPS != 0:
                     recorder.add_step(obs_at_window_start, action_accumulator.unsqueeze(0))
                
                recorder.save_episode(saved_eps)
                saved_eps += 1
                print(f"[Episode {curr_ep}] SUCCESS → saved as episode {saved_eps - 1}  "
                      f"(total saved: {saved_eps}/{MAX_EPISODES})")
            else:
                recorder.reset_buffers()
                print(f"[Episode {curr_ep}] TIMEOUT — discarded.")

      
            curr_ep   += 1
            step_count = 0
            phase      = 0
            wait_steps = 0
            action_accumulator  = torch.zeros(7, device=env.device)

           
            obs, _ = env.reset()
            obs = flush_camera_pipeline(env)
            obs_at_window_start = obs

    
            z_random  = torch.rand(1).item() * 0.02
            xy_random = torch.randn(2, device=env.device) * 0.005

    env.close()
    print(f"\n[INFO] Done. Saved {saved_eps} successful episodes to 'dataset_pick_place/'.")


if __name__ == "__main__":
    main()
