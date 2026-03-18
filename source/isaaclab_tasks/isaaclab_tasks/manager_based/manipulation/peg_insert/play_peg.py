# play_peg.py

import argparse
from isaaclab.app import AppLauncher

# 1. Launch the App (MUST be done before other isaaclab imports)
# This handles the --headless and --livestream flags automatically
parser = argparse.ArgumentParser(description="Debug run for Peg Insertion Env")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 2. Standard Imports
import torch
from isaaclab.envs import ManagerBasedRLEnv

# 3. Import YOUR config file
# (Make sure peg_env_config.py is in the same folder)
from peg_cfg2 import PegInsertEnvCfg

def main():
    print("[INFO] Setting up environment config...")
    env_cfg = PegInsertEnvCfg()
    
    # OVERRIDES for testing:
    # Spawn 2 environments so you can see them side-by-side
    env_cfg.scene.num_envs = 2 
    env_cfg.scene.env_spacing = 2.0
    # Enable debug visualization (shows collision meshes, frames, etc.)
    env_cfg.scene.replicate_physics = False 

    print("[INFO] Building environment...")
    env = ManagerBasedRLEnv(cfg=env_cfg)

    print("[INFO] Resetting environment...")
    obs, _ = env.reset()

    # Simple Simulation Loop
    while simulation_app.is_running():
        # Generate random actions
        # Action shape: (num_envs, action_dim)
        # We multiply by 0.5 to make the movements smaller/safer for testing
        actions = torch.rand((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        actions = (actions * 2 - 1) * 0.5 
        
        # Step the environment
        obs, rew, terminated, truncated, info = env.step(actions)
        
        # Optional: Print observation shape to verify your sensors work image:\n {obs['policy']['image']}  \n
        if env.common_step_counter % 10 == 0:
            print("actions: ")
            print(actions)
            print(f"[Step {env.common_step_counter}] Obs:\n joint_pos:\n {obs['policy']['joint_pos']} \n joint_vel:\n {obs['policy']['joint_vel']} \n gripper_pos:\n {obs['policy']['gripper_pos']} \n ee_pose:\n {obs['policy']['eef_pose']} \n actions: \n {obs['policy']['actions']}")
            
        if env.common_step_counter % 100 == 0:
            print("-----------------ENV RESET-----------------")
            env.common_step_counter = 0
            env.reset()

    # Close
    env.close()

if __name__ == "__main__":
    main()