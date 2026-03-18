import argparse
import torch
import numpy as np
import cv2
import imageio
import h5py  # <--- Replaced tensorflow_datasets

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Image forced inference test with HDF5")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.envs import ManagerBasedRLEnv
from peg_cfg2 import PegInsertEnvCfg
from openvla_agent import OpenVLAPolicy

def main():
    print("[INFO] Setting up env")
    env_cfg = PegInsertEnvCfg()
    env_cfg.scene.num_envs = 1
    env = ManagerBasedRLEnv(cfg=env_cfg)
    custom_path = "/data/openvla_data/openvla_checkpoint_5k/peg_insertion"
    print("[INFO] Load OpenVLA base agent")
    agent = OpenVLAPolicy(model_id=custom_path, quantize=False)

    # 1. Load the HDF5 file
    HDF5_PATH = "/data/openvla_data/peg_expert_episode.h5"  # Ensure this is in your /workspace folder
    print(f"[INFO] Loading data from {HDF5_PATH}")
    
    with h5py.File(HDF5_PATH, 'r') as f:
        expert_images = f['images'][:]
        expert_actions = f['actions'][:]
        # Fetch the instruction we saved during conversion, fallback to default if missing
        instruction = f.attrs.get('instruction', "pick up the object")

    print(f"[INFO] Using Instruction: '{instruction}'")

    obs, _ = env.reset()
    video_writer = imageio.get_writer("/workspace/isaaclab/logs/peg_forcing_test.mp4", fps=10)

    print(f"[INFO] Starting inference for {len(expert_images)} steps")
    total_l1 = 0.0
    steps_eval = 0
    for step_count in range(len(expert_images)):
        if not simulation_app.is_running():
            break

        # 3. Get the PERFECT Image directly from the HDF5 array
        expert_img = expert_images[step_count]
        expert_action = expert_actions[step_count] 
        
        # 4. Feed the EXPERT Image to the model to predict the action
        vla_action = agent.predict_action(expert_img, instruction)
        
        # --- Visualization setup ---
        expert_img_resized = cv2.resize(expert_img, (224, 224))
        isaac_tensor = obs["policy"]["image"][0]
        
        if isinstance(isaac_tensor, torch.Tensor):
            isaac_img = isaac_tensor.cpu().numpy()
        else:
            isaac_img = isaac_tensor
            
        if isaac_img.dtype == np.float32 or isaac_img.max() <= 1.5:
             isaac_img = (isaac_img * 255).astype(np.uint8)
             
        combined_img = np.concatenate((isaac_img, expert_img_resized), axis=1)
        cv2.putText(combined_img, "Isaac Sim Output", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(combined_img, "Dataset Input", (224 + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        video_writer.append_data(combined_img)
        
        # 5. Feed the PREDICTED action straight into Isaac Lab
        action_tensor = torch.zeros((env.num_envs, 7), device=env.device)
        action_tensor[0, :3] = torch.tensor(vla_action[:3], device=env.device)
        action_tensor[0, 3:6] = torch.tensor(vla_action[3:6], device=env.device)
        
        if vla_action[6] < 0.5:
            action_tensor[0, 6] = -1.0
        else:
            action_tensor[0, 6] = 1.0 
            
        action_diff = np.abs(vla_action[:6] - expert_action[:6])
        mean_error = np.mean(action_diff)

        total_l1 += mean_error
        steps_eval += 1
        
        # Print a clean, rounded comparison
        print(f"--- Step {step_count} ---")
        print(f"VLA Action:    {np.round(vla_action, 4)}")
        print(f"Expert Action: {np.round(expert_action, 4)}")
        print(f"L1 Error:      {mean_error:.4f}\n")
        
        obs, rew, terminated, truncated, info = env.step(action_tensor)
        
        if terminated.any() or truncated.any():
            print("Episode ended.")
            break
    

    average_l1 = total_l1/steps_eval
    print("\n=========================================")
    print(f"FINAL EVALUATION RESULTS:")
    print(f"Average L1 Error:      {average_l1:.4f}")
    print("=========================================\n")

    video_writer.close()
    env.close()
    simulation_app.close()
    print("[INFO] Test complete. Check /workspace/isaaclab/logs/teacher_forcing_test.mp4")

if __name__ == "__main__":
    main()