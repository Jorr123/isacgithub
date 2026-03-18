# run_openvla_eval.py
import argparse
import torch
import numpy as np
from isaaclab.app import AppLauncher
import imageio
import cv2

parser = argparse.ArgumentParser(description="OpenVLA Inference in Isaac Lab")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True 
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.envs import ManagerBasedRLEnv
import isaaclab.utils.math as math_utils
from stack_cfg import StackEnvCfg
from openvla_agent import OpenVLAPolicy 

def main():
    print("[INFO] Setting up Isaac Lab Environment...")
    env_cfg = StackEnvCfg()
    env_cfg.scene.num_envs = 1 
    env = ManagerBasedRLEnv(cfg=env_cfg)
    
    custom_path = "/data/openvla_data/pick_place_checkpoint25k_no_agg/pick_place"
   
    agent = OpenVLAPolicy(model_id=custom_path, quantize=True)
    print(f"OpenVLAPolicy is loaded")
   
    obs, _ = env.reset()
    
    # --- MODIFIED: CLI Input for the first episode ---
    print("\n" + "="*50)
    instruction = input("[Prompt] Enter robot instruction (or type 'quit' to exit): ")
    if instruction.lower() in ['quit', 'exit']:
        print("[INFO] Exiting before inference starts.")
        simulation_app.close()
        return
    print(f"[INFO] Using instruction: '{instruction}'")
    print("="*50 + "\n")

    video_writer = imageio.get_writer("/workspace/isaaclab/logs/pick_place_eval_command.mp4", fps=10)
    
    print(f"[INFO] Starting Inference...")
    curr_ep = 0
    curr_step = 0
    success_count = 0
    failure_count = 0
    MAX_EPISODES = 100
    
    while simulation_app.is_running():
        
        if curr_ep >= MAX_EPISODES:
            break
            
        image_tensor = obs["policy"]["image"][0] 
        if isinstance(image_tensor, torch.Tensor):
            image_np = image_tensor.cpu().numpy()
        else:
            image_np = image_tensor
            
        if image_np.dtype == np.float32 or image_np.max() <= 1.5:
             image_np = (image_np * 255).astype(np.uint8)

        # 1. Make a copy of the array so we don't accidentally modify the tensor's memory
        frame = image_np.copy() 
        
        # 2. Add a semi-transparent black rectangle at the top for text readability
        # (Optional, but highly recommended since your camera size is 224x224 and backgrounds vary)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (224, 25), (0, 0, 0), -1)
        # Blend the rectangle with the original frame (alpha=0.6)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # 3. Add the instruction text
        # Since the image is only 224px wide, a small font scale (0.35) is needed for long prompts
        cv2.putText(
            img=frame, 
            text=instruction, 
            org=(5, 15), # (x, y) coordinates from top-left
            fontFace=cv2.FONT_HERSHEY_SIMPLEX, 
            fontScale=0.35, 
            color=(255, 255, 255), # White text
            thickness=1, 
            lineType=cv2.LINE_AA
        )

        # Append the drawn frame to the video
        video_writer.append_data(frame)

        vla_action = agent.predict_action(image_np, instruction)
        
        action_tensor = torch.zeros((env.num_envs, 7), device=env.device)
        action_tensor[0, :3] = torch.tensor(vla_action[:3], device=env.device)
        action_tensor[0, 3:6] = torch.tensor(vla_action[3:6], device=env.device)
        
        vla_gripper = vla_action[6]
        if vla_gripper < 0.5:
            action_tensor[0, 6] = -1.0 # Close
        else:
            action_tensor[0, 6] = 1.0 # Open
    
        obs, rew, terminated, truncated, info = env.step(action_tensor)
        curr_step += 1
        
        if terminated.any() or truncated.any():
            print(f"curr ep: {curr_ep}")
            print(f"curr step: {curr_step}")
            curr_ep += 1

            is_success = terminated[0].item()
            is_timeout = truncated[0].item()

            if is_success:
                success_count += 1
                print(f"[Episode {curr_ep}/{MAX_EPISODES}] RESULT: SUCCESS!")
            elif is_timeout:
                failure_count += 1
                print(f"[Episode {curr_ep}/{MAX_EPISODES}] RESULT: Failure!")

            print("Resetting...")
            #env.reset()
            
            # --- MODIFIED: CLI Input for subsequent episodes ---
            if curr_ep < MAX_EPISODES:
                print("\n" + "="*50)
                instruction = input(f"[Prompt] Enter instruction for Episode {curr_ep + 1} (or 'quit' to exit): ")
                if instruction.lower() in ['quit', 'exit']:
                    print("[INFO] Exiting early by user request.")
                    break
                print(f"[INFO] New instruction set: '{instruction}'")
                print("="*50 + "\n")

    video_writer.close()
    env.close()

    print("\n=========================================")
    print(f"FINAL EVALUATION RESULTS:")
    print(f"Total Episodes: {curr_ep}")
    print(f"Successes:      {success_count}")
    print(f"Failures:       {failure_count}")
    
    # Added a quick zero-division check just in case you quit on episode 0
    if curr_ep > 0:
        print(f"Success Rate:   {(success_count/curr_ep)*100:.2f}%")
    else:
        print("Success Rate:   N/A")
    print("=========================================\n")

    print("[INFO] Closing Simulation App...")
    simulation_app.close()

if __name__ == "__main__":
    main()