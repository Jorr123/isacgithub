import h5py
import numpy as np
import matplotlib.pyplot as plt
import glob
import os


dataset_dir = "HDF5"
list_of_files = glob.glob(os.path.join(dataset_dir, "*.h5")) 

if not list_of_files:
    print(f"No .h5 files found in {dataset_dir}!")
    exit()

latest_file = max(list_of_files, key=os.path.getctime)
latest_file = "HDF5\episode_2235.h5"
print(f"Inspecting file: {latest_file}")


with h5py.File(latest_file, "r") as f:
    images = f["observations/images"][:]
    wrist_images = f["observations/wrist_images"][:] 
    actions = f["actions"][:]
    proprio = f["observations/proprio"][:]
  
    instruction = f.attrs.get("language_instruction", "Unknown Task")


current_idx = 0
num_frames = len(images)

print(f"\n[INFO] Loaded {num_frames} frames.")
print("[INSTRUCTION] Use LEFT/RIGHT arrow keys to navigate. Close window to exit.")


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 8)) 
plt.subplots_adjust(bottom=0.25) 


img_display = ax1.imshow(images[current_idx])
ax1.set_title("Static Camera (Global)")
ax1.axis("off")


wrist_display = ax2.imshow(wrist_images[current_idx])
ax2.set_title("Wrist Camera (Hand)")
ax2.axis("off")


title_text = fig.suptitle(f"Step {current_idx}/{num_frames-1}\nAction: {actions[current_idx][:3].round(3)}")
proprio_text = fig.text(0.5, 0.05, "", ha='center', fontsize=10, 
                        bbox=dict(facecolor='white', alpha=0.8, boxstyle='round'))

def update_frame():
    """Updates the images and text based on current_idx"""
  
    img_display.set_data(images[current_idx])
    # wrist_display.set_data(wrist_images[current_idx])
    

    action_str = str(actions[current_idx][:7].round(3))
    gripper_str = f"{actions[current_idx][6]:.1f}"

    p = proprio[current_idx]
    p_str = (f"Proprioception (State):"
             f"Pos: [{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}] | "
             f"Euler: [{p[3]:.3f}, {p[4]:.3f}, {p[5]:.3f}] | "
             f"Grip Width: {p[6]:.4f}")
    
    fig.suptitle(f"Step {current_idx}/{num_frames-1} | Task: {instruction}\nAction: {action_str}\n{p_str}")
    
    
    proprio_text.set_text(p_str)
    

    fig.canvas.draw_idle()

def on_key(event):
    """Handle key presses"""
    global current_idx
    if event.key == 'right':
        if current_idx < num_frames - 1:
            current_idx += 1
            update_frame()
    elif event.key == 'left':
        if current_idx > 0:
            current_idx -= 1
            update_frame()
    elif event.key == 'escape':
        plt.close()


fig.canvas.mpl_connect('key_press_event', on_key)


update_frame()

plt.show()