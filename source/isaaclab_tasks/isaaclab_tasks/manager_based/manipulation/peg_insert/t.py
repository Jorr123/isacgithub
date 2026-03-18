
import h5py
import numpy as np
import matplotlib.pyplot as plt
import glob
import os

# --- 1. Load Data (Same as before) ---
dataset_dir = "dataset_peg_insertion"
list_of_files = glob.glob(os.path.join(dataset_dir, "*.h5")) 

if not list_of_files:
    print(f"No .h5 files found in {dataset_dir}!")
    exit()

latest_file = max(list_of_files, key=os.path.getctime)

print(f"Inspecting file: {latest_file}")

# Load the entire episode into memory
with h5py.File(latest_file, "r") as f:
    images = f["observations/images"][:]
    actions = f["actions"][:]
    # proprio = f["observations/proprio"][:]
    # Metadata for context
    instruction = f.attrs.get("language_instruction", "Unknown Task")

# --- 2. Interactive Viewer ---
current_idx = 0
num_frames = len(images)

print(f"\n[INFO] Loaded {num_frames} frames.")
print("[INSTRUCTION] Use LEFT/RIGHT arrow keys to navigate. Close window to exit.")

# Setup the figure
fig, ax = plt.subplots(figsize=(10, 8))
plt.subplots_adjust(bottom=0.25) # Make room for text below if needed

# Initial Plot
img_display = ax.imshow(images[current_idx])
title_text = ax.set_title(f"Frame {current_idx}/{num_frames-1}\nAction: {actions[current_idx][:3].round(3)}")
# proprio_text = fig.text(0.5, 0.05, "", ha='center', fontsize=10, 
#                         bbox=dict(facecolor='white', alpha=0.8, boxstyle='round'))
ax.axis("off") # Hide axis ticks for cleaner view

def update_frame():
    """Updates the image and title based on current_idx"""
    # 1. Update Image Pixel Data (Faster than replotting)
    img_display.set_data(images[current_idx])
    
    # 2. Update Title
    action_str = str(actions[current_idx][:6].round(3)) # Show XYZ action
    gripper_str = f"{actions[current_idx][6]:.1f}"      # Show Gripper status
    ax.set_title(f"Frame {current_idx}/{num_frames-1} | Task: {instruction}\nAction(XYZ): {action_str} | Grip: {gripper_str}")
    # p = proprio[current_idx]
    # p_str = (f"Proprioception (State):\n"
    #          f"Pos: [{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}] | "
    #          f"Euler: [{p[3]:.3f}, {p[4]:.3f}, {p[5]:.3f}] | "
    #          f"Grip Width: {p[6]:.4f}")
    # proprio_text.set_text(p_str)
    # 3. Redraw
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

# Connect the keyboard event to the figure
fig.canvas.mpl_connect('key_press_event', on_key)

plt.show()