import numpy as np
import matplotlib.pyplot as plt
from threeplotuav import scatter_plot
import os
import glob
import re

# Close all previous windows
plt.close('all')

# --- 1. CONFIGURATION ---
# Use raw string (r'...') to avoid path issues on Windows
data_dir = r'D:\2025.6.16.3\MAPPO_MPE_3_simple\on-policy-main\onpolicy\scripts\results\MPE\simple_spread\rmappo\check\run10\best_trajectories\moving'

# Visualization scaling factor
change_num = 6

# Save options
save = [1,  # Save PNG? (0=No, 1=Yes)
        1]  # Save GIF? (0=No, 1=Yes) - Set to 1 to generate the animation

# --- 2. AUTOMATIC METADATA DETECTION ---
print(f"Loading data from: {data_dir}")

# Find all folders starting with 'rank'
episode_folders = [f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f)) and f.startswith('rank')]


# Sort them by rank (rank1, rank2, ...)
def extract_rank(name):
    match = re.search(r'rank(\d+)', name)
    return int(match.group(1)) if match else 999


episode_folders.sort(key=extract_rank)

actual_episodes_saved = len(episode_folders)

if actual_episodes_saved == 0:
    print("Error: No 'rank' folders found in the specified directory!")
    print("Please check if the path is correct and training has finished.")
    exit()

print(f"Found {actual_episodes_saved} episodes: {episode_folders}")

# Infer Agent/Landmark counts from the first folder
first_folder_path = os.path.join(data_dir, episode_folders[0])
agent_files = glob.glob(os.path.join(first_folder_path, "agent_place_*.npy"))
landmark_files = glob.glob(os.path.join(first_folder_path, "landmark_place_*.npy"))

num_agent = len(agent_files)
num_landmark = len(landmark_files)

# Infer Episode Length from the first file
if num_agent > 0:
    sample_data = np.load(agent_files[0], allow_pickle=True)
    episode_length = sample_data.shape[0]
else:
    print("Error: No agent data found!")
    exit()

print(f"Detected Metadata: Agents={num_agent}, Landmarks={num_landmark}, Length={episode_length}")

# --- 3. DATA LOADING ---
# Prepare dictionaries
red_x, red_y, red_z, red_yaw, red_phi = {}, {}, {}, {}, {}
blue_x, blue_y, blue_z, blue_yaw, blue_phi = {}, {}, {}, {}, {}

# Initialize arrays with NaN (Not a Number) to prevent jump-to-zero artifacts
for i in range(num_agent):
    red_x[i + 1] = np.full((actual_episodes_saved, episode_length), np.nan)
    red_y[i + 1] = np.full((actual_episodes_saved, episode_length), np.nan)
    red_z[i + 1] = np.full((actual_episodes_saved, episode_length), np.nan)
    red_yaw[i + 1] = np.full((actual_episodes_saved, episode_length), np.nan)
    red_phi[i + 1] = np.full((actual_episodes_saved, episode_length), np.nan)

for i in range(num_landmark):
    blue_x[i + 1] = np.full((actual_episodes_saved, episode_length), np.nan)
    blue_y[i + 1] = np.full((actual_episodes_saved, episode_length), np.nan)
    blue_z[i + 1] = np.full((actual_episodes_saved, episode_length), np.nan)
    blue_yaw[i + 1] = np.full((actual_episodes_saved, episode_length), np.nan)
    blue_phi[i + 1] = np.full((actual_episodes_saved, episode_length), np.nan)

# Load data from each rank folder
for idx, folder_name in enumerate(episode_folders):
    episode_dir = os.path.join(data_dir, folder_name)
    print(f"Loading Episode {idx + 1}: {folder_name}")

    # Load Agents
    for i in range(num_agent):
        try:
            agent_place = np.load(os.path.join(episode_dir, f'agent_place_{i + 1}.npy'), allow_pickle=True)
            agent_theta = np.load(os.path.join(episode_dir, f'agent_theta_{i + 1}.npy'), allow_pickle=True)
            agent_phi = np.load(os.path.join(episode_dir, f'agent_phi_{i + 1}.npy'), allow_pickle=True)

            # Handle potential shape mismatch if some episodes are shorter
            current_len = agent_place.shape[0]
            limit = min(current_len, episode_length)

            red_x[i + 1][idx, :limit] = agent_place[:limit, 0]
            red_y[i + 1][idx, :limit] = agent_place[:limit, 1]
            red_z[i + 1][idx, :limit] = agent_place[:limit, 2]
            red_yaw[i + 1][idx, :limit] = agent_theta[:limit]
            red_phi[i + 1][idx, :limit] = agent_phi[:limit]
        except Exception as e:
            print(f"  Warning: Could not load Agent {i + 1} in {folder_name}: {e}")

    # Load Landmarks
    for i in range(num_landmark):
        try:
            landmark_place = np.load(os.path.join(episode_dir, f'landmark_place_{i + 1}.npy'), allow_pickle=True)
            landmark_theta = np.load(os.path.join(episode_dir, f'landmark_theta_{i + 1}.npy'), allow_pickle=True)
            landmark_phi = np.load(os.path.join(episode_dir, f'landmark_phi_{i + 1}.npy'), allow_pickle=True)

            current_len = landmark_place.shape[0]
            limit = min(current_len, episode_length)

            blue_x[i + 1][idx, :limit] = landmark_place[:limit, 0]
            blue_y[i + 1][idx, :limit] = landmark_place[:limit, 1]
            blue_z[i + 1][idx, :limit] = landmark_place[:limit, 2]
            blue_yaw[i + 1][idx, :limit] = landmark_theta[:limit]
            blue_phi[i + 1][idx, :limit] = landmark_phi[:limit]
        except Exception as e:
            print(f"  Warning: Could not load Landmark {i + 1} in {folder_name}: {e}")

# --- 4. PLOTTING ---
print("Data loaded successfully. Starting visualization...")
scatter_plot(red_x, red_y, red_z, red_yaw, red_phi,
             blue_x, blue_y, blue_z, blue_yaw, blue_phi,
             episode_length, num_agent, num_landmark, actual_episodes_saved, change_num, save)