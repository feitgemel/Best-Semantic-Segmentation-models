import numpy as np
import torch 
import matplotlib.pyplot as plt
import cv2 
import os 
from PIL import Image

# Te target is to generate all the possible masks for the given image

np.random.seed(3)

# Select the decive for computation
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Copy the functions from here :
# https://github.com/facebookresearch/sam2/blob/main/notebooks/image_predictor_example.ipynb

def show_mask(mask, ax, obj_id=None, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        cmap = plt.get_cmap("tab10")
        cmap_idx = 0 if obj_id is None else obj_id % 10
        color = np.array([*cmap(cmap_idx)[:3], 0.6])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)

def show_points(coords, labels, ax, marker_size=200):
    pos_points = coords[labels == 1]
    neg_points = coords[labels == 0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)

def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0, 0, 0, 0), lw=2))



sam2_checkpoint = "checkpoints/sam2.1_hiera_large.pt" # download it in the install part 
model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml" # part of the SAM2 repo

from sam2.build_sam import build_sam2_video_predictor

predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint, device=device)

# Step1 - load and display one frame from the video
video_dir = "frames"

frame_names = sorted(
    [p for p in os.listdir(video_dir) if p.lower().endswith(('.jpg', '.jpeg', ))],
    key=lambda p: int(os.path.splitext(p)[0]) )

frame_idx = 0 
plt.figure(figsize=(9,6))
plt.title(f"Frame {frame_idx}")
plt.imshow(Image.open(os.path.join(video_dir, frame_names[frame_idx])))
plt.show()

# Step2 - predict masks for the first frame

inference_state = predictor.init_state(video_path = video_dir) 
predictor.reset_state(inference_state)

ann_frame_idx = 0 # the first frame
ann_obj_id = 1 
points = np.array([[1363, 642], [1342, 688], [1410, 726]], dtype=np.float32)
labels = np.array([1, 1, 1], dtype=np.int32) # 1 for positive, 0 for negative

_ , out_obj_ids , out_mask_logits = predictor.add_new_points_or_box(
    inference_state=inference_state,
    frame_idx=ann_frame_idx,
    obj_id = ann_obj_id,
    points=points,
    labels=labels,
)

plt.figure(figsize=(9, 6))
plt.title(f"Frame {ann_frame_idx} ")
plt.imshow(Image.open(os.path.join(video_dir, frame_names[ann_frame_idx])))
show_points(points, labels, plt.gca())
show_mask((out_mask_logits[0] > 0.0).cpu().numpy(), plt.gca(), obj_id=out_obj_ids[0])
plt.show()


# Step3 - Propagate segmentation across the video
print("Propagating segmentation across the video...")
video_segments = {}

for out_frame_idx , out_obj_ids , out_mask_logits in predictor.propagate_in_video(inference_state):

    video_segments[out_frame_idx] = {} 

    for i , out_obj_id in enumerate(out_obj_ids):
        mask_values = (out_mask_logits[i] > 0.0).cpu().numpy()
        if mask_values.sum() == 0:
            print(f"Skipping empty mask for object {out_obj_id} in frame {out_frame_idx}")
            continue
        video_segments[out_frame_idx][out_obj_id] = mask_values

print(f"Total frames with segments: {len(video_segments)}")
      
# Step 4 - Save video segments to disk
import pickle

output_path = "d:/temp/sam2_video_segments.pkl"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
with open(output_path, 'wb') as f:
    pickle.dump(video_segments, f)
print(f"Video segments saved to {output_path}")


# Step 5 - Display frames with both overlay and binary masks

plt.figure(figsize=(12, 4))

# Create two subplots side by side
ax1 = plt.subplot(1, 2, 1) # original / overlay frame
ax2 = plt.subplot(1, 2, 2) # binary mask frame

vis_frame_stride = 1 

for out_frame_idx in range(0, len(frame_names), vis_frame_stride):
    if out_frame_idx not in video_segments:
        print(f"Skipping frame {out_frame_idx} : No segments found")
        continue

    frame_path = os.path.join(video_dir, frame_names[out_frame_idx])
    frame_img = Image.open(frame_path)

    # Clear both axes
    ax1.clear()
    ax2.clear()

    # Display the original frame with overlay (Left subplot)
    ax1.imshow(frame_img)
    for out_obj_id, out_mask in video_segments[out_frame_idx].items():
        show_mask(out_mask, ax1, obj_id=out_obj_id)
    ax1.set_title(f"Frame {out_frame_idx} - Overlay")
    ax1.axis('off')

    # Display the binary mask (Right subplot)
    for out_obj_id, out_mask in video_segments[out_frame_idx].items():
        binary_mask = np.zeros_like(np.array(frame_img)[:, :, 0])
        binary_mask[out_mask.squeeze(0)] = 255 
        ax2.imshow(binary_mask, cmap='gray') 
    ax2.set_title(f"Frame {out_frame_idx} - Binary Mask")
    ax2.axis('off')

    plt.tight_layout
    plt.pause(0.001)  # Pause to update the plot

# Create ouput folders for saving masks 
binary_mask_folder = "frames_output/binary_masks"
overlay_mask_folder = "frames_output/overlay_masks"
os.makedirs(binary_mask_folder, exist_ok=True)
os.makedirs(overlay_mask_folder, exist_ok=True)

# Save individual frames

for out_frame_idx in video_segments.keys(): 
    frame_path = os.path.join(video_dir, frame_names[out_frame_idx])
    frame_img = Image.open(frame_path)

    for out_obj_id , out_mask in video_segments[out_frame_idx].items():
        # Save binary mask
        binary_mask = np.zeros_like(np.array(frame_img)[:, :, 0])
        binary_mask[out_mask.squeeze(0)] = 255
        binary_mask_img = Image.fromarray(binary_mask)
        binary_mask_img.save(os.path.join(binary_mask_folder, f"mask_{out_frame_idx}.png"))

        # Save overlay mask
        overlay_mask_path = os.path.join(overlay_mask_folder, f"overlay_{out_frame_idx}.png")

        plt.figure(figsize=(6,4))
        plt.imshow(frame_img)
        show_mask(out_mask, plt.gca(), obj_id=out_obj_id)
        plt.axis('off')
        plt.savefig(overlay_mask_path, bbox_inches='tight', pad_inches=0)
        plt.close()

        
























