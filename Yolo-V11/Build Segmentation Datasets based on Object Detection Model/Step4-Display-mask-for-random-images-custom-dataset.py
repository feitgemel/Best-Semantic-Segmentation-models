import os 
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Deifne the path to the dataset
image_folder = "D:/Data-Sets-Object-Detection/Front-View-3/train/images"
label_folder = "D:/temp/dataset/Front-View-3/train/labels_teeth3"

# get list of image files
image_files = [f for f in os.listdir(image_folder) if f.endswith(('.jpg', '.png', '.jpeg'))]

# Choose a random image
random_image_file = random.choice(image_files)
image_path = os.path.join(image_folder, random_image_file)

# Load the corresponding mask
label_path = os.path.join(label_folder, os.path.splitext(random_image_file)[0] + '.txt')

# Read image 
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Create a blank mask
mask = np.zeros(image.shape[:2], dtype=np.uint8)

# load the annotations from the label file
if os.path.exists(label_path):
    with open(label_path, 'r') as file:
        for line in file:
            data = line.strip().split()
            points = np.array(data[1:], dtype=np.float32).reshape(-1, 2) # Yolo polygon (normalized coordinates)
            
            # Convert to absolute pixel coordinates
            h, w = image.shape[:2] 
            points[:, 0] *= w # x coordinates
            points[:, 1] *= h # y coordinates 
            points = points.astype(np.int32)

            # Draw filled polygon on the mask
            cv2.fillPoly(mask, [points], color=255)


# Display the image and mask side by side
fig , axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(image)
axes[0].set_title('Original Image')
axes[0].axis('off')

axes[1].imshow(mask, cmap='gray')
axes[1].set_title('Binary Mask')
axes[1].axis('off')

plt.tight_layout()
plt.savefig("D:/temp/mask_display.png")
plt.show()


