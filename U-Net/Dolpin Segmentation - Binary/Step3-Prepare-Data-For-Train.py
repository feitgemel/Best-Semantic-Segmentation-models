import cv2 
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm

Height = 224
Width = 224

allImages = []
maskImages = []

path = "/mnt/d/Data-Sets-Object-Segmentation/The Northumberland Dolphin Dataset 2020/ds/"
imagesPath = path + "img"
maskPath = path + "masks"

print("Images in folder : ") 
images = os.listdir(imagesPath)
print(images)
print(len(images))

# Load one image and its corresponding mask

img = cv2.imread(imagesPath+"/above_337.jpg", cv2.IMREAD_COLOR)
img = cv2.resize(img, (Width, Height), interpolation=cv2.INTER_AREA)
mask = cv2.imread(maskPath+"/above_337_mask.png", cv2.IMREAD_GRAYSCALE)
mask = cv2.resize(mask, (Width, Height), interpolation=cv2.INTER_AREA)

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title('Image')
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title('Mask')
plt.imshow(mask, cmap='gray')
plt.axis('off')

plt.show()

# reduce the size of the image and mask 16X16 
reduced_mask = cv2.resize(mask, (16,16), interpolation=cv2.INTER_AREA)
print(reduced_mask)

reduced_mask[reduced_mask<50 ]=0
reduced_mask[reduced_mask>=50 ]=255

print(reduced_mask)

# Build and convert the data to Numpy arrays

for imagefile in tqdm(images):
    
    # load images

    file = imagesPath + "/" + imagefile
    img = cv2.imread(file, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (Width, Height), interpolation=cv2.INTER_AREA)
    img = img / 255.0 # Normalize the image
    img = img.astype(np.float32)
    allImages.append(img)

    # Create the mask name out of the image name 
    # Get just the base filename without extension

    base_name = Path(imagefile).stem # get the value 'above_337' from 'above_337.jpg'
    mask_filename = f"{base_name}_mask.png"  
    
    file = maskPath + "/" + mask_filename
    mask = cv2.imread(file, cv2.IMREAD_GRAYSCALE) # gray scale mask
    mask = cv2.resize(mask, (Width, Height), interpolation=cv2.INTER_AREA)
    mask[mask <=50] = 0
    mask[mask > 50] = 1 
    maskImages.append(mask)


allImagesNP = np.array(allImages) 
maskImagesNP = np.array(maskImages)
maskImagesNP = maskImagesNP.astype(int) # Convert to integer type

print("All images shape: ") 
print(allImagesNP.shape)  # Should be (N, Height, Width, 3)
print("Mask images shape: ")
print(maskImagesNP.shape)  # Should be (N, Height, Width)

print("All images data type: ", allImagesNP.dtype)  # Should be float32
print("Mask images data type: ", maskImagesNP.dtype)  # Should be int

# Split the data into training and validation and test sets
from sklearn.model_selection import train_test_split

# 90% train 10% test 
X_train, X_test, y_train, y_test = train_test_split(allImagesNP, maskImagesNP, test_size=0.1, random_state=42)

# 80% train and 10% validation
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.1, random_state=42)

# Print the shapes of the splits
print("Train data , validation data , test data shapes:")
print(X_train.shape, y_train.shape)  # Training data
print(X_val.shape, y_val.shape)      # Validation data
print(X_test.shape, y_test.shape)    # Test data

print("save the data to npy files")
np.save('/mnt/d/temp/Unet-X_train-Dolphin-Images.npy', X_train)
np.save('/mnt/d/temp/Unet-y_train-Dolphin-Masks.npy', y_train)
np.save('/mnt/d/temp/Unet-X_val-Dolphin-Images.npy', X_val)
np.save('/mnt/d/temp/Unet-y_val-Dolphin-Masks.npy', y_val)
np.save('/mnt/d/temp/Unet-X_test-Dolphin-Images.npy', X_test)
np.save('/mnt/d/temp/Unet-y_test-Dolphin-Masks.npy', y_test)

print("Data saved successfully to npy files. ")



