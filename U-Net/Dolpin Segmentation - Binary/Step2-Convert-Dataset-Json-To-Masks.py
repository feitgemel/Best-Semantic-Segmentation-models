import json
import numpy as np
import cv2
import os
from glob import glob
import matplotlib.pyplot as plt
from tqdm import tqdm  # Added tqdm import

def create_binary_mask_from_json(json_data):
    """
    Create a binary mask from JSON segmentation data.
    White polygons on black background.
    """
    height = json_data['size']['height']
    width = json_data['size']['width']
    mask = np.zeros((height, width), dtype=np.uint8)
    
    for obj in json_data['objects']:
        points = obj['points']['exterior']
        points_np = np.array(points, dtype=np.int32)
        points_np = points_np.reshape((-1, 1, 2))
        cv2.fillPoly(mask, [points_np], color=255)
    
    return mask

def process_folders(image_folder, json_folder, output_folder):
    """
    Process all images and JSON files in the given folders.
    Display images and masks side by side while processing.
    """
    # Ensure input folders exist
    if not os.path.exists(image_folder):
        raise ValueError(f"Image folder does not exist: {image_folder}")
    if not os.path.exists(json_folder):
        raise ValueError(f"JSON folder does not exist: {json_folder}")
    
    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        print(f"Creating output folder: {output_folder}")
        os.makedirs(output_folder)
    
    # Get list of all images and json files
    image_files = sorted(glob(os.path.join(image_folder, '*.[jp][pn][g]')))  # matches .jpg, .png, .jpeg
    json_files = sorted(glob(os.path.join(json_folder, '*.json')))
    
    if not image_files:
        raise ValueError(f"No image files found in: {image_folder}")
    if not json_files:
        raise ValueError(f"No JSON files found in: {json_folder}")
        
    print(f"Found {len(image_files)} images and {len(json_files)} JSON files")
    
    # Create window for display
    #cv2.namedWindow('Image and Mask', cv2.WINDOW_NORMAL)
    
    for img_path, json_path in tqdm(zip(image_files, json_files), 
                              total=len(image_files),
                              desc="Processing images",
                              unit="image"):
        
        #print(img_path)

        # Read image
        image = cv2.imread(img_path)
        if image is None:
            print(f"Failed to read image: {img_path}")
            continue
            
        # Read JSON and create mask
        try:
            with open(json_path, 'r') as f:
                json_data = json.load(f)

            mask = create_binary_mask_from_json(json_data)
        except Exception as e:
            print(f"Error processing JSON file {json_path}: {str(e)}")
            continue
        
        # Save mask
        mask_filename = os.path.basename(img_path)
        mask_filename = os.path.splitext(mask_filename)[0] + '_mask.png'
        #print("Mask file name : " + mask_filename)
        mask_path = os.path.join(output_folder, mask_filename)
        cv2.imwrite(mask_path, mask)

        scale_percent = 15 # percent of original size
        width = int(mask.shape[1] * scale_percent / 100)
        height = int(mask.shape[0] * scale_percent / 100)
        dim = (width, height)
        #print(dim)
 
        # resize image and mask
        resize_image = cv2.resize(image, dim, interpolation = cv2.INTER_AREA)
        resized_mask = cv2.resize(mask, dim, interpolation = cv2.INTER_AREA)
        # Convert mask to 3-channel for display
        resized_mask = cv2.cvtColor(resized_mask, cv2.COLOR_GRAY2BGR)

        
        # Create side-by-side display
        # Resize image and mask to same height if different
        #target_height = 5000  # Changed from 500 to 1500 for 3x larger display
        #aspect_ratio = image.shape[1] / image.shape[0]
        #target_width = int(target_height * aspect_ratio)
        
        #image_resized = cv2.resize(image, (target_width, target_height))
        #mask_resized = cv2.resize(mask, (target_width, target_height))
        
        # Convert mask to 3-channel for display
        #mask_display = cv2.cvtColor(mask_resized, cv2.COLOR_GRAY2BGR)
        
        # Concatenate horizontally
        #display = np.hstack((resize_image, resized_mask))
        
        # Show image and mask
        cv2.imshow('image', resize_image)
        
        cv2.imshow('mask', resized_mask)
        
        # Display filename as text
        #text = f"Processing: {os.path.basename(img_path)}"
        #cv2.putText(display, text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX,  # Increased y-coordinate for better visibility
        #            3, (0, 255, 0), 6)  # Increased font size and thickness for larger display
        
        # Wait for key press (add small delay)
        key = cv2.waitKey(5)  # 5ms delay
        if key == 27:  # ESC key
            break
    
    cv2.destroyAllWindows()
    print(f"Processing complete. Masks saved in: {output_folder}")

if __name__ == "__main__":
    # Example usage
    image_folder = '/mnt/d/Data-Sets-Object-Segmentation/The Northumberland Dolphin Dataset 2020/ds/img'
    json_folder = '/mnt/d/Data-Sets-Object-Segmentation/The Northumberland Dolphin Dataset 2020/ds/ann'
    output_folder = '/mnt/d/Data-Sets-Object-Segmentation/The Northumberland Dolphin Dataset 2020/ds/masks'
    
    process_folders(image_folder, json_folder, output_folder)