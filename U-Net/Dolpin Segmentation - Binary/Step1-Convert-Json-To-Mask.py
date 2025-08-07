# Dataset : https://datasetninja.com/northumberland-dolphin


import json
import numpy as np
import cv2

def create_binary_mask_from_json(json_data):
    """
    Create a binary mask from JSON segmentation data.
    White polygons on black background.
    """
    # Get image dimensions from the JSON
    height = json_data['size']['height']
    width = json_data['size']['width']
    
    # Create a black background
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # Process each object in the JSON
    for obj in json_data['objects']:
        # Get the polygon points
        points = obj['points']['exterior']
        
        # Convert points to numpy array in the format required by cv2.fillPoly
        # Points need to be integers and in the format required by OpenCV
        points_np = np.array(points, dtype=np.int32)
        
        # Reshape points to the format expected by fillPoly
        points_np = points_np.reshape((-1, 1, 2))
        
        # Draw the polygon with white color (255)
        cv2.fillPoly(mask, [points_np], color=255)
    
    return mask

def process_json_file(json_path, output_path):
    """
    Process a JSON file and save the resulting binary mask.
    """
    # Read the JSON file
    with open(json_path, 'r') as f:
        json_data = json.load(f)
    
    # Create the binary mask
    mask = create_binary_mask_from_json(json_data)
    
    # Save the result
    cv2.imwrite(output_path, mask)
    
    return mask

# Example usage
if __name__ == "__main__":
    # For the example provided in the paste.txt
    img_path = '/mnt/d/Data-Sets-Object-Segmentation/The Northumberland Dolphin Dataset 2020/ds/img/above_337.jpg'
    json_path = '/mnt/d/Data-Sets-Object-Segmentation/The Northumberland Dolphin Dataset 2020/ds/ann/above_337.jpg.json'
    
    # Read the JSON file
    with open(json_path, 'r') as f:
        json_data = json.load(f)
    
    # Create and save the mask
    mask = create_binary_mask_from_json(json_data)

    scale_percent = 30 # percent of original size
    width = int(mask.shape[1] * scale_percent / 100)
    height = int(mask.shape[0] * scale_percent / 100)
    dim = (width, height)
 
    # resize image
    resized_mask = cv2.resize(mask, dim, interpolation = cv2.INTER_AREA)

    print('Resized Dimensions : ',resized_mask.shape)

    cv2.imshow("masresizedk", resized_mask)

    img = cv2.imread(img_path)
    width = int(mask.shape[1] * scale_percent / 100)
    height = int(mask.shape[0] * scale_percent / 100)
    dim = (width, height)
    # resize image
    resized_img = cv2.resize(img, dim, interpolation = cv2.INTER_AREA)


    cv2.imshow("img", resized_img)

    cv2.waitKey(0)
    
    # Save the result
    #cv2.imwrite("segmentation_mask.png", mask)

