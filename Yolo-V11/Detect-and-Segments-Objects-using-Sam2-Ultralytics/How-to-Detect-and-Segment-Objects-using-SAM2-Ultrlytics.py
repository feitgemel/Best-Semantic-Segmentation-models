from ultralytics import YOLO
import cv2
import numpy as np



# Load the YOLO model
model = YOLO("yolo11n.pt")

# load images 

image_paths = [
    "Best-Semantic-Segmentation-models/Yolo-V11/Detect-and-Segments-Objects-using-Sam2-Ultralytics/Inbal-Midbar 768.jpg",
    "Best-Semantic-Segmentation-models/Yolo-V11/Detect-and-Segments-Objects-using-Sam2-Ultralytics/Rahaf.jpg"
]
imgs = [cv2.imread(path) for path in image_paths]

print("Start object Detection and Segmentation")

# Run the detection
resuls = model(imgs)

# Extract bounding boxes and conver to XYXY format 
bboxes_list = [] 
for result in resuls:
    boxes = result.boxes.xyxy.cpu().numpy()  # Convert to numpy array
    bboxes_list.append(boxes)
    result.show()  # Display the results

# Print extracted bounding boxes
for i , bboxes in enumerate(bboxes_list):
    print(f"Image {i+1} bounding boxes( XYXY format):")
    for bbox in bboxes:
        print(f"  {bbox}")


# Use the SAM2 model for segmentation
from ultralytics import SAM 
import matplotlib.pyplot as plt

# load the model 
sam_model = SAM("sam2.1_b.pt") 

print("Start object Segmentation using SAM2")

# Run the segmentation using extracted bounding boxes
sam_results = [] 

for i , img_path in enumerate(image_paths):
    result = sam_model(img_path, bboxes=bboxes_list[i]) # result is a list of segmentation masks
    sam_results.append(result)

# function to create a binary mask
def create_binary_mask(image_path , results):
    img = cv2.imread(image_path) # load the image
    h , w, _ = img.shape # get the image shape

    mask_img = np.zeros((h, w), dtype=np.uint8)  # create a mask image with zeros

    for result in results: # iterate over the results
        if result.masks is not None:  # check if masks are available
            for mask in result.masks.data.cpu().numpy(): # convert masks to numpy array
                mask  =(mask * 255).astype(np.uint8)  # convert mask to white 
                mask_img = cv2.bitwise_or(mask_img, mask) # combine the masks into a single mask image

    return mask_img


# Process and display the results
for i , resuls in enumerate(sam_results):
    binary_mask = create_binary_mask(image_paths[i], resuls)  # create binary mask

    # Display the binary mask
    plt.figure(figsize=(6,6))
    plt.imshow(binary_mask, cmap='gray')

    plt.axis('off')
    plt.title(f"Binary Mask for Image {i+1}")
    plt.show()

    # Optional: Save the mask
    mask_save_path = image_paths[i].replace(".jpg", "_mask.jpg")
    cv2.imwrite(mask_save_path, binary_mask)


