from ultralytics import YOLO
import cv2
import numpy as np

model_path = "d:/temp/brain-tumor-segmentation/My-Model-L2/weights/best.pt"
image_path = "D:/Data-Sets-Object-Segmentation/BRAIN-TUMOR.v1i.yolov11/test/images/y192_jpg.rf.d4ef756fbf9c0fd35dc411b61f8aa184.jpg" 

img = cv2.imread(image_path)

H, W, _ = img.shape

model = YOLO(model_path)  # Load the trained model

# Segmentation - Option 1 
results = model(image_path, save=True)
display_img = results[0]
display_img.show()

# Segmentation - Option 2
results = model(img) 

# get the result info :
result = results[0]

# get the model classes 
names = model.names
print("Classes: ", names)

# Create an empty mask to accumulate the segmentation results

final_mask = np.zeros((H, W), dtype=np.uint8)
preducted_classes = result.boxes.cls.cpu().numpy()
print("Predicted Classes: ", preducted_classes)

for j , mask in enumerate(result.masks.data):

    mask = mask.cpu().numpy() * 255 
    classID = int(preducted_classes[j])
    print("Object "+str(j) + " detected as class: " + str(classID) + " - " + names[classID])

    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_LINEAR)

    # Accumulate the mask for the current class
    final_mask = np.maximum(final_mask, mask)

    file_name = "output"+str(j) + ".png"
    cv2.imwrite("Best-Semantic-Segmentation-models/Yolo-V11/Brain-Tumor-Segmenation/" + file_name, mask)

cv2.imwrite("Best-Semantic-Segmentation-models/Yolo-V11/Brain-Tumor-Segmenation/final_mask.png", final_mask)

cv2.imshow("Final Mask", final_mask)
cv2.imshow("Original Image", img)
cv2.waitKey(0)

cv2.destroyAllWindows()
print("Segmentation completed and saved.")
    


