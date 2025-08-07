import numpy as np
import tensorflow as tf
import cv2

# load the saved model 
best_model_file = "/mnt/d/temp/models/Dolphin-Model.keras"
model = tf.keras.models.load_model(best_model_file)

print(model.summary())

Height = 224
Width = 224

X_test = np.load('/mnt/d/temp/Unet-X_test-Dolphin-Images.npy')
y_test = np.load('/mnt/d/temp/Unet-y_test-Dolphin-Masks.npy')

# Show one image , For example , Image no. 6 from the test set
img = X_test[15]

imgForModel = np.expand_dims(img, axis=0)  # Add batch dimension
predicted_mask = model.predict(imgForModel)

resultMask = predicted_mask[0]  # Remove batch dimension

print("Shape of the predicted mask:", resultMask.shape)

# Since it is a binary classification, any value above 0.5 = 1 (Dolphin), below = 0 (Background)
# We will update the vales of the predicted mask to 0 or 1

resultMask[resultMask <= 0.5] = 0
resultMask[resultMask > 0.5] = 255 

cv2.imshow("Original image ", img)
cv2.imshow("Predicted mask", resultMask) 

cv2.waitKey(0)

cv2.destroyAllWindows()


