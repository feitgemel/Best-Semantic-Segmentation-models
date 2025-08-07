import numpy as np

# load the numpy arrays 
X_train = np.load('/mnt/d/temp/Unet-X_train-Dolphin-Images.npy')
y_train = np.load('/mnt/d/temp/Unet-y_train-Dolphin-Masks.npy')

X_val = np.load('/mnt/d/temp/Unet-X_val-Dolphin-Images.npy')
y_val = np.load('/mnt/d/temp/Unet-y_val-Dolphin-Masks.npy')

X_test = np.load('/mnt/d/temp/Unet-X_test-Dolphin-Images.npy')
y_test = np.load('/mnt/d/temp/Unet-y_test-Dolphin-Masks.npy')


print("Train data , validation data , test data shapes:")

print(X_train.shape, y_train.shape)  # Training data
print(X_val.shape, y_val.shape)      # Validation data
print(X_test.shape, y_test.shape)    # Test data


Height = 224
Width = 224


# Build the model
import tensorflow as tf
from UnetModel import build_model
from keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, EarlyStopping

shape = (Height, Width, 3)  # Assuming RGB images
lr = 1e-4  # Learning rate
batch_size = 8 # Reduce the value to 4 if you have memory issues
epochs = 50 



model = build_model(shape)
print(model.summary())

opt = tf.keras.optimizers.Adam(learning_rate=lr)
model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])

stepsPerEpoch = int(np.ceil(len(X_train) / batch_size)) 
validationSteps = int(np.ceil(len(X_val) / batch_size))

best_model_file = "/mnt/d/temp/models/Dolphin-Model.keras"

callbacks = [
    ModelCheckpoint(best_model_file, monitor='val_loss', save_best_only=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=5, min_lr=1e-6),
    EarlyStopping(monitor='val_loss', patience=5, verbose=1) ]

history = model.fit(
    X_train, y_train,
    epochs=epochs,
    verbose=1,
    validation_data=(X_val, y_val),
    validation_steps=validationSteps,
    steps_per_epoch=stepsPerEpoch,
    shuffle=True,
    callbacks=callbacks)

# Show the train results 
import matplotlib.pyplot as plt

acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs = range(len(acc))

# Train and validation accuracy chart 
plt.plot(epochs, acc, 'r', label='Training accuracy')
plt.plot(epochs, val_acc, 'b', label='Validation accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Training and validation accuracy')
plt.legend(loc='lower right')
plt.show()

# Loss chart
plt.plot(epochs, loss, 'r', label='Training loss')
plt.plot(epochs, val_loss, 'b', label='Validation loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training and validation loss')
plt.legend(loc='upper right')
plt.show()

# Evaluate the model 
result_eval = model.evaluate(X_test, y_test, verbose=1)
print(result_eval )


