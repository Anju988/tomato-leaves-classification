import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.layers import Input, Lambda, Dense, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.applications.vgg19 import VGG19
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from glob import glob

# Path setup
path = "./dataset"
print(os.listdir(path))

train_path = os.path.join(path, "train")
print(os.listdir(train_path))
print("*" * 100)
test_path = os.path.join(path, "valid")
print(os.listdir(test_path))

folders = glob("./dataset/train/*")
SIZE = [128, 128]

# Load VGG19 model with ImageNet weights
vg19 = VGG19(input_shape=SIZE + [3], weights="imagenet", include_top=False)

# Freeze all layers initially
for layer in vg19.layers:
    layer.trainable = False

# Add custom classifier on top
x = Flatten()(vg19.output)
prediction = Dense(len(folders), activation="softmax")(x)
modelvg = Model(inputs=vg19.input, outputs=prediction)
modelvg.summary()

# Compile the model
modelvg.compile(loss="categorical_crossentropy", metrics=["accuracy"], optimizer="adam")

# Image data generators
train_datagen_vg19 = ImageDataGenerator(rescale=1./255)
test_datagen_vg19 = ImageDataGenerator(rescale=1./255)

trainning_set_vg19 = train_datagen_vg19.flow_from_directory(
    train_path, target_size=(128, 128), batch_size=16, class_mode="categorical", shuffle=True)

testing_set_vg19 = test_datagen_vg19.flow_from_directory(
    test_path, target_size=(128, 128), batch_size=16, class_mode="categorical", shuffle=False)

# Early stopping
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss', patience=3, restore_best_weights=True)

# Initial training (feature extraction)
r_vg19 = modelvg.fit(
    trainning_set_vg19,
    validation_data=testing_set_vg19,
    epochs=100,
    callbacks=[early_stopping]
)

# === FINE-TUNING ===
# Unfreeze last few layers of the base model
for layer in vg19.layers[-4:]:
    layer.trainable = True

# Recompile with a lower learning rate
modelvg.compile(optimizer=Adam(learning_rate=1e-5),
                loss="categorical_crossentropy", metrics=["accuracy"])

# Fine-tuning training
r_finetune = modelvg.fit(
    trainning_set_vg19,
    validation_data=testing_set_vg19,
    epochs=100,
    callbacks=[early_stopping]
)

# === COMBINED PLOTTING ===
accuracy = r_vg19.history['accuracy'] + r_finetune.history['accuracy']
val_accuracy = r_vg19.history['val_accuracy'] + r_finetune.history['val_accuracy']
loss = r_vg19.history['loss'] + r_finetune.history['loss']
val_loss = r_vg19.history['val_loss'] + r_finetune.history['val_loss']
epochs = range(len(accuracy))

# Plot and save accuracy graph
plt.figure(figsize=(10, 4))
plt.plot(epochs, accuracy, "b", label="Training Accuracy")
plt.plot(epochs, val_accuracy, "r", label="Validation Accuracy")
plt.title("VGG19 Accuracy (Feature Extraction + Fine-Tuning)")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig("vgg19_accuracy_plot.png")
plt.show()

# Plot and save loss graph
plt.figure(figsize=(10, 4))
plt.plot(epochs, loss, "b", label="Training Loss")
plt.plot(epochs, val_loss, "r", label="Validation Loss")
plt.title("VGG19 Loss (Feature Extraction + Fine-Tuning)")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.tight_layout()
plt.savefig("vgg19_loss_plot.png")
plt.show()

# Predict on test set
y_pred = modelvg.predict(testing_set_vg19)
y_pred = np.argmax(y_pred, axis=1)

# Display sample image
test_img = plt.imread("./dataset/train/Tomato___Bacterial_spot/00416648-be6e-4bd4-bc8d-82f43f8a7240___GCREC_Bact.Sp 3110.JPG")
plt.imshow(test_img)
plt.axis('off')
plt.title("Sample Input Image")
plt.show()

# Save the final model
modelvg.save("vgg19_finetuned_model.keras")
