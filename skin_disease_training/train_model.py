import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
import json

# Dataset path
DATASET_PATH = 'C:\Project_work\Major_Project\skin_disease_training\dataset'

# Image and training parameters
IMAGE_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 20

# Create model save directory
MODEL_DIR = os.path.join('skin_disease_project', 'detection', 'model')
os.makedirs(MODEL_DIR, exist_ok=True)

# Data augmentation
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

train_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

val_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

# Extract class names and save
CLASS_NAMES = list(train_generator.class_indices.keys())
class_names_path = os.path.join(MODEL_DIR, 'class_names.json')
with open(class_names_path, 'w') as f:
    json.dump(CLASS_NAMES, f)
print("\n Class names saved to:", class_names_path)

# CNN model
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64, 64, 3)),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),
    Dense(len(CLASS_NAMES), activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Save best model
MODEL_PATH = os.path.join(MODEL_DIR, 'skin_disease_model.h5')
checkpoint = ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True)

# Train model
model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=[checkpoint]
)

print(f"\n Training complete. Model saved to: {MODEL_PATH}")
