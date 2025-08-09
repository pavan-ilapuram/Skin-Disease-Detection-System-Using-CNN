import os
import json
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# === CONFIG ===
DATASET_PATH = 'C:\Project_work\Major_Project\skin_disease_training\dataset'  # Change this if needed
JSON_SAVE_PATH = os.path.join('skin_disease_project', 'detection', 'model', 'class_names.json')

# === STEP 1: Load classes from dataset ===
datagen = ImageDataGenerator(rescale=1./255)

generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(64, 64),
    batch_size=1,
    class_mode='categorical',
    shuffle=False
)

class_names = list(generator.class_indices.keys())

print("\nDetected class order (used during training):")
for idx, cls in enumerate(class_names):
    print(f"{idx}: {cls}")

# === STEP 2: Save to JSON file ===
os.makedirs(os.path.dirname(JSON_SAVE_PATH), exist_ok=True)
with open(JSON_SAVE_PATH, 'w') as f:
    json.dump(class_names, f)
print(f"\nSaved class names to: {JSON_SAVE_PATH}")
