## training for model 1

# import os
# import pandas as pd
# import numpy as np
# import tensorflow as tf
# import kagglehub
# import pickle
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# # --- 1. DATA SETUP ---
# print("--- Step 1: Downloading Dataset via KaggleHub ---")
# # This downloads the dataset to your local cache
# dataset_path = kagglehub.dataset_download('fanconic/skin-cancer-malignant-vs-benign')

# print(f"Dataset downloaded to: {dataset_path}")
# train_dir = os.path.join(dataset_path, 'train')
# test_dir = os.path.join(dataset_path, 'test')

# # --- 2. PREPARE DATAFRAMES ---
# def create_df(data_dir):
#     filepaths = []
#     labels = []
    
#     if not os.path.exists(data_dir):
#         print(f"Error: Directory not found: {data_dir}")
#         return pd.DataFrame()

#     folds = os.listdir(data_dir)
#     for fold in folds:
#         foldpath = os.path.join(data_dir, fold)
#         if os.path.isdir(foldpath):
#             for file in os.listdir(foldpath):
#                 filepaths.append(os.path.join(foldpath, file))
#                 labels.append(fold)
    
#     return pd.concat([pd.Series(filepaths, name='filepaths'), pd.Series(labels, name='labels')], axis=1)

# print("--- Step 2: Organizing Data ---")
# train_df = create_df(train_dir)
# test_df = create_df(test_dir)

# print(f"Training images: {len(train_df)}")
# print(f"Testing images: {len(test_df)}")

# # --- 3. IMAGE GENERATORS ---
# img_size = (224, 224)
# batch_size = 32

# print("--- Step 3: Creating Image Generators ---")
# # Rescaling pixel values to 0-1 range
# train_gen = ImageDataGenerator(rescale=1./255).flow_from_dataframe(
#     train_df, x_col='filepaths', y_col='labels', target_size=img_size,
#     class_mode='categorical', shuffle=True, batch_size=batch_size
# )

# test_gen = ImageDataGenerator(rescale=1./255).flow_from_dataframe(
#     test_df, x_col='filepaths', y_col='labels', target_size=img_size,
#     class_mode='categorical', shuffle=False, batch_size=batch_size
# )

# # --- 4. BUILD MODEL ---
# print("--- Step 4: Building CNN Model ---")
# model = Sequential([
#     Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
#     MaxPooling2D(2, 2),
    
#     Conv2D(64, (3, 3), activation='relu'),
#     MaxPooling2D(2, 2),
    
#     Flatten(),
#     Dense(128, activation='relu'),
#     Dropout(0.5),
#     Dense(2, activation='softmax') # 2 neurons for Benign/Malignant
# ])

# model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
# model.summary()

# # --- 5. TRAIN ---
# print("--- Step 5: Training Started (This may take a few minutes) ---")
# # running for 5 epochs for demonstration speed. Increase to 20-50 for better accuracy.
# history = model.fit(train_gen, validation_data=test_gen, epochs=5)

# # --- 6. SAVE ARTIFACTS ---
# print("--- Step 6: Saving Model and History ---")

# # Create 'model' directory if it doesn't exist
# if not os.path.exists('model'):
#     os.makedirs('model')

# # Save the trained model file
# model.save('model/skin_cancer_model.h5')

# # Save training history (for the Analytics Dashboard in the App)
# with open('model/training_history.pkl', 'wb') as f:
#     pickle.dump(history.history, f)

# # Save class indices so the App knows which index is 'Benign' vs 'Malignant'
# with open('model/class_indices.pkl', 'wb') as f:
#     pickle.dump(train_gen.class_indices, f)

# print("SUCCESS: Training complete. Model and history saved to 'model/' folder.")
# print("You can now run: streamlit run app.py")

# training for model 2

import tensorflow as tf
from tensorflow.keras import layers, models
import os

# Image size and batch
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 7

# Load dataset
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "data/train",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "data/val",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE
)

# Data Augmentation
data_aug = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
])

# Load EfficientNetB0
base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    weights="imagenet"
)

base_model.trainable = False  # Freeze layers

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = data_aug(inputs)
x = tf.keras.applications.efficientnet.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train
history = model.fit(train_ds, validation_data=val_ds, epochs=10)

# Save model
os.makedirs("model", exist_ok=True)
model.save("model/ham10000_efficientnet.h5")

print("\n🎉 Training completed successfully!")
print("📁 Your model is saved at: model/ham10000_efficientnet.h5")
