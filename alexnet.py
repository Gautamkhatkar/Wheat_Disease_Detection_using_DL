import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

# --- 1. CONFIGURATION ---
print("TensorFlow Version:", tf.__version__)

# Define paths
DATASET_DIR = Path("/Users/ansh/Desktop/Deep learning/Wheat_Disease")
OUTPUT_DIR = Path("/Users/ansh/Desktop/Deep learning/Alexnet_results")

# Create the output directory
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

# Model & Training Parameters
# AlexNet was originally designed for 227x227 images, 224x224 is a common modern adaptation.
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 25
LEARNING_RATE = 0.0001 # AlexNet often benefits from a smaller learning rate

# --- 2. DATA LOADING & PREPROCESSING ---
print(f"\n Loading data from: {DATASET_DIR}")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "train",
    shuffle=True,
    batch_size=BATCH_SIZE,
    image_size=(IMG_SIZE, IMG_SIZE)
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR / "validation",
    shuffle=False,
    batch_size=BATCH_SIZE,
    image_size=(IMG_SIZE, IMG_SIZE)
)

class_names = train_dataset.class_names
num_classes = len(class_names)
print(f"✔️ Found {num_classes} classes: {class_names}")

AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# --- 3. BUILD THE ALEXNET MODEL ARCHITECTURE ---
print("\n🏗️ Building the AlexNet model...")

model = Sequential([
    keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.Rescaling(1./255),
    
    # 1st Convolutional Layer
    layers.Conv2D(filters=96, kernel_size=(11,11), strides=(4,4), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPool2D(pool_size=(3,3), strides=(2,2)),
    
    # 2nd Convolutional Layer
    layers.Conv2D(filters=256, kernel_size=(5,5), strides=(1,1), activation='relu', padding="same"),
    layers.BatchNormalization(),
    layers.MaxPool2D(pool_size=(3,3), strides=(2,2)),
    
    # 3rd Convolutional Layer
    layers.Conv2D(filters=384, kernel_size=(3,3), strides=(1,1), activation='relu', padding="same"),
    layers.BatchNormalization(),
    
    # 4th Convolutional Layer
    layers.Conv2D(filters=384, kernel_size=(3,3), strides=(1,1), activation='relu', padding="same"),
    layers.BatchNormalization(),
    
    # 5th Convolutional Layer
    layers.Conv2D(filters=256, kernel_size=(3,3), strides=(1,1), activation='relu', padding="same"),
    layers.BatchNormalization(),
    layers.MaxPool2D(pool_size=(3,3), strides=(2,2)),
    
    # Flattening Layer
    layers.Flatten(),
    
    # 1st Dense Layer
    layers.Dense(4096, activation='relu'),
    layers.Dropout(0.5),
    
    # 2nd Dense Layer
    layers.Dense(4096, activation='relu'),
    layers.Dropout(0.5),
    
    # Output Layer
    layers.Dense(num_classes, activation='softmax')
])

# --- 4. MODEL COMPILATION ---
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=['accuracy']
)

print("✔️ Model built and compiled successfully.")

# --- Save the model summary to a text file ---
summary_path = OUTPUT_DIR / 'Alexnetmodelsummary.txt'
with open(summary_path, 'w', encoding='utf-8') as f:
    model.summary(print_fn=lambda x: f.write(x + '\n'))
print(f"📝 Model summary saved to: {summary_path}")


# --- 5. MODEL TRAINING ---
print(f"\n🚀 Starting training for {EPOCHS} epochs...")

history = model.fit(
    train_dataset,
    epochs=EPOCHS,
    validation_data=validation_dataset,
    verbose=1
)

print("✔️ Training finished.")

# --- 6. SAVING RESULTS ---
print("\n💾 Saving results...")

# Save the trained model
model_path = OUTPUT_DIR / 'Alexnet_final_model.keras'
model.save(model_path)
print(f"✔️ Model saved to: {model_path}")

# --- Plotting and Saving Training History ---
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(range(EPOCHS), acc, label='Training Accuracy')
plt.plot(range(EPOCHS), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('AlexNet Model Training Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')

plt.subplot(1, 2, 2)
plt.plot(range(EPOCHS), loss, label='Training Loss')
plt.plot(range(EPOCHS), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('AlexNet Model Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.suptitle('AlexNet Model Training History', fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

plot_path = OUTPUT_DIR / 'Alexnet.png'
plt.savefig(plot_path)
print(f"✔️ Training history plot saved to: {plot_path}")
plt.close()

# --- Generate and Save Confusion Matrix ---
print("   - Generating confusion matrix...")
y_true = np.concatenate([y for x, y in validation_dataset], axis=0)
y_pred_probs = model.predict(validation_dataset)
y_pred = np.argmax(y_pred_probs, axis=1)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('AlexNet Model Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()

cm_path = OUTPUT_DIR / 'Alexnet_Confusion_Matrix.png'
plt.savefig(cm_path)
print(f"✔️ Confusion matrix saved to: {cm_path}")
plt.close()


# --- Save Final Results to CSV ---
final_results = {
    'Final Training Accuracy': [acc[-1]],
    'Final Validation Accuracy': [val_acc[-1]],
    'Final Training Loss': [loss[-1]],
    'Final Validation Loss': [val_loss[-1]]
}

results_df = pd.DataFrame(final_results)
csv_path = OUTPUT_DIR / 'Alexnet_results.csv'
results_df.to_csv(csv_path, index=False)
print(f"✔️ Performance summary saved to: {csv_path}")

print("\n--- ✅ All tasks complete! ---")