# ================================================================
# FAST TRAINING: Multiclass ANN Image Classifier
# ================================================================

import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, classification_report
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.callbacks import ModelCheckpoint

print("✅ TensorFlow version:", tf.__version__)

# ================================================================
# 1. Dataset Setup
# ================================================================

train_dir = "Wheat_Disease/train"
val_dir = "Wheat_Disease/validation"
save_dir = "results"
os.makedirs(save_dir, exist_ok=True)

# ================================================================
# 2. Data Preprocessing (FAST)
# ================================================================

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_set = train_datagen.flow_from_directory(
    train_dir,
    target_size=(48, 48),
    batch_size=32,
    class_mode='categorical'
)

val_set = val_datagen.flow_from_directory(
    val_dir,
    target_size=(48, 48),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

num_classes = len(train_set.class_indices)
print(f"📊 Detected {num_classes} classes:", train_set.class_indices)

# ================================================================
# 3. Build Lightweight ANN Model
# ================================================================

def build_fast_ann():
    model = Sequential([
        Flatten(input_shape=(48, 48, 3)),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

model = build_fast_ann()

# ================================================================
# 4. Train Model (FAST)
# ================================================================

checkpoint_path = os.path.join(save_dir, "weights.best.keras")
checkpoint = ModelCheckpoint(checkpoint_path, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')

history = model.fit(
    train_set,
    validation_data=val_set,
    epochs=20,              # 🔹 Fast training
    callbacks=[checkpoint],
    verbose=1
)

# Load best weights
model.load_weights(checkpoint_path)

# ================================================================
# 5. Evaluation and Metrics
# ================================================================

Y_pred = model.predict(val_set)
y_pred = np.argmax(Y_pred, axis=1)
y_true = val_set.classes
class_labels = list(val_set.class_indices.keys())

acc = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

print("\n📈 Model Performance:")
print(f"✅ Accuracy:  {acc:.4f}")
print(f"🎯 Precision: {prec:.4f}")
print(f"🔁 Recall:    {rec:.4f}")
print(f"📊 F1 Score:  {f1:.4f}")

print("\n🧾 Classification Report:")
print(classification_report(y_true, y_pred, target_names=class_labels, zero_division=0))

# ================================================================
# 6. Confusion Matrix (Saved as PNG)
# ================================================================

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.tight_layout()
cm_path = os.path.join(save_dir, "confusion_matrix.png")
plt.savefig(cm_path)
plt.close()

print(f"\n🖼️ Confusion Matrix saved at: {cm_path}")
