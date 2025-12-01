import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, classification_report,
    ConfusionMatrixDisplay, precision_recall_fscore_support, accuracy_score
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet101
from tensorflow.keras.applications.resnet import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, LambdaCallback

# CONFIGURATION
train_dir = "/Users/ansh/Desktop/Deep learning/wdb/train"   # ✅ change if needed
val_dir   = "/Users/ansh/Desktop/Deep learning/wdb/validation" 
img_size  = (224, 224)
batch_size = 32
epochs_stage1 = 20
epochs_stage2 = 30

os.makedirs("results101", exist_ok=True)

# DATA GENERATORS
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.1,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest"
)
val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=True
)
val_gen = val_datagen.flow_from_directory(
    val_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=False
)

num_classes = len(train_gen.class_indices)
class_labels = list(train_gen.class_indices.keys())
print(f"✅ Found {num_classes} classes: {class_labels}")

# MODEL DEFINITION
base_model = ResNet101(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
for layer in base_model.layers:
    layer.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.4)(x)
x = Dense(512, activation="relu")(x)
x = Dropout(0.3)(x)
outputs = Dense(num_classes, activation="softmax")(x)
model = Model(inputs=base_model.input, outputs=outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
# CALLBACKS
checkpoint = ModelCheckpoint(
    "results/best_resnet101_wheat.keras",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)
early_stop = EarlyStopping(
    monitor="val_accuracy",
    patience=8,
    restore_best_weights=True,
    verbose=1
)
lr_scheduler = ReduceLROnPlateau(
    monitor="val_accuracy",
    factor=0.5,
    patience=2,
    min_lr=1e-6,
    verbose=1
)
print_acc = LambdaCallback(
    on_epoch_end=lambda epoch, logs: print(
        f"✅ Epoch {epoch+1}: Train Acc={logs.get('accuracy',0):.4f}, Val Acc={logs.get('val_accuracy',0):.4f}"
    )
)

# STAGE 1: TRAIN TOP LAYERS
print("\n🚀 Stage 1: Training top layers...")
history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=epochs_stage1,
    callbacks=[checkpoint, early_stop, lr_scheduler, print_acc],
    verbose=1
)

# STAGE 2: FINE-TUNING
print("\n🔓 Unfreezing last 50 layers for fine-tuning...")
for layer in base_model.layers[-50:]:
    layer.trainable = True

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\n🚀 Stage 2: Fine-tuning entire model...")
history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=epochs_stage2,
    callbacks=[checkpoint, early_stop, lr_scheduler, print_acc],
    verbose=1
)

# FINAL EVALUATION
print("\n📊 Evaluating best saved model...")
best_model = tf.keras.models.load_model("results/best_resnet101_wheat.keras")
val_loss, val_acc = best_model.evaluate(val_gen, verbose=1)
print(f"\n✅ Final Validation Accuracy: {val_acc:.4f}")

# CONFUSION MATRIX + METRICS
print("\n🔍 Generating predictions...")
preds = best_model.predict(val_gen, verbose=1)
y_pred = np.argmax(preds, axis=1)
y_true = val_gen.classes

# Classification report
report = classification_report(y_true, y_pred, target_names=class_labels, digits=4)
print("\n📋 Classification Report:\n", report)
with open("results/classification_report.txt", "w") as f:
    f.write(report)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
disp.plot(cmap="Blues", xticks_rotation=45)
plt.title("ResNet101 Wheat Disease Confusion Matrix")
plt.savefig("results/confusion_matrix.png", bbox_inches="tight")
plt.close()

# METRICS TO CSV
prec, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=None)
acc_per_class = []

for i, label in enumerate(class_labels):
    idx = np.where(y_true == i)[0]
    acc = accuracy_score(y_true[idx], y_pred[idx])
    acc_per_class.append(acc)

metrics_df = pd.DataFrame({
    "Class": class_labels,
    "Precision": prec,
    "Recall": recall,
    "F1_Score": f1,
    "Accuracy": acc_per_class
})
metrics_df.to_csv("results/classwise_metrics.csv", index=False)
print("📊 Saved class-wise metrics to results/classwise_metrics.csv")

# TRAINING CURVE PLOTS
def plot_training(history, name):
    acc = history.history.get('accuracy', [])
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history.get('loss', [])
    val_loss = history.history.get('val_loss', [])
    epochs = range(1, len(acc)+1)

    plt.figure(figsize=(8,6))
    plt.plot(epochs, acc, label="Train Accuracy")
    plt.plot(epochs, val_acc, label="Val Accuracy")
    plt.title(f"{name} Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig(f"results/{name.lower().replace(' ','_')}_accuracy.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8,6))
    plt.plot(epochs, loss, label="Train Loss")
    plt.plot(epochs, val_loss, label="Val Loss")
    plt.title(f"{name} Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(f"results/{name.lower().replace(' ','_')}_loss.png", bbox_inches="tight")
    plt.close()

plot_training(history1, "Stage1_Training")
plot_training(history2, "Stage2_FineTuning")

# SAVE FINAL MODEL
best_model.save("results/final_resnet101_wheat.keras")
print("\n🎉 Training complete! All results saved in the 'results/' folder.")
