# Artificial Neural Network for Image Dataset

# Part 1 - Data Preprocessing
import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from scikeras.wrappers import KerasClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Paths
train_dir = "Wheat_Disease/train"
val_dir = "Wheat_Disease/validation"

# Image parameters
img_height, img_width = 224 , 224
batch_size = 32

# Image data generators (rescale only)
train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=True
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical',
    shuffle=False
)

num_classes = len(train_generator.class_indices)

# Load all images into arrays (like CSV X matrix)
X_train_list, y_train_list = [], []
for i in range(len(train_generator)):
    X_batch, y_batch = train_generator[i]
    X_train_list.append(X_batch)
    y_train_list.append(y_batch)
X_train = np.vstack(X_train_list)
y_train = np.vstack(y_train_list)

X_val_list, y_val_list = [], []
for i in range(len(val_generator)):
    X_batch, y_batch = val_generator[i]
    X_val_list.append(X_batch)
    y_val_list.append(y_batch)
X_val = np.vstack(X_val_list)
y_val = np.vstack(y_val_list)

# Flatten images to mimic tabular input
X_train = X_train.reshape(X_train.shape[0], -1)
X_val = X_val.reshape(X_val.shape[0], -1)

# Feature scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_val = sc.transform(X_val)

# Part 2 - Build the ANN (with Dropout)
def build_classifier():
    classifier = Sequential()
    classifier.add(Dense(units=128, activation='relu', kernel_initializer='uniform', input_shape=(X_train.shape[1],)))
    classifier.add(Dropout(0.1))
    classifier.add(Dense(units=64, activation='relu', kernel_initializer='uniform'))
    classifier.add(Dropout(0.1))
    classifier.add(Dense(units=num_classes, activation='softmax', kernel_initializer='uniform'))
    classifier.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return classifier

# Wrap for cross-validation
classifier = KerasClassifier(model=build_classifier, batch_size=32, epochs=20, verbose=0)

# Cross-validation
accuracies = cross_val_score(estimator=classifier, X=X_train, y=y_train, cv=5, n_jobs=1)
mean_acc = accuracies.mean()
variance = accuracies.std()
print(f"Mean CV Accuracy: {mean_acc:.4f}")
print(f"CV Variance: {variance:.4f}")

# Train final model on full training set
classifier.fit(X_train, y_train)

# Part 3 - Predictions & metrics
y_pred_prob = classifier.predict(X_val)
y_pred = np.argmax(y_pred_prob, axis=1)
y_true = np.argmax(y_val, axis=1)

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='weighted')
recall = recall_score(y_true, y_pred, average='weighted')
f1 = f1_score(y_true, y_pred, average='weighted')
cm = confusion_matrix(y_true, y_pred)

print("Validation Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1-score:", f1)
print("Confusion Matrix:\n", cm)

# Save confusion matrix
os.makedirs("results", exist_ok=True)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=val_generator.class_indices.keys(),
            yticklabels=val_generator.class_indices.keys())
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig("results/dropoutc.png")
plt.show()
