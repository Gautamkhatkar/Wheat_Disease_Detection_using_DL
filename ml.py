import os
import time
import torch
import numpy as np
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import datasets, models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ================= PATHS =================
train_dir = "Wheat_disease/train"
val_dir = "Wheat_disease/validation"
output_dir = "mlm_results"
os.makedirs(output_dir, exist_ok=True)

# ================= IMAGE TRANSFORMS =================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ================= LOAD DATA =================
print("📂 Loading dataset...")
train_dataset = datasets.ImageFolder(train_dir, transform=transform)
val_dataset = datasets.ImageFolder(val_dir, transform=transform)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=False)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)
print(f"✅ Loaded {len(train_dataset)} training and {len(val_dataset)} validation images.")

# ================= FEATURE EXTRACTOR =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
resnet.fc = nn.Identity()  # Remove classification layer
resnet = resnet.to(device)
resnet.eval()

def extract_features(dataloader):
    features, labels = [], []
    with torch.no_grad():
        for imgs, lbls in dataloader:
            imgs = imgs.to(device)
            output = resnet(imgs)
            features.append(output.cpu().numpy())
            labels.append(lbls.numpy())
    return np.concatenate(features), np.concatenate(labels)

# ================= FEATURE EXTRACTION =================
print("🔍 Extracting features using ResNet18...")
X_train, y_train = extract_features(train_loader)
X_val, y_val = extract_features(val_loader)
print("✅ Features extracted successfully!")

# ================= CLASSIFIERS =================
models_dict = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive_Bayes": GaussianNB(),
    "SVM": SVC(kernel='rbf', gamma='scale'),
    "Random_Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# ================= TRAIN & EVALUATE =================
results = []

for name, model in models_dict.items():
    print(f"\n🚀 Training {name}...")
    start = time.time()
    model.fit(X_train, y_train)
    end = time.time()

    y_pred = model.predict(X_val)

    acc = accuracy_score(y_val, y_pred)
    prec = precision_score(y_val, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_val, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_val, y_pred, average='macro', zero_division=0)
    cm = confusion_matrix(y_val, y_pred)

    print(f"🕒 Training Time: {end - start:.2f} sec")
    print(f"✅ Accuracy: {acc:.4f}")
    print(f"🎯 Precision: {prec:.4f}")
    print(f"🔁 Recall: {rec:.4f}")
    print(f"📊 F1-Score: {f1:.4f}")
    print(f"🧩 Confusion Matrix:\n{cm}")

    # Save confusion matrix as PNG
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    cm_path = os.path.join(output_dir, f"{name}_confusion_matrix.png")
    plt.savefig(cm_path)
    plt.close()
    print(f"💾 Confusion matrix saved as '{cm_path}'")

    results.append({
        "Model": name,
        "Training_Time_sec": round(end - start, 2),
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1_Score": round(f1, 4),
        "Confusion_Matrix": cm.tolist()
    })

# ================= SAVE RESULTS =================
results_df = pd.DataFrame(results)
results_csv_path = os.path.join(output_dir, "results.csv")
results_df.to_csv(results_csv_path, index=False)
print(f"\n💾 Results saved to '{results_csv_path}' successfully!")

print("\n🎉 All models trained and evaluated successfully!")

#source ~/tf-metal-gpu/bin/activate