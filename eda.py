import os
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

#  Setup
sns.set(style="whitegrid")
plt.rcParams.update({'figure.autolayout': True})
data_dir = Path("/Users/ansh/Desktop/Deep learning/wdb")
train_dir = data_dir / "train"
val_dir = data_dir / "validation"
output_dir = data_dir / "results_eda"
output_dir.mkdir(exist_ok=True)

# Tracking
split_counts = {'train': 0, 'validation': 0}
class_counts = {'train': defaultdict(int), 'validation': defaultdict(int)}
all_classes = set()

#  Count function
def count_images(split_name, split_path):
    print(f"\n📂 Analyzing: {split_name}")
    for class_folder in sorted(os.listdir(split_path)):
        class_path = split_path / class_folder
        if not class_path.is_dir():
            continue
        count = len([img for img in class_path.glob("*") if img.suffix.lower() in [".jpg", ".jpeg", ".png"]])
        class_counts[split_name][class_folder] = count
        all_classes.add(class_folder)
        split_counts[split_name] += count
        print(f"✅ {class_folder}: {count} images")

# Count train/val
count_images("train", train_dir)
count_images("validation", val_dir)

#  Summary
total_images = split_counts["train"] + split_counts["validation"]
print(f"\n Total images: {total_images}")
print(f" Train images: {split_counts['train']}")
print(f" Validation images: {split_counts['validation']}")

print("\n Class-wise Train Counts:")
for cls in sorted(class_counts['train']):
    print(f"  {cls}: {class_counts['train'][cls]}")

print("\ Class-wise Validation Counts:")
for cls in sorted(class_counts['validation']):
    print(f"  {cls}: {class_counts['validation'][cls]}")

# Plot 1: Train/Val class distribution
for split in ["train", "validation"]:
    plt.figure(figsize=(12, 6))
    sns.barplot(
        x=list(class_counts[split].keys()),
        y=list(class_counts[split].values()),
        palette="Set3"
    )
    plt.title(f"{split.capitalize()} Set - Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Image Count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / f"{split}_class_distribution.png")
    plt.close()

#  Plot 2: Train vs Val count
plt.figure(figsize=(6, 4))
sns.barplot(x=["Train", "Validation"], y=[split_counts["train"], split_counts["validation"]], palette="pastel")
plt.title("Train vs Validation Image Counts")
plt.ylabel("Number of Images")
plt.tight_layout()
plt.savefig(output_dir / "train_val_split.png")
plt.close()

# Plot 3: Top 5 Train classes
sorted_train = sorted(class_counts['train'].items(), key=lambda x: x[1], reverse=True)
top5 = sorted_train[:5]
plt.figure(figsize=(6, 4))
sns.barplot(x=[x[0] for x in top5], y=[x[1] for x in top5], palette="Blues")
plt.title("Top 5 Most Frequent Classes (Train)")
plt.ylabel("Image Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(output_dir / "top5_train_classes.png")
plt.close()

# Plot 4: Bottom 5 Train classes
bottom5 = sorted_train[-5:]
plt.figure(figsize=(6, 4))
sns.barplot(x=[x[0] for x in bottom5], y=[x[1] for x in bottom5], palette="Reds")
plt.title("Bottom 5 Least Frequent Classes (Train)")
plt.ylabel("Image Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(output_dir / "bottom5_train_classes.png")
plt.close()

#  Plot 5: Pie chart (train)
plt.figure(figsize=(8, 8))
plt.pie(
    [v for v in class_counts["train"].values()],
    labels=[k for k in class_counts["train"].keys()],
    autopct='%1.1f%%',
    startangle=140,
    textprops={'fontsize': 8}
)
plt.title("Train Class Distribution (Pie Chart)")
plt.tight_layout()
plt.savefig(output_dir / "train_class_piechart.png")
plt.close()

# plot 6: Histogram of Train class sizes
plt.figure(figsize=(6, 4))
sns.histplot(list(class_counts["train"].values()), bins=10, kde=True, color='green')
plt.title("Histogram of Train Class Image Counts")
plt.xlabel("Images per Class")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(output_dir / "class_count_histogram.png")
plt.close()

print("\n All plots saved in:", output_dir)
