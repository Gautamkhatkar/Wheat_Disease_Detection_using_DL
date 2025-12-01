import os
import shutil

def copy_dataset(src, dst):
    """
    Copies dataset folder exactly (train/validation/class folders + images).
    """
    if os.path.exists(dst):
        print(f" Folder '{dst}' already exists — using it.")
    else:
        print(f" Copying dataset to '{dst}' ...")
        shutil.copytree(src, dst)
        print("Copy complete.\n")

def balance_real_only(data_dir):
    """
    Balances dataset by duplicating only REAL images.
    No augmentation, no quality loss.
    """

    for split in ["train", "validation"]:
        split_path = os.path.join(data_dir, split)

        if not os.path.exists(split_path):
            print(f" Skipping: {split_path} not found.")
            continue

        print(f"\n Balancing: {split.upper()}")

        classes = [
            cls for cls in os.listdir(split_path)
            if os.path.isdir(os.path.join(split_path, cls))
        ]

        class_counts = {}
        for cls in classes:
            class_dir = os.path.join(split_path, cls)
            images = [
                f for f in os.listdir(class_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            class_counts[cls] = len(images)

        target = max(class_counts.values())
        print(f"Target per class: {target}")

        for cls in classes:
            class_dir = os.path.join(split_path, cls)
            images = [
                f for f in os.listdir(class_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            count = len(images)

            if count < target:
                print(f"  🔁 {cls}: {count} → {target} (duplicating {target - count})")
                idx = 0
                for i in range(target - count):
                    src_img = os.path.join(class_dir, images[idx % count])
                    new_name = f"dup_{i}_{images[idx % count]}"
                    dst_img = os.path.join(class_dir, new_name)
                    shutil.copy(src_img, dst_img)
                    idx += 1
            else:
                print(f"  {cls}: already balanced")

    print("\n Balancing finished successfully.\n")

# Original dataset path
original_dir = "/Users/ansh/Desktop/Deep learning/Wheat_disease"

# New balanced folder name
new_dir = "/Users/ansh/Desktop/Deep learning/wdb1"

copy_dataset(original_dir, new_dir)
balance_real_only(new_dir)
