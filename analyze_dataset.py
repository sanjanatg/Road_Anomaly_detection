import os
from collections import defaultdict

# YOLO class mapping (from data.yaml typically)
classes = [
    'Damaged Pole', 'Damaged concrete', 'Damaged signs', 'Dead Animal-Carcass',
    'Garbage-litter', 'Graffiti/vandalism', 'Illegal parking', 'Obstacle-fallenTrees',
    'crack', 'potholes', 'speed-bump'
]

class_counts = defaultdict(int)
instance_counts = defaultdict(int)

# Count instances in training labels
train_labels_dir = "dataset/train/labels"
if os.path.exists(train_labels_dir):
    for filename in os.listdir(train_labels_dir):
        if filename.endswith('.txt'):
            filepath = os.path.join(train_labels_dir, filename)
            with open(filepath, 'r') as f:
                lines = f.readlines()
                if lines:  # Only count if file has labels
                    class_counts['train'] += 1
                    for line in lines:
                        parts = line.strip().split()
                        if parts:
                            class_id = int(parts[0])
                            instance_counts[f'train_class_{class_id}'] += 1

# Count instances in validation labels
valid_labels_dir = "dataset/valid/labels"
if os.path.exists(valid_labels_dir):
    for filename in os.listdir(valid_labels_dir):
        if filename.endswith('.txt'):
            filepath = os.path.join(valid_labels_dir, filename)
            with open(filepath, 'r') as f:
                lines = f.readlines()
                if lines:
                    class_counts['valid'] += 1
                    for line in lines:
                        parts = line.strip().split()
                        if parts:
                            class_id = int(parts[0])
                            instance_counts[f'valid_class_{class_id}'] += 1

# Count instances in test labels
test_labels_dir = "dataset/test/labels"
if os.path.exists(test_labels_dir):
    for filename in os.listdir(test_labels_dir):
        if filename.endswith('.txt'):
            filepath = os.path.join(test_labels_dir, filename)
            with open(filepath, 'r') as f:
                lines = f.readlines()
                if lines:
                    class_counts['test'] += 1
                    for line in lines:
                        parts = line.strip().split()
                        if parts:
                            class_id = int(parts[0])
                            instance_counts[f'test_class_{class_id}'] += 1

print("=== IMAGE COUNTS (by split) ===")
print(f"Train images with labels: {class_counts['train']}")
print(f"Valid images with labels: {class_counts['valid']}")
print(f"Test images with labels: {class_counts['test']}")

print("\n=== INSTANCE COUNTS (total bounding boxes per class) ===")
print(f"{'Class ID':<10} {'Class Name':<25} {'Train':<10} {'Valid':<10} {'Test':<10} {'Total':<10}")
print("=" * 75)

for i, class_name in enumerate(classes):
    train_inst = instance_counts.get(f'train_class_{i}', 0)
    valid_inst = instance_counts.get(f'valid_class_{i}', 0)
    test_inst = instance_counts.get(f'test_class_{i}', 0)
    total = train_inst + valid_inst + test_inst
    print(f"{i:<10} {class_name:<25} {train_inst:<10} {valid_inst:<10} {test_inst:<10} {total:<10}")

# Highlight minority classes
print("\n=== MINORITY CLASS ANALYSIS (Total instances) ===")
class_totals = []
for i, class_name in enumerate(classes):
    total = instance_counts.get(f'train_class_{i}', 0) + instance_counts.get(f'valid_class_{i}', 0) + instance_counts.get(f'test_class_{i}', 0)
    class_totals.append((class_name, total, i))

class_totals.sort(key=lambda x: x[1])
print(f"\n{'Rank':<6} {'Class Name':<25} {'Total Instances':<20} {'% of Total':<15}")
total_instances = sum([x[1] for x in class_totals])
for rank, (class_name, count, idx) in enumerate(class_totals, 1):
    pct = (count / total_instances * 100) if total_instances > 0 else 0
    print(f"{rank:<6} {class_name:<25} {count:<20} {pct:.2f}%")

print("\n=== POTENTIAL LABEL CONFUSION CHECK ===")
print("Checking for images with BOTH 'crack' and 'Damaged concrete' labels...")
overlaps = 0
for filename in os.listdir(train_labels_dir):
    if filename.endswith('.txt'):
        filepath = os.path.join(train_labels_dir, filename)
        with open(filepath, 'r') as f:
            lines = f.readlines()
            class_ids = [int(line.split()[0]) for line in lines if line.strip()]
            if 1 in class_ids and 8 in class_ids:  # 1=Damaged concrete, 8=crack
                overlaps += 1

print(f"Train images with BOTH 'Damaged concrete' (ID:1) and 'crack' (ID:8): {overlaps}")
