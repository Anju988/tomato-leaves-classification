import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.preprocessing import label_binarize

# Paths
model_path = "vgg19_finetuned_model.keras"
test_path = "./dataset/valid"
output_dir = "./evaluation_outputs"
os.makedirs(output_dir, exist_ok=True)

# Load model
model = load_model(model_path)

# Test data generator
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(
    test_path,
    target_size=(128, 128),
    batch_size=16,
    class_mode="categorical",
    shuffle=False
)

# Predictions
y_pred_probs = model.predict(test_generator)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_generator.classes
class_labels = list(test_generator.class_indices.keys())

# --- Classification Report ---
report = classification_report(y_true, y_pred, target_names=class_labels)
print("Classification Report:\n", report)

# Save report
with open(os.path.join(output_dir, "classification_report.txt"), "w") as f:
    f.write(report)

# --- Confusion Matrix ---
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_labels, yticklabels=class_labels, cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
plt.close()

# --- Per-Class Accuracy ---
per_class_accuracy = cm.diagonal() / cm.sum(axis=1)

print("\nAccuracy per class:")
for i, class_name in enumerate(class_labels):
    print(f"{class_name}: {per_class_accuracy[i]:.2f}")

# Save per-class accuracy
with open(os.path.join(output_dir, "per_class_accuracy.txt"), "w") as f:
    f.write("Accuracy per class:\n")
    for i, class_name in enumerate(class_labels):
        f.write(f"{class_name}: {per_class_accuracy[i]:.2f}\n")

# --- ROC Curve (multi-class) ---
y_true_bin = label_binarize(y_true, classes=range(len(class_labels)))
fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(len(class_labels)):
    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Plot ROC curves
plt.figure(figsize=(10, 8))
for i in range(len(class_labels)):
    plt.plot(fpr[i], tpr[i], label=f"{class_labels[i]} (AUC = {roc_auc[i]:.2f})")

plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Multi-Class ROC Curve")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "roc_curve.png"))
plt.close()
