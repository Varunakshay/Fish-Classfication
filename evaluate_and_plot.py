# evaluate_and_plot.py
# Full evaluation script for fish classification project

import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import seaborn as sns

# ===========================
# Load class names from JSON
# ===========================
with open('class_indices.json') as f:
    class_indices = json.load(f)

inv_class_indices = {v: k for k, v in class_indices.items()}
class_names = [inv_class_indices[i] for i in range(len(inv_class_indices))]
print("Class names:", class_names)

# ===========================
# Load validation dataset
# ===========================
val_dir = "data/train"

val_gen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

val_flow = val_gen.flow_from_directory(
    val_dir,
    target_size=(224, 224),
    batch_size=32,
    shuffle=False,
    subset="validation"
)

# ===========================
# Load trained model
# (choose your model)
# ===========================
MODEL_PATH = "best_mobilenet_finetuned.h5"
model = load_model(MODEL_PATH)
print(f"Loaded model: {MODEL_PATH}")

# ===========================
# Make predictions
# ===========================
preds = model.predict(val_flow)
predicted_labels = np.argmax(preds, axis=1)
true_labels = val_flow.classes

# ===========================
# Classification Report
# ===========================
report = classification_report(
    true_labels,
    predicted_labels,
    target_names=class_names
)

print("\n=== Classification Report ===")
print(report)

# Save report to text file
with open("classification_report.txt", "w") as f:
    f.write(report)
print("Saved: classification_report.txt")

# ===========================
# Confusion Matrix
# ===========================
cm = confusion_matrix(true_labels, predicted_labels)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=class_names,
            yticklabels=class_names)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
print("Saved: confusion_matrix.png")

# ===========================
# Accuracy
# ===========================
acc = accuracy_score(true_labels, predicted_labels)
print(f"\nOverall Accuracy: {acc * 100:.2f}%")

# ===========================
# OPTIONAL: Plot training curves
# Only works if history.npy exists
# ===========================
try:
    history = np.load("training_history.npy", allow_pickle=True).item()

    # Plot Accuracy
    plt.figure(figsize=(8,5))
    plt.plot(history["accuracy"], label="Train Accuracy")
    plt.plot(history["val_accuracy"], label="Val Accuracy")
    plt.legend()
    plt.title("Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.savefig("accuracy_curve.png")
    print("Saved: accuracy_curve.png")

    # Plot Loss
    plt.figure(figsize=(8,5))
    plt.plot(history["loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.legend()
    plt.title("Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig("loss_curve.png")
    print("Saved: loss_curve.png")

except:
    print("No training_history.npy found — skipping accuracy/loss plots.")
