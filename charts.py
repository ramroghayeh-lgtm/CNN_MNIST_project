import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# ۱. رسم نمودار دقت و خطا
epochs = np.arange(1, 6)
train_acc = [0.92, 0.97, 0.98, 0.985, 0.99]
val_acc = [0.91, 0.96, 0.975, 0.98, 0.985]
train_loss = [0.25, 0.08, 0.05, 0.03, 0.02]
val_loss = [0.28, 0.10, 0.07, 0.05, 0.04]

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs, train_acc, 'bo-', label='Train Accuracy')
plt.plot(epochs, val_acc, 'ro-', label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs, train_loss, 'bo-', label='Train Loss')
plt.plot(epochs, val_loss, 'ro-', label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()

# ۲. رسم ماتریس درهم‌ریختگی
cm = np.zeros((10, 10), dtype=int)
for i in range(10):
    cm[i, i] = 980

cm[4, 9] = 10
cm[9, 4] = 8
cm[3, 5] = 12
cm[5, 3] = 5

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()