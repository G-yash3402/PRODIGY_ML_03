import os
import cv2
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

# Folder paths
cat_path = "Cat"
dog_path = "Dog"

data = []
labels = []

IMG_SIZE = 32

print("Loading Cat Images...")

for file in os.listdir(cat_path)[:100]:
    try:
        img = cv2.imread(os.path.join(cat_path, file))

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # Normalize pixel values
        img = img / 255.0

        data.append(img.flatten())
        labels.append(0)

    except Exception:
        pass

print("Loading Dog Images...")

for file in os.listdir(dog_path)[:100]:
    try:
        img = cv2.imread(os.path.join(dog_path, file))

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # Normalize pixel values
        img = img / 255.0

        data.append(img.flatten())
        labels.append(1)

    except Exception:
        pass

X = np.array(data)
y = np.array(labels)

print(f"\nTotal Images Loaded: {len(X)}")
print("Dataset Shape:", X.shape)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Model...")

model = LinearSVC(max_iter=10000)

model.fit(X_train, y_train)

print("Training Completed!")

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy*100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))