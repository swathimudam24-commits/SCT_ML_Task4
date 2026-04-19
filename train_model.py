import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# ======================
# PATH
# ======================
DATADIR = r"C:\Users\swath\Downloads\archive (2)\leapGestRecog"
IMG_SIZE = 64

data = []
labels = []

print("Loading dataset...")

# ======================
# LOAD DATA (3 LEVEL STRUCTURE FIX)
# ======================
for folder in os.listdir(DATADIR):
    folder_path = os.path.join(DATADIR, folder)

    if not os.path.isdir(folder_path):
        continue

    print("Main folder:", folder)

    for subfolder in os.listdir(folder_path):
        sub_path = os.path.join(folder_path, subfolder)

        if not os.path.isdir(sub_path):
            continue

        print("  Subfolder:", subfolder)

        for img_file in os.listdir(sub_path):
            img_path = os.path.join(sub_path, img_file)

            # 🔥 SUPPORT PNG ONLY (your dataset)
            if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            data.append(img)
            labels.append(int(folder))   # 00–09

print("Total images loaded:", len(data))

# ======================
# SAFETY CHECK
# ======================
if len(data) == 0:
    print("ERROR: No images loaded. Check dataset structure!")
    exit()

# ======================
# PREPROCESS
# ======================
X = np.array(data, dtype=np.float32) / 255.0
y = np.array(labels)

y = to_categorical(y, num_classes=10)

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ======================
# MODEL
# ======================
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Training...")

history = model.fit(
    X_train, y_train,
    epochs=5,
    validation_data=(X_test, y_test)
)

model.save("gesture_model.h5")

# ======================
# GRAPH
# ======================
plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='val')
plt.legend()
plt.show()