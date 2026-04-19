import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# =========================
# LOAD MODEL
# =========================
MODEL_PATH = "gesture_model.h5"

if not os.path.exists(MODEL_PATH):
    print("❌ ERROR: gesture_model.h5 not found. Run train_model.py first.")
    exit()

model = load_model(MODEL_PATH)

IMG_SIZE = 64

# =========================
# IMAGE PATH (SIMPLE & SAFE)
# =========================
img_path = "test.png"   # <-- change this to your image name

if not os.path.exists(img_path):
    print("❌ ERROR: Image not found!")
    print("👉 Put your image (png/jpg) in the same folder as predict.py")
    exit()

print("✅ Using image:", img_path)

# =========================
# LOAD IMAGE
# =========================
img = cv2.imread(img_path)

if img is None:
    print("❌ ERROR: Cannot read image")
    exit()

# =========================
# PREPROCESS (same as training)
# =========================
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

img_input = np.array(img_rgb, dtype=np.float32) / 255.0
img_input = img_input.reshape(1, 64, 64, 3)

# =========================
# PREDICT
# =========================
prediction = model.predict(img_input, verbose=0)

class_index = np.argmax(prediction)
confidence = np.max(prediction)

labels = [
    "00", "01_palm", "02_l", "03_fist", "04_fist_moved",
    "05_thumb", "06_index", "07_ok", "08_palm_moved", "09_c"
]

# safety check (in case mismatch)
if class_index >= len(labels):
    print("❌ ERROR: Class mismatch. Check training labels.")
    exit()

print(f"✅ Predicted Gesture: {labels[class_index]}")
print(f"📊 Confidence: {confidence:.2f}")

# =========================
# SHOW IMAGE
# =========================
plt.imshow(img_rgb)
plt.title(f"{labels[class_index]} ({confidence:.2f})")
plt.axis("off")
plt.show()