import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ======================
# LOAD MODEL
# ======================
model = load_model("gesture_model.h5")

cap = cv2.VideoCapture(0)

# 🔥 MUST MATCH TRAINING (10 classes)
labels = [
    "00",
    "01_palm",
    "02_l",
    "03_fist",
    "04_fist_moved",
    "05_thumb",
    "06_index",
    "07_ok",
    "08_palm_moved",
    "09_c"
]

IMG_SIZE = 64

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Flip for mirror view
    frame = cv2.flip(frame, 1)

    img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))

    pred = model.predict(img, verbose=0)

    class_index = np.argmax(pred)
    confidence = np.max(pred)

    # safety check (VERY IMPORTANT)
    if class_index < len(labels):
        label = labels[class_index]
    else:
        label = "Unknown"

    cv2.putText(frame, f"{label} ({confidence:.2f})",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2)

    cv2.imshow("Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()