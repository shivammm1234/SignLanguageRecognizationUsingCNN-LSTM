import os
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import pickle
from collections import deque
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# -------------------------------
# Reduce TensorFlow Warnings
# -------------------------------
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# -------------------------------
# Configuration
# -------------------------------
SEQ_LEN = 30
IMG_SIZE = 128

MODEL_PATH = r"C:\Users\Suyash\Desktop\major\final_gesture_model.h5"
ENCODER_PATH = r"C:\Users\Suyash\Desktop\major\label_encoder.pkl"

# -------------------------------
# Load Model & Encoder
# -------------------------------
print("[INFO] Loading model and label encoder...")
model = tf.keras.models.load_model(MODEL_PATH)
with open(ENCODER_PATH, "rb") as f:
    le = pickle.load(f)
print("[INFO] Model loaded successfully.")

# -------------------------------
# Initialize MediaPipe (once)
# -------------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)
mp_drawing = mp.solutions.drawing_utils

# -------------------------------
# Hand extraction
# -------------------------------
def extract_hand_frame(frame):
    """Detect and crop hand from the frame."""
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        coords = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]
        x_min = max(min(x for x, _ in coords) - 10, 0)
        y_min = max(min(y for _, y in coords) - 10, 0)
        x_max = min(max(x for x, _ in coords) + 10, w)
        y_max = min(max(y for _, y in coords) + 10, h)
        crop = frame[y_min:y_max, x_min:x_max]
        if crop.size == 0:
            crop = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        else:
            crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
    else:
        crop = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

# -------------------------------
# Prediction
# -------------------------------
def predict_gesture(seq):
    arr = np.array(seq, dtype=np.float32)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)  # (1, 30, 128, 128, 3)
    preds = model.predict(arr, verbose=0)[0]
    label = le.inverse_transform([np.argmax(preds)])[0]
    conf = float(np.max(preds))
    return label, conf

# -------------------------------
# Main Prediction Loop
# -------------------------------
def run_prediction(video_source=0):
    cap = cv2.VideoCapture(video_source, cv2.CAP_DSHOW)  # <-- prevents freezing on Windows
    buffer = deque(maxlen=SEQ_LEN)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    print("[INFO] Press 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame not captured, skipping...")
            continue

        frame = cv2.flip(frame, 1)  # Mirror view
        hand_crop = extract_hand_frame(frame)
        buffer.append(hand_crop)

        display_frame = frame.copy()

        # Draw landmarks
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        if results.multi_hand_landmarks:
            for landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    display_frame, landmarks, mp_hands.HAND_CONNECTIONS)

        if len(buffer) == SEQ_LEN:
            label, conf = predict_gesture(list(buffer))
            text = f"{label} ({conf*100:.1f}%)"
            cv2.putText(display_frame, text, (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            print(f"Gesture: {label} | Confidence: {conf*100:.1f}%")

        cv2.imshow("Gesture Prediction", display_frame)

        # ---- Non-blocking wait ----
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    hands.close()
    cv2.destroyAllWindows()
    print("\n[INFO] Exited successfully.")

# -------------------------------
# Entry Point
# -------------------------------
if __name__ == "__main__":
    run_prediction(0)
