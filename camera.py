import cv2
import os
from deepface import DeepFace
import pickle
import pandas as pd
import datetime
import csv
import time
from scipy.spatial.distance import cosine

# =========================
# LOAD MODELS
# =========================
burnout_model = pickle.load(open("models/burnout_model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))
feature_names = pickle.load(open("models/feature_names.pkl", "rb"))

UPLOAD_FOLDER = "uploads"

known_embeddings = []
known_names = []

# =========================
# LOAD FACES
# =========================
def load_known_faces():
    global known_embeddings, known_names

    known_embeddings = []
    known_names = []

    for img_name in os.listdir(UPLOAD_FOLDER):
        path = os.path.join(UPLOAD_FOLDER, img_name)

        try:
            emb = DeepFace.represent(
                path,
                model_name="Facenet",
                enforce_detection=False
            )[0]["embedding"]

            name = img_name.split("_")[0]

            known_embeddings.append(emb)
            known_names.append(name)

        except:
            continue

# =========================
# FAST MATCH
# =========================
def fast_match(frame):
    try:
        emb = DeepFace.represent(
            frame,
            model_name="Facenet",
            enforce_detection=False
        )[0]["embedding"]

        for i, kemb in enumerate(known_embeddings):
            dist = cosine(emb, kemb)

            if dist < 0.5:
                return True, known_names[i]

    except:
        pass

    return False, "Unknown"

# =========================
# EMOTION SCORE
# =========================
emotion_to_score = {
    "angry": 5, "sad": 4, "fear": 3,
    "disgust": 3, "neutral": 2,
    "surprise": 1, "happy": 0
}

# =========================
# AI SUGGESTION
# =========================
def ai_suggestion(burnout):
    if "High" in burnout:
        return "⚠️ Take rest, reduce workload"
    elif "Low" in burnout:
        return "✅ You are doing well"
    return ""

# =========================
# PREDICT
# =========================
def predict_burnout(emotion, user_data, working_time):
    score = emotion_to_score.get(emotion.lower(), 2)

    data = {col: 0 for col in feature_names}

    for col in feature_names:
        c = col.lower()

        if "emotion" in c:
            data[col] = score
        elif "age" in c:
            data[col] = user_data.get("age", 25)
        elif "working" in c:
            data[col] = working_time
        elif "break" in c:
            data[col] = user_data.get("break_time", 1)
        elif "overtime" in c:
            data[col] = user_data.get("overtime", 0)
        elif "stress" in c:
            data[col] = user_data.get("stress", 5)
        elif "task" in c:
            data[col] = user_data.get("task", 70)

    df = pd.DataFrame([data])[feature_names]
    scaled = scaler.transform(df)

    pred = burnout_model.predict(scaled)[0]

# 🔥 override logic
    if (
        user_data.get("stress", 5) >= 8 or
        working_time >= 10 or
        user_data.get("overtime", 0) >= 3
    ):
        return "High Burnout 🔴"

    return "High Burnout 🔴" if pred == 1 else "Low Burnout 🟢"

# =========================
# SAVE HISTORY (SAFE)
# =========================
last_save_time = 0

def save_history(name, emotion, burnout, user_data, working_time):
    file = "burnout_history.csv"

    burnout_clean = burnout.replace("🔴","").replace("🟢","")

    row = [
        name,
        emotion,
        burnout_clean,
        user_data.get("age"),
        working_time,
        user_data.get("break_time"),
        user_data.get("overtime"),
        user_data.get("stress"),
        user_data.get("task"),
        str(datetime.datetime.now())
    ]

    file_exists = os.path.isfile(file)

    with open(file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "Name", "Emotion", "Burnout",
                "Age", "WorkingHours",
                "BreakTime", "Overtime",
                "Stress", "Task",
                "Time"
            ])

        writer.writerow(row)

# =========================
# CAMERA STREAM
# =========================
def generate_frames(user_data):

    load_known_faces()

    cap = cv2.VideoCapture(0)

    start_time = time.time()

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    while True:
        success, frame = cap.read()
        if not success:
            break

        small = cv2.resize(frame, (320,240))

        # =========================
        # FACE DETECTION (BOX)
        # =========================
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        recognized, name = fast_match(small)

        # =========================
        # EMOTION
        # =========================
        try:
            analysis = DeepFace.analyze(
                small,
                actions=['emotion'],
                enforce_detection=False
            )
            emotion = analysis[0]['dominant_emotion']
        except:
            emotion = "Unknown"

        working_time = int((time.time() - start_time) / 60)

        burnout = "N/A"
        suggestion = ""

        if recognized and emotion != "Unknown":
            burnout = predict_burnout(emotion, user_data, working_time)
            suggestion = ai_suggestion(burnout)

            save_history(name, emotion, burnout, user_data, working_time)

        # =========================
        # DRAW FACE BOX
        # =========================
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x,y), (x+w,y+h),
                          (0,255,0) if recognized else (0,0,255), 2)

        # =========================
        # DISPLAY TEXT
        # =========================
        cv2.putText(frame, f"{name if recognized else 'Unknown'}",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0,255,0) if recognized else (0,0,255), 2)

        cv2.putText(frame, f"Emotion: {emotion}",
                    (20,80), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255,255,255), 2)

        cv2.putText(frame, burnout,
                    (20,120), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0,255,255), 2)

        cv2.putText(frame, suggestion,
                    (20,160), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255,200,0), 2)

        # ALERT
        if "High" in burnout:
            cv2.putText(frame, "⚠️ HIGH STRESS ALERT",
                        (20,200), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (0,0,255), 3)

        # =========================
        # STREAM
        # =========================
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()