import face_recognition
import os
import pickle

UPLOAD_FOLDER = "uploads"
ENCODING_FILE = "encodings/user_encoding.pkl"

def generate_encoding():
    encodings = []

    for file in os.listdir(UPLOAD_FOLDER):
        path = os.path.join(UPLOAD_FOLDER, file)

        image = face_recognition.load_image_file(path)
        face_enc = face_recognition.face_encodings(image)

        if len(face_enc) > 0:
            encodings.append(face_enc[0])

    if len(encodings) == 0:
        return False

    # Average encoding (important 🔥)
    avg_encoding = sum(encodings) / len(encodings)

    os.makedirs("encodings", exist_ok=True)

    with open(ENCODING_FILE, "wb") as f:
        pickle.dump(avg_encoding, f)

    return True