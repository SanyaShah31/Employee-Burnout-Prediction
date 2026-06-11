import face_recognition
import pickle

ENCODING_FILE = "encodings/user_encoding.pkl"

def load_user_encoding():
    with open(ENCODING_FILE, "rb") as f:
        return pickle.load(f)

def recognize_face(frame, known_encoding):
    rgb = frame[:, :, ::-1]

    faces = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, faces)

    for (top, right, bottom, left), face_enc in zip(faces, encodings):
        match = face_recognition.compare_faces([known_encoding], face_enc)[0]

        if match:
            return True, (top, right, bottom, left)

    return False, None