
# main.py
import os
import cv2
import numpy as np
import face_recognition
from datetime import datetime
import pandas as pd

# Set up paths
KNOWN_IMAGES_DIR = 'Images_Attendance'
UNKNOWN_IMAGES_DIR = 'Unknown'
ATTENDANCE_FILE = 'Attendance.csv'

# Load known images and encode faces
def load_known_faces():
    images = []
    names = []
    for filename in os.listdir(KNOWN_IMAGES_DIR):
        img = cv2.imread(os.path.join(KNOWN_IMAGES_DIR, filename))
        if img is not None:
            images.append(img)
            names.append(os.path.splitext(filename)[0])
    encodings = [face_recognition.face_encodings(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))[0] for img in images]
    return names, encodings

# Mark attendance
def mark_attendance(name):
    now = datetime.now()
    time_str = now.strftime('%H:%M:%S')
    date_str = now.strftime('%d/%m/%Y')
    if not os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, 'w') as f:
            f.write('Name,Time,Date\n')
    df = pd.read_csv(ATTENDANCE_FILE)
    if not ((df['Name'] == name) & (df['Date'] == date_str)).any():
        with open(ATTENDANCE_FILE, 'a') as f:
            f.write(f'{name},{time_str},{date_str}\n')

# Save unknown face
def save_unknown_face(face_img):
    if not os.path.exists(UNKNOWN_IMAGES_DIR):
        os.makedirs(UNKNOWN_IMAGES_DIR)
    now = datetime.now().strftime('%Y%m%d%H%M%S')
    filename = os.path.join(UNKNOWN_IMAGES_DIR, f'unknown_{now}.jpg')
    cv2.imwrite(filename, face_img)

# Run webcam and recognize
def run_face_recognition():
    names, known_encodings = load_known_faces()
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for face_encoding, face_location in zip(face_encodings, face_locations):
            matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.5)
            face_distances = face_recognition.face_distance(known_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)

            if matches[best_match_index]:
                name = names[best_match_index]
                mark_attendance(name)
            else:
                name = 'Unknown'
                top, right, bottom, left = [v * 4 for v in face_location]
                save_unknown_face(frame[top:bottom, left:right])

            top, right, bottom, left = [v * 4 for v in face_location]
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, bottom + 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow('Webcam', frame)
        if cv2.waitKey(10) == 13:  # Enter key
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    run_face_recognition()
