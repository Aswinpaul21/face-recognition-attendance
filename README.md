
# Face Recognition Attendance System

This project uses real-time face recognition to automatically mark attendance and log the data into a CSV file.

## Features

- ✅ Real-time face detection using OpenCV and face_recognition
- 🧠 Automatic encoding of known faces from `Images_Attendance/`
- 🕒 Attendance marking with name, time, and date (no duplicates)
- 📸 Stores unrecognized faces in `Unknown/` folder
- 🔔 Simple notification system using print/log
- 🧪 Face match threshold tuning for higher accuracy

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

Add known face images to the `Images_Attendance` folder before running the app.

## Author

Built with ❤️ using Python, OpenCV, and face_recognition.
