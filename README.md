# Missing Person Detection Using ML

This project detects missing persons using face recognition and stores last seen information in a database.

## Prerequisites

- Python 3.x
- Webcam
- Install dependencies: `pip install flask flask-sqlalchemy opencv-python numpy requests`

## Steps to Run

### Step 1: Start the Web App and Register Missing Person

1. Run the Flask app:
   ```
   python app.py
   ```
2. Open browser to `http://127.0.0.1:5000`
3. Register or login as user.
4. Register missing person details (name, age, etc.). The name must match the folder name used in training.

### Step 2: Train the Face Recognition Model

1. Capture face images for the missing person:
   ```
   python train.py <person_name>
   ```
   Replace `<person_name>` with the name registered in the app (e.g., `python train.py ankur`).
2. Move your head around to capture 50 diverse samples. Press ESC to stop early.

### Step 3: Run Detection and Send Data

1. Run the detection script:
   ```
   python main.py -t <threshold> -l <location>
   ```
   - `<threshold>`: Recognition threshold (e.g., 50). Lower values are stricter.
   - `<location>`: Location name without spaces (e.g., home).

2. The script will detect faces. When a registered person is recognized for 10 consecutive frames, it sends the last seen info (location and timestamp) to the server.

3. Check the web app for last seen history.

## Files

- `app.py`: Flask web app for registration and viewing last seen info.
- `main.py`: Face detection and data sending script.
- `train.py`: Script to capture training images.
- `att_faces/`: Folder for training images.
- `instance/missing_persons.db`: Database file.

## Notes

- Ensure folder names in `att_faces/` match person names in the database (case-insensitive).
- The model is trained automatically in `main.py` if not present.
- For best results, use good lighting and clear faces.
