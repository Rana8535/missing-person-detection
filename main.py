import cv2, sys, numpy, os
import requests
import json
import time
import datetime
import argparse
import requests
from datetime import datetime

import time
import socket
import subprocess

def send_last_seen_info(name, location):
    url = "http://127.0.0.1:5000/api/add_last_seen"
    payload = {
        "person_name": name,
        "location": location,
        "timestamp": datetime.now().isoformat()
    }

    headers = {"Content-Type": "application/json"}

    print(f"Sending payload: {payload}")

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = requests.post(url, json=payload, headers=headers)
            response.raise_for_status()
            # Print response
            if response.ok:
                print("Success:", response.json())
            else:
                print("Error:", response.status_code, response.text)
            return
        except requests.exceptions.RequestException as e:
            print(f"Error sending last seen info (attempt {attempt+1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2)
            else:
                print("Failed to send last seen info after multiple attempts.")



# construct the argument parse and parse the arguments
ap = argparse.ArgumentParser()
ap.add_argument("-t", "--thresh", required=True,
    help = "recognition threshold")

ap.add_argument("-l", "--loc", required=True,
    help = "Location name without space")

args = vars(ap.parse_args())


location = args['loc']
thressHoldFaceMatch = int(args['thresh'])

# Check if server is running
def is_server_running(host='127.0.0.1', port=5000):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(1)
            result = sock.connect_ex((host, port))
            return result == 0
    except:
        return False

if not is_server_running():
    print("Server not running, starting server...")
    subprocess.Popen(['python', 'app.py'])
    time.sleep(5)  # wait for server to start

size = 2
fn_haar = 'haarcascade_frontalface_default.xml'
fn_dir = 'att_faces'

model_file = "trained_model.yml"

# Part 1: Create fisherRecognizer
print('Training or loading model...')

# Create a list of images and a list of corresponding names
(images, lables, names, id) = ([], [], {}, 0)

(im_width, im_height) = (112, 92)

# Always populate names from directories
for (subdirs, dirs, files) in os.walk(fn_dir):
    for subdir in dirs:
        names[id] = subdir
        subjectpath = os.path.join(fn_dir, subdir)
        for filename in os.listdir(subjectpath):
            f_name, f_extension = os.path.splitext(filename)
            if(f_extension.lower() not in ['.png','.jpg','.jpeg','.gif','.pgm']):
                print("Skipping "+filename+", wrong file type")
                continue
            path = subjectpath + '/' + filename
            lable = id
            img = cv2.imread(path, 0)
            if img is not None:
                img = cv2.resize(img, (im_width, im_height))
                images.append(img)
                lables.append(int(lable))
        id += 1

# Check if model file exists
if os.path.exists(model_file):
    model = cv2.face.LBPHFaceRecognizer_create()
    model.read(model_file)
    print("Loaded trained model from file.")
else:
    # Create a Numpy array from the two lists above
    (images, lables) = [numpy.array(lis) for lis in [images, lables]]

    # OpenCV trains a model from the images
    model = cv2.face.LBPHFaceRecognizer_create()
    model.train(images, lables)

    # Save the trained model
    model.write(model_file)
    print("Model trained and saved to file.")

# Part 2: Use fisherRecognizer on camera stream
haar_cascade = cv2.CascadeClassifier(fn_haar)
webcam = cv2.VideoCapture(0)

confimation_frame_count = 0

while True:

    # Loop until the camera is working
    rval = False
    while(not rval):
        # Put the image from the webcam into 'frame'
        (rval, frame) = webcam.read()
        if(not rval):
            print("Failed to open webcam. Trying again...")

        
    # Flip the image (optional)
    frame=cv2.flip(frame,1,0)

    # Convert to grayscalel
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Resize to speed up detection (optinal, change size above)
    mini = cv2.resize(gray, (int(gray.shape[1] / size), int(gray.shape[0] / size)))

    # Detect faces and loop through each one
    faces = haar_cascade.detectMultiScale(mini)
    for i in range(len(faces)):
        face_i = faces[i]

        # Coordinates of face after scaling back by `size`
        (x, y, w, h) = [v * size for v in face_i]
        face = gray[y:y + h, x:x + w]
        face_resize = cv2.resize(face, (im_width, im_height))

        # Try to recognize the face
        prediction = model.predict(face_resize)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

        # [1]
        # Write the name of recognized face
        #cv2.putText(frame,'%s - %.0f' % (names[prediction[0]],prediction[1]),(x-10, y-10), cv2.FONT_HERSHEY_PLAIN,1,(0, 255, 0))
        if prediction[0] in names and prediction[1] < thressHoldFaceMatch:
            cv2.putText(frame,'%s - %.0f' % (names[prediction[0]],prediction[1]),(x-10, y-10), cv2.FONT_HERSHEY_PLAIN,1,(0, 255, 0))
            confimation_frame_count += 1
            if confimation_frame_count >= 10:
                confimation_frame_count = 10
                print("sending to server..")
                send_last_seen_info(names[prediction[0]], location)
            
        else:
            cv2.putText(frame,'Not recognized',(x-10, y-10), cv2.FONT_HERSHEY_PLAIN,1,(0, 0, 255))
            confimation_frame_count = 0



    cv2.imshow('Camera', frame)


    
    Key = cv2.waitKey(1)
    if Key == 27:
        cv2.destroyAllWindows()
        break
        
   
    
  

        



        
