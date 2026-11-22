import cv2 as cv
import mediapipe as mp
#Gives acces to the user's computer's clock
import time
#Imports the config tools needed ot load an Ai model file from the user's hard drive
from mediapipe.tasks import python
#Imports Mediapipe's computer-vision tools, specifically PoseLandmarker
from mediapipe.tasks.python import vision
import tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()

file_path = filedialog.askopenfilename(title = "Select Video (or Cancel for Webcam)", filetypes = [("Video Files", "*.mp4 *.mov *.avi *.mkv"), ("All Files", "*.*")])
if (file_path != ""):
    source = file_path
else:
    source = 0
root.destroy()

#Opens user's default camera
vid = cv.VideoCapture(source)


#Defensive code: Checks if camera is opened. If not, it prints an erro and exits the program
if vid.isOpened() != True:
    print("Error: Could not open video source.")
    exit()
#Tells Mediapipe where to find the downloaded neral network weights in the project folder
base_options = python.BaseOptions(model_asset_path = 'pose_landmarker_lite.task')
#Packages setings together and tells the Ai to expect frames over time in a sequence by setting running mode to video
options = vision.PoseLandmarkerOptions(base_options = base_options, running_mode = vision.RunningMode.VIDEO)
#Builds and activates the AI engine from the settings(options)
detector  = vision.PoseLandmarker.create_from_options(options)

#While camera is open, checks if frame was returned successfuly via boolean "ret". 
#If not received successfully, it prints an error and moves on to the next line via "break"
#"frame": retrieved image data
last_timestamp = -1
while True:
    ret, frame = vid.read()

    if ret != True:
        print("Error: Unable to receive frame    Exiting...")
        break
#Converts OpenCV's BGR color readings into standard RGB for MediaPipe
    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = rgb_frame)

#Checks if the user is using their webcam (They clicked cancel which returns source as 0)
    if (source == 0):
        timestamp_ms = time.perf_counter_ns() // 1_000_000
    else:
#Requests exact millisecond mark from OpenCV
        timestamp_ms = int(vid.get(cv.CAP_PROP_POS_MSEC))
#Defensive Code: Since Mediapipe's video mode crashes immediately if 2 frames ever 
# report the exact same time (which sometime shappens at the very start or end of .mp4 files)
#max() comapres the video's timestamp against the last timestamp plus a millisecond and picks whichever is larger
# which forces the clock to always move forward by atleast 1ms
        timestamp_ms = max(timestamp_ms, last_timestamp + 1)
#Saves the number the system just used so the next loops iteration knows what the previous frame's timestamp was
        last_timestamp = timestamp_ms
#Gives the AI the ocnvered image and timestamp into the AI model and saves all detected body coordinates inside "results"
    results = detector.detect_for_video(mp_image, timestamp_ms)

    if results.pose_landmarks:
#Retrieves the height and width of the frame
        height, width, _ = frame.shape
        runner = results.pose_landmarks[0]

        for connection in vision.PoseLandmarksConnections.POSE_LANDMARKS:
            start = runner[connection.start]
            end = runner[connection.end]
            start_p = (int(start.x * width), int(start.y * height))
            end_p = (int(end.x * width), int(end.y * height))
            cv.line(frame, start_p, end_p, (0, 255, 0), 2)

        for landmark in runner:
            cx, cy = int(landmark.x * width), int(landmark.y * height)
            cv.circle(frame, (cx, cy), 5, (255, 255, 255), cv.FILLED)

    cv.imshow('Webcam Feed', frame)
#Exit keybind for the program with a "1ms" cd
    if cv.waitKey(1 if source == 0 else 25) & 0xFF == ord("q"):
        break

#Safely and fully exits camera everytime
vid.release()
cv.destroyAllWindows()
