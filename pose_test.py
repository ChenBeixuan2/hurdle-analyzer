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
import math
import numpy as np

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
options = vision.PoseLandmarkerOptions(base_options = base_options, running_mode = vision.RunningMode.VIDEO, output_segmentation_masks = True)
#Builds and activates the AI engine from the settings(options)
detector  = vision.PoseLandmarker.create_from_options(options)

#While camera is open, checks if frame was returned successfuly via boolean "ret". 
#If not received successfully, it prints an error and moves on to the next line via "break"
#"frame": retrieved image data
last_timestamp = -1
def calculate_angle(h, k, a, width, height):
    h_x, k_x, a_x = h.x * width, k.x * width, a.x * width
    h_y, k_y, a_y = h.y * height, k.y * height, a.y * height
    radians = math.atan2(a_y - k_y, a_x - k_x) - math.atan2(h_y - k_y, h_x - k_x)
    angle = abs(math.degrees(radians))
    if (angle > 180.0):
        angle = 360.0 - angle
    return angle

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

#Retrieves the height and width of the frame
    height, width, _ = frame.shape
    
#If MediaPipe has detected a person
    if results.segmentation_masks:
        #Retrieves the silhouette mask for the first detected runner from the list of detected runners
        mask = results.segmentation_masks[0]
        #Converts MediaPipe's C++ image object to a NumPy array
        mask = mask.numpy_view()
        #Resizes the mask grid so it matches the the exact video frame
        mask = cv.resize(mask, (frame.shape[1], frame.shape[0]))
        #Softens the outer boundary of the mask using a 21x21 blur kernel so edges fade smoothly around runners instead of looking pixelated
        mask = cv.GaussianBlur(mask, (21, 21), 0)
        #Creates a brand new blank black image with the same exact height, width, and 3 color channels (BGR) as frame
        esp = np.zeros_like(frame)
        step = 18
        mesh_color = (0, 255, 0)

#The 2 "for" loops work together to make an 18x18 grid of squares
        #Steps horizontaly across the video's frames from 0 to "width", jumping by "step" pixels at a time to mark each vertical column
        for x in range(0, width, step):
            #Draws a thin 1 pixel vertical line from the very top edge (x, 0) straight down to the bottom edge (x, height)
            cv. line(esp, (x, 0), (x, height), mesh_color, 1)

        #Steps vertically down the video's frames from 0 to "height", jumping by "step" pixels at a time to mark each horizontal row
        for y in range(0, height, step):
                    #Draws a thin horizontal line from the far left edge (0, y) straight across to the far right edge (width, y)
                    cv. line(esp, (0, y), (width, y), mesh_color, 1)
#A nested loop that visits the top left corner of ever (x, y) of every single 18x18 square on the grid one by one
        for y in range (0, height, step):
            for x in range(0, width, step):
                #Figures out which collumn number and row number you are one via (x // step) and (y // step), 
                # adds them together and checks if the sum if even or odd just like alternating squares
                if (((x //step) + (y // step)) % 2 == 0):
                    #On even grid squares, this draws a smooth anti-aliased diagonal line from the square's top left (x, y) to its bottom (x + step, y + step), 
                    # which splits the square into 2 triangles
                    cv.line(esp, (x, y), (x+ step, y + step), mesh_color, 1, cv.LINE_AA)
                else:
                    #On odd grid squares, it draws the diagonal the opposite way
                    cv.line(esp, (x + step, y), (x, y + step), mesh_color, 1, cv.LINE_AA)
        #Sets the transparency to 30% so runner is visible and with the subtle green tint 
        opacity = 0.50
        #Duplicates the 2D grayscale mask across al 3 color channels (BGR) so its shape matches "frame" and scales the 1.0 values down to .30 (while background pixels stay 0.0)
        mask_3d = np.stack([mask] * 3, axis = -1) * opacity
        #Blends the original video and the green layer pixel by pixel where "mask_3d" is 0.0 as its part of the background,
        # It keeps 100% of the original frame; where "mask_3d" 0.30, which is the runner, it mixes 70% pf the real runner (1 - mask_3d) 
        # with 30% green (0.30), then converts the decimals back into whole 0-255 pixel intger via (np.uint8) for OpenCV
        frame = (frame * (1 - mask_3d) + esp * mask_3d).astype(np.uint8)

    if results.pose_landmarks:

#Creates skeleton overlay for the first person the program sees 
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
#Stores the angle in "left_knee_angle" and stores where the knee degree would go on the frame in "knee_pos".
        left_knee_angle = calculate_angle(runner[23], runner[25], runner[27], width, height)
        knee_pos = (int(runner[25].x * width), int(runner[25].y * height))
#Displays on text (knee degree) on frame
        cv.putText(frame, f"{int(left_knee_angle)} degree(s)", knee_pos, cv.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2, cv.LINE_AA)
    cv.imshow('Webcam Feed', frame)
#Exit keybind for the program with a "1ms" cd
    if cv.waitKey(1 if source == 0 else 25) & 0xFF == ord("q"):
        break

#Safely and fully exits camera everytime
vid.release()
cv.destroyAllWindows()
