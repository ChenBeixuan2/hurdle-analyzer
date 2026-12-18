import csv
from datetime import datetime
import os
import cv2 as cv
import mediapipe as mp
#Gives access to the user's computer's clock
import time
#Imports the config tools needed to load an AI model file from the user's hard drive
from mediapipe.tasks import python
#Imports MediaPipe's computer-vision tools, specifically PoseLandmarker
from mediapipe.tasks.python import vision
import math
import streamlit as st
import tempfile
import imageio

st.set_page_config(page_title="3AH", layout="wide")
user_file = st.file_uploader("Upload Your Hurdle Video Here!", type = ["mp4", "mov", "avi", "mkv"])

if user_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete = False, suffix = ".mp4")
    tfile.write(user_file.read())
    tfile.close()
    
    tfile_output = tempfile.NamedTemporaryFile(delete = False, suffix = ".mp4")
    vid_output = tfile_output.name
    tfile_output.close()
    vid = cv.VideoCapture(tfile.name)

    video_col, coach_col = st.columns([3, 2])


    #Defensive code: Checks if camera/video is opened. If not, it prints an error and exits the program
    if vid.isOpened() != True:
        print("Error: Could not open video source.")
        exit()

    fps = vid.get(cv.CAP_PROP_FPS)

    #Tells MediaPipe where to find the downloaded neural network weights in the project folder
    base_options = python.BaseOptions(model_asset_path = 'pose_landmarker_full.task')
    #Packages settings together and tells the AI to expect frames over time in a sequence by setting running mode to video
    options = vision.PoseLandmarkerOptions(base_options = base_options, 
                                        running_mode = vision.RunningMode.VIDEO, 
                                        min_pose_detection_confidence = 0.55, 
                                        min_pose_presence_confidence = 0.65, 
                                        min_tracking_confidence = 0.65,
                                        num_poses = 3
                                        )
    #Builds and activates the AI engine from the settings(options)
    detector = vision.PoseLandmarker.create_from_options(options)

    last_timestamp = -1
    def calculate_angle(h, k, a, width, height):
        h_x, k_x, a_x = h.x * width, k.x * width, a.x * width
        h_y, k_y, a_y = h.y * height, k.y * height, a.y * height
        radians = math.atan2(a_y - k_y, a_x - k_x) - math.atan2(h_y - k_y, h_x - k_x)
        angle = abs(math.degrees(radians))
        if (angle > 180.0):
            angle = 360.0 - angle
        return angle

    def calculate_lean(sh, hip, width, height):
        sh_x, sh_y = sh.x * width, sh.y * height
        hip_x, hip_y = hip.x * width, hip.y * height
        dx = abs(sh_x - hip_x)
        dy = abs(hip_y - sh_y)
        return math.degrees(math.atan2(dx, dy))

    width = int(vid.get(cv.CAP_PROP_FRAME_WIDTH))
    height = int(vid.get(cv.CAP_PROP_FRAME_HEIGHT))
    fps = vid.get(cv.CAP_PROP_FPS)
    vid_o = imageio.get_writer(vid_output, fps = fps, codec = "libx264", pixelformat = "yuv420p")

    smoothing = []
    last_r = None
    missing_frames = 0
    in_air = False
    takeoff_tm = 0
    flight_t = 0.0
    base_hip_y = 0
    frame_count = 0
    floor_y = 0
    hurdle_count = 0
    last_stand_tm = None
    split_t = 0.0
    hurdle_log = []
    lead = None
    last_s_torso = 0
    hip_y_history = []
    with st.spinner("Analyzing Hurdle Mechs..."):
        while True:
            loop_start = time.perf_counter()
            ret, frame = vid.read()

            if ret != True:
                print("Error: Unable to receive next frame    Exiting...")
                break

            #Retrieves the height and width of the frame
            height, width, _ = frame.shape

            frame_count += 1

            if frame_count <= 5:
            #Warns user if the video frame is too blurry
                gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                blur_score = cv.Laplacian(gray, cv.CV_64F).var()
                if blur_score <= 40:
                    cv.putText(frame, "Video is too blurry: Record closer with better lighting or 40 fps", (30, 50), cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2, cv.LINE_AA)
                    vid_o.append_data(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
                    continue
                
            p_frame = cv.resize(frame, (960, int(height * (960 / width)))) if width > 960 else frame
            #Converts OpenCV's BGR color readings into standard RGB for MediaPipe
            rgb_frame = cv.cvtColor(p_frame, cv.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format = mp.ImageFormat.SRGB, data = rgb_frame)

            #Checks if the user is using their webcam (They clicked cancel which returns source as 0)
            timestamp_ms = int(vid.get(cv.CAP_PROP_POS_MSEC))
            #Defensive Code: Forces the clock to always move forward by at least 1ms
            timestamp_ms = max(timestamp_ms, last_timestamp + 1)
            last_timestamp = timestamp_ms

            #Gives the converted image and timestamp into the AI model and saves all detected body coordinates inside "results"
            results = detector.detect_for_video(mp_image, timestamp_ms)

            valid_runner = False

            if results.pose_landmarks:
                if last_r is None:
                    #Creates skeleton overlay for the first person the program sees 
                    runner = max(results.pose_landmarks, key = lambda p: math.hypot(p[11].x - p[23].x, p[11].y - p[23].y))
                elif last_r is not None:
                    runner = min(results.pose_landmarks, key = lambda p: math.hypot(((p[23].x + p[24].x) / 2) - last_r[0], ((p[23].y + p[24].y) / 2) - last_r[1]))
                    if math.hypot(((runner[23].x + runner[24].x) / 2) - last_r[0], ((runner[23].y + runner[24].y) / 2)- last_r[1]) > 0.15:
                        runner = None

                if runner is not None:
                    #Loops through all 33 landmarks and converts them into full-frame (x, y) pixel coords
                    raw_landmarks = [(int(lm.x * width), int(lm.y * height)) for lm in runner]
                    #Checks which body parts are visible inside the video
                    is_visible = [lm.visibility > 0.4 and 0 <= lm.x <= 1 and 0 <= lm.y <= 1 for lm in runner]

                    torso_height = math.hypot(raw_landmarks[11][0] - raw_landmarks[23][0], raw_landmarks[11][1] - raw_landmarks[23][1])

                    if runner[23].visibility >= runner[24].visibility:
                        sh_idx, hip_idx = 11, 23
                    else:
                        sh_idx, hip_idx = 12, 24

                    torso_angle = calculate_lean(runner[sh_idx], runner[hip_idx], width, height)

                    if torso_height < height * 0.025:
                        #Warns user if the runner is too far away (less than 10% of frame height)
                        cv.putText(frame, "Runner is too far away: Record a closer video", (30, 50), cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2, cv.LINE_AA)
                    elif torso_angle <= 55:
                        valid_runner = True
                        last_s_torso = torso_height
                        last_r = ((raw_landmarks[23][0] + raw_landmarks[24][0]) / (2 * width), (raw_landmarks[23][1] + raw_landmarks[24][1]) / (2 * height))
                        missing_frames = 0
                        #Responsiveness factor at 55%
                        alpha = 0.55

                        #On the first frame where a person appears, sets starting positions directly to raw coords
                        if not smoothing:
                            smoothing = raw_landmarks
                        #On every frame after the first, blends new raw positions with previous smoothed positions
                        else:
                            upd_smoothing = []
                            for (rx, ry), (sx, sy) in zip(raw_landmarks, smoothing):
                                fast_x = int(alpha * rx + (1 - alpha) * sx)
                                fast_y = int(alpha * ry + (1 - alpha) * sy)
                                upd_smoothing.append((fast_x, fast_y))
                            smoothing = upd_smoothing

                        dot_rad = max(2, int(torso_height * 2 * 0.03))
                        line_th = max(2, int(torso_height * 2 * 0.015))
                        font_scale = max(0.35, min(0.85, (torso_height *2) / 300.0))
                        text_th = 1 if font_scale < 0.55 else 2

                        #Loops through MediaPipe's built-in list of anatomical bone connections
                        for connection in vision.PoseLandmarksConnections.POSE_LANDMARKS:
                            #Skips any bone line connected to the face (0-10) while removing spiderweb clutter
                            if 0 <= connection.start <= 10 or 0 <= connection.end <= 10:
                                continue
                            #If body parts leave the frame, the bone line disappears instead of stretching across the screen
                            if not (is_visible[connection.start] and is_visible[connection.end]):
                                continue
                            start_p = smoothing[connection.start]
                            end_p = smoothing[connection.end]
                            cv.line(frame, start_p, end_p, (0, 255, 0), line_th)

                        #Loops through every smoothed joint coord along with its index number "r" (0-32)
                        for r, (cx, cy) in enumerate(smoothing):
                            #Skips drawing dots on the runner's face
                            if 0 <= r <= 10:
                                continue
                            #Skips drawing out-of-frame joint dots
                            if not is_visible[r]:
                                continue
                            cv.circle(frame, (cx, cy), dot_rad, (255, 255, 255), cv.FILLED)

                        left_knee_angle = 180
                        right_knee_angle = 180

                        avg_hip_x = (smoothing[23][0] + smoothing[24][0]) / 2
                        mvmnt_r = smoothing[0][0] >= avg_hip_x
                        d_left_lead = (smoothing[27][0] >= smoothing[28][0]) if mvmnt_r else (smoothing[27][0] <= smoothing[28][0])
                        is_left_lead = d_left_lead if lead is None else lead

                        if is_left_lead:
                            left_label = "Lead Leg"
                            left_color = (0, 255, 0)
                            right_label = "Trail leg"
                            right_color = (255, 0, 0)
                        else:
                            left_label = "Trail Leg"
                            left_color = (255, 0, 0)
                            right_label = "Lead leg"
                            right_color = (0, 255, 0)

                        if is_visible[23] and is_visible[25] and is_visible[27]:
                            left_knee_angle = calculate_angle(runner[23], runner[25], runner[27], width, height)
                            lx, ly = smoothing[25]
                            left_knee_pos = (lx - 30, ly + 35)
                            cv.putText(frame, f"{left_label}: {int(left_knee_angle)} deg", left_knee_pos, cv.FONT_HERSHEY_SIMPLEX, font_scale, left_color, text_th, cv.LINE_AA)

                        if is_visible[11] and is_visible[12]:
                            lx, ly = smoothing[11]
                            rx, ry = smoothing[12]
                            neck_pos = ((lx + rx) // 2, (ly + ry) // 2)
                            cv.circle(frame, neck_pos, dot_rad, (255, 255, 255), cv.FILLED)

                        if is_visible[24] and is_visible[26] and is_visible[28]:
                            right_knee_angle = calculate_angle(runner[24], runner[26], runner[28], width, height)
                            rx, ry = smoothing[26]
                            right_knee_pos = (rx - 60, ry + 35)
                            cv.putText(frame, f"{right_label}: {int(right_knee_angle)} deg", right_knee_pos, cv.FONT_HERSHEY_SIMPLEX, font_scale, right_color, text_th, cv.LINE_AA)

                        if is_visible[sh_idx] and is_visible[hip_idx]:
                            hx, hy = smoothing[hip_idx]
                            hip_pos = (hx - 20, hy - 30)
                            cv.putText(frame, f"Lean: {int(torso_angle)} deg", hip_pos, cv.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), text_th, cv.LINE_AA)


                        hips_y = [smoothing[h][1] for h in (23, 24) if is_visible[h]]
                        ankles_y = [smoothing[a][1] for a in (27, 28) if is_visible[a]]

                        if hips_y:
                            avg_hip_y =sum(hips_y) // len(hips_y)
                            if not in_air:
                                hip_y_history.append(avg_hip_y)
                                if len(hip_y_history) > 15:
                                    hip_y_history.pop(0)
                            if len(hip_y_history) >= 6:
                                baseline_hip_y = sorted(hip_y_history)[len(hip_y_history) // 2]
                                hip_lift = baseline_hip_y - avg_hip_y

                                if not in_air and hip_lift > torso_height * 0.28 and min(left_knee_angle, right_knee_angle) < 95 and torso_angle < 50 and max(left_knee_angle, right_knee_angle) > 125:
                                    in_air = True
                                    takeoff_tm = timestamp_ms
                                    lead = d_left_lead
                                elif in_air and (timestamp_ms - takeoff_tm) > 200 and (hip_lift < torso_height * 0.12):
                                    flight_t = (timestamp_ms - takeoff_tm) / 1000.0
                                    hurdle_count += 1
                                    in_air = False
                                    if last_stand_tm is not None:
                                        split_t = (timestamp_ms - last_stand_tm) / 1000.0
                                    else:
                                        split_t = 0.0
                                    last_stand_tm = timestamp_ms

                                    hurdle_log.append({"Hurdle(s)": hurdle_count, 
                                                "Flight Seconds": round(flight_t, 2), 
                                                "Split Seconds": round(split_t, 2), 
                                                "Lead Knee Degrees": int(max(left_knee_angle, right_knee_angle)), 
                                                "Trail Knee Degrees": int(min(left_knee_angle, right_knee_angle)), 
                                                "Lead Degrees": int(torso_angle)
                                                })

                        f_status = "Airborne" if in_air else "Grounded"
                        cv.putText(frame, f"{f_status} \nLast Flight: {flight_t:.2f}s \nHurdles: {hurdle_count}\nHurdle Split: {split_t:.2f}s", (30, 50), cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv.LINE_AA)
                        last_r = ((runner[23].x + runner[24].x) / 2, (runner[23].y + runner[24].y) / 2)

            if not valid_runner:
                missing_frames += 1
                if missing_frames > 5: 
                    floor_y = 0
                    last_r = None
                    smoothing = []
                    base_hip_y = 0
                    in_air = False
                    lead = None
                    hip_y_history = []

            vid_o.append_data(cv.cvtColor(frame, cv.COLOR_BGR2RGB))



    #Safely and fully exits camera every time
    vid.release()
    vid_o.close()
    with video_col:
        with open(vid_output, "rb") as v_file:
            st.video(v_file.read(), width = 400)
    
    for path in (tfile.name, vid_output):
        try: 
            os.remove(path)
        except OSError: 
            pass

    if hurdle_log:
        os.makedirs("Results", exist_ok = True)
        filename = f"Results/hurdle_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        with open(filename, mode = "w", newline = "") as f:
            logger = csv.writer(f)
            header = ["Metric"] + [f" Hurdle {row['Hurdle(s)']}" for row in hurdle_log] 
            logger.writerow(header)
            for key in hurdle_log[0].keys():
                if key == "Hurdle(s)":
                    continue
                logger.writerow([key] + [f" {row[key]}" for row in hurdle_log])