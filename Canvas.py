import cv2
import numpy as np
import mediapipe as mp
import pyttsx3
import speech_recognition as sr
from collections import deque

# Initialize voice engine (no AI voice prompts during function use)
engine = pyttsx3.init()

def speak(text):
    engine.say(text)
    engine.runAndWait()

# Speech recognizer
recognizer = sr.Recognizer()

def listen_for_command():
    with sr.Microphone() as source:
        print("Listening for command...")
        audio = recognizer.listen(source, phrase_time_limit=3)
        try:
            command = recognizer.recognize_google(audio)
            print("Recognized: ", command)
            return command.lower()
        except sr.UnknownValueError:
            print("Could not understand audio")
        except sr.RequestError:
            print("Speech Recognition service failed")
    return ""

# Drawing points deque
bpoints = [deque(maxlen=1024)]
gpoints = [deque(maxlen=1024)]
rpoints = [deque(maxlen=1024)]
ypoints = [deque(maxlen=1024)]

blue_index = green_index = red_index = yellow_index = 0

kernel = np.ones((5, 5), np.uint8)
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]
colorIndex = 0

# Shape Drawing
draw_shape = None
shape_start = None
font_scale = 1.0
font = cv2.FONT_HERSHEY_SIMPLEX

# Canvas setup
paintWindow = np.ones((720, 1280, 3), dtype=np.uint8) * 255

cv2.namedWindow('Paint', cv2.WINDOW_AUTOSIZE)

# Mediapipe setup
mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=2, min_detection_confidence=0.75)
mpDraw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
ret = True

# Gesture smoothing
alpha = 0.6
filtered_center = (0, 0)

while ret:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    framergb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    h, w, _ = frame.shape
    paintWindow[0:65, :] = 255

    # Draw tool buttons
    tools = ["CLEAR", "BLUE", "GREEN", "RED", "YELLOW"]
    for i, tool in enumerate(tools):
        x1, x2 = 40 + i*120, 140 + i*120
        paintWindow = cv2.rectangle(paintWindow, (x1, 1), (x2, 65), colors[i-1] if i else (0, 0, 0), 2)
        cv2.putText(paintWindow, tool, (x1+10, 33), font, 0.5, (0, 0, 0), 2)

    result = hands.process(framergb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark
            index_finger = (int(lm[8].x * w), int(lm[8].y * h))
            thumb = (int(lm[4].x * w), int(lm[4].y * h))

            filtered_center = (
                int(alpha * filtered_center[0] + (1 - alpha) * index_finger[0]),
                int(alpha * filtered_center[1] + (1 - alpha) * index_finger[1])
            )

            cv2.circle(frame, filtered_center, 5, (0, 255, 0), -1)

            if thumb[1] - index_finger[1] < 30:
                # Drawing shape
                if draw_shape:
                    if draw_shape == "circle" and shape_start:
                        radius = int(np.linalg.norm(np.array(filtered_center) - np.array(shape_start)))
                        cv2.circle(paintWindow, shape_start, radius, colors[colorIndex], 2)
                        draw_shape = None
                    elif draw_shape == "rectangle" and shape_start:
                        cv2.rectangle(paintWindow, shape_start, filtered_center, colors[colorIndex], 2)
                        draw_shape = None
                    elif draw_shape == "triangle" and shape_start:
                        pt1 = shape_start
                        pt2 = filtered_center
                        pt3 = (shape_start[0], filtered_center[1])
                        cv2.drawContours(paintWindow, [np.array([pt1, pt2, pt3])], 0, colors[colorIndex], 2)
                        draw_shape = None
                else:
                    bpoints.append(deque(maxlen=512))
                    gpoints.append(deque(maxlen=512))
                    rpoints.append(deque(maxlen=512))
                    ypoints.append(deque(maxlen=512))
                    blue_index += 1
                    green_index += 1
                    red_index += 1
                    yellow_index += 1

            elif filtered_center[1] <= 65:
                if 40 <= filtered_center[0] <= 140:
                    bpoints = [deque(maxlen=512)]
                    gpoints = [deque(maxlen=512)]
                    rpoints = [deque(maxlen=512)]
                    ypoints = [deque(maxlen=512)]
                    paintWindow[67:, :, :] = 255
                    blue_index = green_index = red_index = yellow_index = 0
                elif 160 <= filtered_center[0] <= 255:
                    colorIndex = 0
                elif 275 <= filtered_center[0] <= 370:
                    colorIndex = 1
                elif 390 <= filtered_center[0] <= 485:
                    colorIndex = 2
                elif 505 <= filtered_center[0] <= 600:
                    colorIndex = 3
            else:
                if colorIndex == 0:
                    bpoints[blue_index].appendleft(filtered_center)
                elif colorIndex == 1:
                    gpoints[green_index].appendleft(filtered_center)
                elif colorIndex == 2:
                    rpoints[red_index].appendleft(filtered_center)
                elif colorIndex == 3:
                    ypoints[yellow_index].appendleft(filtered_center)

            mpDraw.draw_landmarks(frame, hand_landmarks, mpHands.HAND_CONNECTIONS)

    else:
        bpoints.append(deque(maxlen=512))
        gpoints.append(deque(maxlen=512))
        rpoints.append(deque(maxlen=512))
        ypoints.append(deque(maxlen=512))
        blue_index += 1
        green_index += 1
        red_index += 1
        yellow_index += 1

    points = [bpoints, gpoints, rpoints, ypoints]
    for i in range(len(points)):
        for j in range(len(points[i])):
            for k in range(1, len(points[i][j])):
                if points[i][j][k - 1] is None or points[i][j][k] is None:
                    continue
                cv2.line(frame, points[i][j][k - 1], points[i][j][k], colors[i], 2)
                cv2.line(paintWindow, points[i][j][k - 1], points[i][j][k], colors[i], 2)

    cv2.imshow("Paint", paintWindow)
    cv2.imshow("Output", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('v'):
        command = listen_for_command()
        if "circle" in command:
            draw_shape = "circle"
            shape_start = filtered_center
        elif "rectangle" in command:
            draw_shape = "rectangle"
            shape_start = filtered_center
        elif "triangle" in command:
            draw_shape = "triangle"
            shape_start = filtered_center
        elif "save" in command:
            cv2.imwrite("drawing.png", paintWindow)
            print("Saved drawing as drawing.png")
        elif "font" in command:
            if "small" in command:
                font_scale = 0.5
            elif "medium" in command:
                font_scale = 1.0
            elif "large" in command:
                font_scale = 1.5

cap.release()
cv2.destroyAllWindows()
<>what should i do :