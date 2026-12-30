
import cv2
import mediapipe as mp
import pygame
import time
import math

from collections import deque, Counter

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# STEP 1: LOAD HAND DETECTION MODEL

model_path = "models/hand_landmarker.task"

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=model_path
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2
)

detector = vision.HandLandmarker.create_from_options(options)


# STEP 2: INITIALISE WEBCAM

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    detector.close()
    exit()

print("Webcam started successfully!")


# STEP 3: GESTURE STABILISATION SETTINGS

hand_histories = {
    "Left": deque(maxlen=7),
    "Right": deque(maxlen=7)
}

REQUIRED_VOTES = 5


# STEP 4: GESTURE COOLDOWN SETTINGS

COOLDOWN_SECONDS = 1.5

last_trigger_time = {
    "Left": 0,
    "Right": 0
}

last_triggered_count = {
    "Left": None,
    "Right": None
}


# STEP 5: CALCULATE ANGLE BETWEEN THREE LANDMARKS

def calculate_angle(a, b, c):

    vector1 = (
        a.x - b.x,
        a.y - b.y,
        a.z - b.z
    )

    vector2 = (
        c.x - b.x,
        c.y - b.y,
        c.z - b.z
    )

    dot_product = sum(
        x * y for x, y in zip(vector1, vector2)
    )

    magnitude1 = math.sqrt(
        sum(x * x for x in vector1)
    )

    magnitude2 = math.sqrt(
        sum(x * x for x in vector2)
    )

    if magnitude1 == 0 or magnitude2 == 0:
        return 0

    cosine = dot_product / (magnitude1 * magnitude2)

    cosine = max(-1, min(1, cosine))

    angle = math.degrees(math.acos(cosine))

    return angle


# STEP 6: COUNT RAISED FINGERS

def count_fingers(hand_landmarks):

    fingers = []

    # THUMB DETECTION

    thumb_angle = calculate_angle(
        hand_landmarks[1],
        hand_landmarks[2],
        hand_landmarks[3]
    )

    thumb_tip = hand_landmarks[4]
    index_base = hand_landmarks[5]
    pinky_base = hand_landmarks[17]
    thumb_joint = hand_landmarks[3]

    tip_distance = math.dist(
        (thumb_tip.x, thumb_tip.y, thumb_tip.z),
        (index_base.x, index_base.y, index_base.z)
    )

    joint_distance = math.dist(
        (thumb_joint.x, thumb_joint.y, thumb_joint.z),
        (index_base.x, index_base.y, index_base.z)
    )

    palm_width = math.dist(
        (index_base.x, index_base.y, index_base.z),
        (pinky_base.x, pinky_base.y, pinky_base.z)
    )

    if palm_width > 0:
        thumb_extension = tip_distance / palm_width
    else:
        thumb_extension = 0

    if thumb_angle > 140 and thumb_extension > 0.55:
        fingers.append(1)
    else:
        fingers.append(0)

    # INDEX, MIDDLE, RING AND PINKY

    finger_joints = [6, 10, 14, 18]
    finger_bases = [5, 9, 13, 17]
    finger_middle = [7, 11, 15, 19]

    for base, joint, middle in zip(
        finger_bases,
        finger_joints,
        finger_middle
    ):

        angle = calculate_angle(
            hand_landmarks[base],
            hand_landmarks[joint],
            hand_landmarks[middle]
        )

        if angle > 150:
            fingers.append(1)
        else:
            fingers.append(0)

    return sum(fingers)


# STEP 7: STABILISE FINGER COUNT

def stabilise_count(hand_name, current_count):

    history = hand_histories[hand_name]

    history.append(current_count)

    if len(history) < 7:
        return None

    counts = Counter(history)

    most_common_count, votes = counts.most_common(1)[0]

    if votes >= REQUIRED_VOTES:
        return most_common_count

    return None


# STEP 8: CHECK GESTURE COOLDOWN

def check_gesture(hand_name, stable_count):

    current_time = time.time()

    # A closed fist resets the previous gesture
    if stable_count == 0:

        last_triggered_count[hand_name] = None

        return False

    # Ignore unstable readings
    if stable_count is None:
        return False

    # Ignore a gesture that has already been triggered
    if stable_count == last_triggered_count[hand_name]:
        return False

    # Check whether cooldown has finished
    elapsed_time = (
        current_time - last_trigger_time[hand_name]
    )

    if elapsed_time >= COOLDOWN_SECONDS:

        last_trigger_time[hand_name] = current_time

        last_triggered_count[hand_name] = stable_count

        return True

    return False


# STEP 9: HAND DETECTION LOOP

while True:

    success, frame = cap.read()

    if not success:
        print("Failed to capture frame.")
        break

    # Mirror webcam
    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Convert to MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Timestamp
    timestamp = int(time.time() * 1000)

    # Detect hands
    result = detector.detect_for_video(
        mp_image,
        timestamp
    )

    visible_hands = set()

    # Process detected hands
    if result.hand_landmarks:

        for i, hand_landmarks in enumerate(result.hand_landmarks):

            # Correct mirrored handedness
            mediapipe_label = (
                result.handedness[i][0].category_name
            )

            if mediapipe_label == "Right":
                actual_hand = "Left"
            else:
                actual_hand = "Right"

            visible_hands.add(actual_hand)

            # Get raw finger count
            raw_count = count_fingers(hand_landmarks)

            # Get stabilised finger count
            stable_count = stabilise_count(
                actual_hand,
                raw_count
            )

            # Check whether this gesture should trigger
            gesture_triggered = check_gesture(
                actual_hand,
                stable_count
            )

            # Display hand label
            cv2.putText(
                frame,
                f"Hand: {actual_hand}",
                (30, 50 + i * 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            # Display finger count
            if stable_count is not None:

                count_text = f"Fingers: {stable_count}"

                text_color = (0, 255, 0)

            else:

                count_text = "Fingers: Stabilising..."

                text_color = (0, 165, 255)

            cv2.putText(
                frame,
                count_text,
                (30, 85 + i * 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                text_color,
                2
            )

            # Display gesture event
            if gesture_triggered:

                print(
                    f"{actual_hand} hand selected "
                    f"gesture: {stable_count}"
                )

                cv2.putText(
                    frame,
                    f"GESTURE ACCEPTED: {stable_count}",
                    (30, 120 + i * 130),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

            # Draw hand connections
            for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:

                start = hand_landmarks[connection.start]
                end = hand_landmarks[connection.end]

                x1 = int(start.x * w)
                y1 = int(start.y * h)

                x2 = int(end.x * w)
                y2 = int(end.y * h)

                cv2.line(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

            # Draw landmark points
            for landmark in hand_landmarks:

                x = int(landmark.x * w)
                y = int(landmark.y * h)

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 0, 255),
                    -1
                )

    # Reset history when a hand disappears
    for hand_name in ["Left", "Right"]:

        if hand_name not in visible_hands:

            hand_histories[hand_name].clear()

            last_triggered_count[hand_name] = None

    # Display webcam
    cv2.imshow(
        "Gesture Playlist Player",
        frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# STEP 10: RELEASE RESOURCES

cap.release()
cv2.destroyAllWindows()
detector.close()

print("Gesture Playlist Player closed.")
