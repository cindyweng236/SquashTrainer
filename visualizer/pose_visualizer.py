import cv2
import numpy as np
import mediapipe as mp

POSE_CONNECTIONS = mp.solutions.pose.POSE_CONNECTIONS
VISIBILITY_THRESHOLD = 0.5

def get_pixel_position(landmark, width, height):
    """Convert a normalized landmark to pixel coordinates."""

    x, y, z, visibility = landmark

    if not np.isfinite(landmark).all():
        return None

    if visibility < VISIBILITY_THRESHOLD:
        return None

    return int(x * width), int(y * height)


def draw_landmarks(frame, landmarks):
    height, width = frame.shape[:2]

    for landmark in landmarks:
        position = get_pixel_position(landmark, width, height)

        if position is not None:
            cv2.circle(frame, position, 4, (0, 255, 255), -1)

    return frame


def draw_skeleton(frame, landmarks):
    height, width = frame.shape[:2]

    for start, end in POSE_CONNECTIONS:
        p1 = get_pixel_position(landmarks[start], width, height)
        p2 = get_pixel_position(landmarks[end], width, height)

        if p1 is not None and p2 is not None:
            cv2.line(frame, p1, p2, (0, 255, 0), 2)

    return frame

def draw_joint_angles(frame, landmarks, features):
    height, width = frame.shape[:2]

    joint_feature_mapping = {
        14: 0,  # Right elbow
        13: 1,  # Left elbow
        26: 2,  # Right knee
        25: 3   # Left knee
    }

    for joint_index, feature_index in joint_feature_mapping.items():

        position = get_pixel_position(
            landmarks[joint_index], width, height
        )

        angle = features[feature_index]

        if position is None or not np.isfinite(angle):
            continue

        x, y = position

        cv2.putText(
            frame,
            f"{angle:.1f} deg",
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2
        )

    return frame

def draw_orientation_lines(frame, landmarks, features):
    height, width = frame.shape[:2]

    orientations = [
        (11, 12, 4, (255, 150, 0)),  # Shoulders
        (23, 24, 5, (255, 0, 255))   # Hips
    ]

    for start, end, feature_index, color in orientations:

        p1 = get_pixel_position(landmarks[start], width, height)
        p2 = get_pixel_position(landmarks[end], width, height)

        angle = features[feature_index]

        if p1 is None or p2 is None or not np.isfinite(angle):
            continue
        
        midpoint = (
            (p1[0] + p2[0]) // 2,
            (p1[1] + p2[1]) // 2
        )

        cv2.putText(
            frame,
            f"{angle:.1f} deg",
            (midpoint[0], midpoint[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    return frame

def visualize_pose(
    frame,
    landmarks,
    features,
    show_landmarks=True,
    show_skeleton=True,
    show_angles=True,
    show_orientation=True
):
    frame = frame.copy()

    if show_skeleton:
        draw_skeleton(frame, landmarks)

    if show_landmarks:
        draw_landmarks(frame, landmarks)

    if show_angles:
        draw_joint_angles(frame, landmarks, features)

    if show_orientation:
        draw_orientation_lines(frame, landmarks, features)

    return frame