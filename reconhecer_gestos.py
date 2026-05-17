from collections import deque
import pickle
import time

import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = "hand_landmarker.task"
CLASSIFIER_PATH = "gesture_model.pkl"
MAX_HANDS = 2
LANDMARKS_PER_HAND = 21
VALUES_PER_LANDMARK = 3
CONFIDENCE_THRESHOLD = 0.65
STABLE_FRAMES = 5
NO_GESTURE_LABEL = "no_gesture"


BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode


def landmarks_to_features(hands_landmarks):
    hands_landmarks = sorted(hands_landmarks, key=lambda landmarks: landmarks[0].x)
    anchor_wrist = hands_landmarks[0][0]
    features = []

    for hand_landmarks in hands_landmarks[:MAX_HANDS]:
        for landmark in hand_landmarks:
            features.extend(
                [
                    landmark.x - anchor_wrist.x,
                    landmark.y - anchor_wrist.y,
                    landmark.z - anchor_wrist.z,
                ]
            )

    missing_hands = MAX_HANDS - len(hands_landmarks)
    features.extend([0.0] * missing_hands * LANDMARKS_PER_HAND * VALUES_PER_LANDMARK)
    features.append(min(len(hands_landmarks), MAX_HANDS))

    return [features]


def predict_gesture(classifier, features):
    probabilities = classifier.predict_proba(features)[0]
    best_index = probabilities.argmax()
    gesture = classifier.classes_[best_index]
    confidence = probabilities[best_index]

    if confidence < CONFIDENCE_THRESHOLD:
        return NO_GESTURE_LABEL, confidence

    return gesture, confidence


def draw_action(frame, gesture):
    height, width, _ = frame.shape
    center = (width // 2, height // 2)

    if gesture == NO_GESTURE_LABEL:
        return
    elif gesture == "unlimited_void":
        cv2.circle(frame, center, 80, (102, 0, 51), -1)
    elif gesture == "malevolent_shrine":
        cv2.rectangle(
            frame,
            (center[0] - 80, center[1] - 80),
            (center[0] + 80, center[1] + 80),
            (0, 0, 255),
            -1,
        )
    elif gesture == "idle_death_gamble":
        cv2.putText(
            frame,
            "TIGRIM",
            (center[0] - 90, center[1]),
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            (0, 255, 255),
            5,
        )


def main():
    with open(CLASSIFIER_PATH, "rb") as file:
        classifier = pickle.load(file)

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Erro: nao foi possivel abrir a camera.")
        return

    recent_predictions = deque(maxlen=STABLE_FRAMES)
    stable_gesture = NO_GESTURE_LABEL
    stable_confidence = 0.0

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = camera.read()

            if not ret:
                print("Erro: nao foi possivel capturar o frame.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            result = landmarker.detect_for_video(
                mp_image,
                int(time.time() * 1000),
            )

            if result.hand_landmarks:
                features = landmarks_to_features(result.hand_landmarks)
                gesture, confidence = predict_gesture(classifier, features)
                recent_predictions.append(gesture)

                if (
                    len(recent_predictions) == STABLE_FRAMES
                    and len(set(recent_predictions)) == 1
                ):
                    stable_gesture = recent_predictions[0]
                    stable_confidence = confidence

                cv2.putText(
                    frame,
                    f"Gesto: {stable_gesture} ({stable_confidence:.2f})",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )
                draw_action(frame, stable_gesture)
            else:
                recent_predictions.clear()
                stable_gesture = NO_GESTURE_LABEL
                stable_confidence = 0.0
                cv2.putText(
                    frame,
                    "Nenhuma mao detectada",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 255),
                    2,
                )

            cv2.imshow("Reconhecimento de gestos", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
