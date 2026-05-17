import csv
import os
import time

import cv2
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = "hand_landmarker.task"
DATASET_PATH = "gestures.csv"

GESTURES = {
    ord("0"): "no_gesture",
    ord("1"): "unlimited_void",
    ord("2"): "malevolent_shrine",
    ord("3"): "idle_death_gamble",
}


BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode


MAX_HANDS = 2
LANDMARKS_PER_HAND = 21
VALUES_PER_LANDMARK = 3


def landmarks_to_row(label, hands_landmarks):
    row = [label]

    hands_landmarks = sorted(hands_landmarks, key=lambda landmarks: landmarks[0].x)
    anchor_wrist = hands_landmarks[0][0]

    for hand_landmarks in hands_landmarks[:MAX_HANDS]:
        for landmark in hand_landmarks:
            row.extend(
                [
                    landmark.x - anchor_wrist.x,
                    landmark.y - anchor_wrist.y,
                    landmark.z - anchor_wrist.z,
                ]
            )

    missing_hands = MAX_HANDS - len(hands_landmarks)
    row.extend([0.0] * missing_hands * LANDMARKS_PER_HAND * VALUES_PER_LANDMARK)
    row.append(min(len(hands_landmarks), MAX_HANDS))

    return row


def ensure_dataset_header():
    if os.path.exists(DATASET_PATH):
        return

    header = ["label"]
    for hand_index in range(MAX_HANDS):
        for landmark_index in range(LANDMARKS_PER_HAND):
            prefix = f"h{hand_index + 1}_{landmark_index}"
            header.extend([f"{prefix}_x", f"{prefix}_y", f"{prefix}_z"])
    header.append("hands_count")

    with open(DATASET_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)


def draw_instructions(frame, samples_count):
    lines = [
        "0 no_gesture | 1 unlimited_void | 2 malevolent_shrine | 3 idle_death_gamble",
        "Pressione a tecla do gesto para salvar uma amostra",
        f"Amostras salvas: {samples_count}",
        "q sair",
    ]

    y = 30
    for line in lines:
        cv2.putText(
            frame,
            line,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        y += 28


def main():
    ensure_dataset_header()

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

    samples_count = 0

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

            current_landmarks = []
            if result.hand_landmarks:
                current_landmarks = result.hand_landmarks
                cv2.putText(
                    frame,
                    f"Maos detectadas: {len(current_landmarks)}",
                    (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "Mostre uma mao para a camera",
                    (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )

            draw_instructions(frame, samples_count)
            cv2.imshow("Coleta de gestos", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key in GESTURES and current_landmarks:
                label = GESTURES[key]
                row = landmarks_to_row(label, current_landmarks)

                with open(DATASET_PATH, "a", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerow(row)

                samples_count += 1
                print(f"Amostra salva: {label}")

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
