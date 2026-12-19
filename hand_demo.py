import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"
CAMERA_INDEX = 0  # 外接摄像头可能需要改成1或2

# 每条链依次连接手腕和对应手指的关节。
FINGER_CHAINS = [
    [0, 1, 2, 3, 4],
    [0, 5, 6, 7, 8],
    [0, 9, 10, 11, 12],
    [0, 13, 14, 15, 16],
    [0, 17, 18, 19, 20],
]
TIPS = {4: "Thumb", 8: "Index", 12: "Middle", 16: "Ring", 20: "Pinky"}

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"找不到模型：{MODEL_PATH}")

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("摄像头打开失败，请检查权限或修改CAMERA_INDEX。")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    start = time.perf_counter()
    previous_timestamp = -1

    try:
        with vision.HandLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                # VIDEO模式要求时间戳严格递增，单位为毫秒。
                timestamp = int((time.perf_counter() - start) * 1000)
                timestamp = max(timestamp, previous_timestamp + 1)
                previous_timestamp = timestamp

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(image, timestamp)

                height, width = frame.shape[:2]

                for landmarks in result.hand_landmarks:
                    points = [
                        (int(point.x * width), int(point.y * height))
                        for point in landmarks
                    ]

                    for chain in FINGER_CHAINS:
                        for a, b in zip(chain[:-1], chain[1:]):
                            cv2.line(frame, points[a], points[b], (0, 200, 0), 2)

                    for point in points:
                        cv2.circle(frame, point, 3, (0, 200, 0), -1)

                    for index, name in TIPS.items():
                        x, y = points[index]
                        cv2.circle(frame, (x, y), 6, (0, 0, 255), -1)
                        cv2.putText(
                            frame, name, (x + 5, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1
                        )

                cv2.putText(
                    frame, "Press Q to quit", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
                )
                cv2.imshow("Piano Hand Tracking", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()