import csv
import json
import queue
import time
import numpy as np
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import mido
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "hand_landmarker.task"
CAMERA_INDEX = 0

FINGER_CHAINS = [
    [0, 1, 2, 3, 4],
    [0, 5, 6, 7, 8],
    [0, 9, 10, 11, 12],
    [0, 13, 14, 15, 16],
    [0, 17, 18, 19, 20],
]
TIPS = {
    4: "Thumb",
    8: "Index",
    12: "Middle",
    16: "Ring",
    20: "Pinky",
}

def note_name(note):
    names = [
        "C", "C#", "D", "D#", "E", "F",
        "F#", "G", "G#", "A", "A#", "B",
    ]
    return f"{names[note % 12]}{note // 12 - 1}"

def select_port():
    ports = mido.get_input_names()
    if not ports:
        raise RuntimeError("没有发现MIDI输入端口，请检查USB连接。")

    print("可用MIDI输入端口：")
    for index, name in enumerate(ports):
        print(f"  {index}: {name}")

    if len(ports) == 1:
        print(f"自动选择：{ports[0]}")
        return ports[0]

    index = int(input("请输入端口编号："))
    if not 0 <= index < len(ports):
        raise ValueError("端口编号超出范围。")
    return ports[index]

def match_finger(note, hands, key_polygons, delta_ms):
    if abs(delta_ms) > 100:
        return "Unsynced"
    polygon = key_polygons.get(note)
    if polygon is None:
        return "Uncalibrated"
    candidates = []
    for hand in hands:
        for finger, point in hand["tips"].items():
            if cv2.pointPolygonTest(polygon, (float(point["x"]), float(point["y"])), False) >= 0:
                candidates.append(f'{hand["handedness"]}:{finger}')
    return candidates[0] if len(candidates) == 1 else ("Unknown" if not candidates else "Ambiguous")

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"找不到模型：{MODEL_PATH}")

    calibration_path = BASE_DIR / "keyboard_calibration.json"
    if not calibration_path.exists():
        raise FileNotFoundError(f"找不到标定文件：{calibration_path}")

    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    key_polygons = {
        int(note): np.array(points, dtype=np.int32)
        for note, points in calibration["keys"].items()
    }

    port_name = select_port()
    midi_events = queue.Queue()
    frame_history = deque(maxlen=120)
    start = time.perf_counter()

    # MIDI回调只入队，不在后台线程中操作摄像头或CSV。
    def on_midi(message):
        event_time = time.perf_counter() - start
        if message.type in ("note_on", "note_off"):
            midi_events.put((event_time, message.copy()))

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("摄像头打开失败，请检查权限或CAMERA_INDEX。")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    log_path = BASE_DIR / (
        f"midi_vision_{datetime.now():%Y%m%d_%H%M%S}.csv"
    )
    previous_timestamp = -1
    latest_note = "Waiting for MIDI..."
    note_on_count = 0

    try:
        with (
            log_path.open("w", newline="", encoding="utf-8-sig") as file,
            vision.HandLandmarker.create_from_options(options) as detector,
            mido.open_input(port_name, callback=on_midi) as midi_port,
        ):
            writer = csv.writer(file)
            writer.writerow([
                "midi_time_s", "event", "channel",
                "note", "note_name", "velocity",
                "frame_time_s", "frame_minus_midi_ms",
                "hands_json", "finger_candidate",
            ])
            print(f"记录文件：{log_path}")
            print("请弹琴，在画面窗口按Q退出。")

            while True:
                ok, frame = cap.read()
                if not ok:
                    print("摄像头读取失败，结束采集。")
                    break

                # 这是电脑读取到画面的时间，不是相机的精确曝光时间。
                frame_time = time.perf_counter() - start
                timestamp = max(
                    int(frame_time * 1000),
                    previous_timestamp + 1,
                )
                previous_timestamp = timestamp

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb,
                )
                result = detector.detect_for_video(image, timestamp)
                height, width = frame.shape[:2]
                if calibration["image_size"] != [width, height]:
                    raise RuntimeError("当前画面尺寸与标定不一致，请使用相同分辨率或重新标定。")

                for polygon in key_polygons.values():
                    cv2.polylines(frame, [polygon], True, (0, 160, 0), 1)

                hands = []


                for hand_index, landmarks in enumerate(result.hand_landmarks):
                    points = [
                        (int(p.x * width), int(p.y * height))
                        for p in landmarks
                    ]
                    handedness = result.handedness[hand_index][0]
                    hand_data = {
                        "hand_index": hand_index,
                        "handedness": handedness.category_name,
                        "handedness_score": round(handedness.score, 3),
                        "tips": {},
                    }

                    for chain in FINGER_CHAINS:
                        for a, b in zip(chain[:-1], chain[1:]):
                            cv2.line(
                                frame, points[a], points[b],
                                (0, 200, 0), 2,
                            )

                    for point in points:
                        cv2.circle(frame, point, 3, (0, 200, 0), -1)

                    for index, name in TIPS.items():
                        x, y = points[index]
                        hand_data["tips"][name] = {"x": x, "y": y}
                        cv2.circle(frame, (x, y), 6, (0, 0, 255), -1)
                        cv2.putText(
                            frame, name, (x + 5, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (0, 255, 255), 1,
                        )

                    hands.append(hand_data)

                frame_history.append((frame_time, hands))

                # 将当前已收到的MIDI事件与已处理画面进行近似匹配。
                while True:
                    try:
                        event_time, message = midi_events.get_nowait()
                    except queue.Empty:
                        break

                    is_press = (
                        message.type == "note_on"
                        and message.velocity > 0
                    )
                    event_type = "note_on" if is_press else "note_off"

                    matched_time, matched_hands = min(
                        frame_history,
                        key=lambda item: abs(item[0] - event_time),
                    )
                    delta_ms = (matched_time - event_time) * 1000
                    finger_candidate = (
                        match_finger(message.note, matched_hands, key_polygons, delta_ms)
                        if is_press
                        else "NotEvaluated"
                    )


                    writer.writerow([
                        round(event_time, 6),
                        event_type,
                        message.channel,
                        message.note,
                        note_name(message.note),
                        message.velocity,
                        round(matched_time, 6),
                        round(delta_ms, 2),
                        json.dumps(matched_hands, ensure_ascii=False),
                        finger_candidate,
                    ])
                    file.flush()

                    text = (
                        f"{event_type} {note_name(message.note)} "
                        f"note={message.note} vel={message.velocity} "
                        f"finger={finger_candidate}"
                    )

                    print(
                        f"[{event_time:.3f}s] {text} "
                        f"frame_delta={delta_ms:+.1f}ms"
                    )
                    if is_press:
                        note_on_count += 1
                        latest_note = text

                cv2.putText(
                    frame, "Press Q to quit", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2,
                )
                cv2.putText(
                    frame, latest_note, (15, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 255, 255), 2,
                )
                cv2.putText(
                    frame,
                    f"Hands: {len(hands)} | Note-on count: {note_on_count}",
                    (15, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2,
                )
                cv2.imshow("Piano Hand Tracking + MIDI", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\n用户停止采集。")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"采集结束。记录文件：{log_path}")

if __name__ == "__main__":
    main()