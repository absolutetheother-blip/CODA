import json
import queue
from pathlib import Path

import cv2
import mido
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
SAVE_PATH = BASE_DIR / "keyboard_calibration.json"
CAMERA_INDEX = 0
WINDOW = "Keyboard Calibration"
MIN_NOTE = 41
MAX_NOTE = 72

def note_name(note):
    names = [
        "C", "C#", "D", "D#", "E", "F",
        "F#", "G", "G#", "A", "A#", "B",
    ]
    return f"{names[note % 12]}{note // 12 - 1}"

def select_port():
    ports = mido.get_input_names()
    if not ports:
        raise RuntimeError("未发现MIDI输入端口。")
    for index, name in enumerate(ports):
        print(f"{index}: {name}")
    if len(ports) == 1:
        return ports[0]
    index = int(input("请输入MIDI端口编号："))
    if not 0 <= index < len(ports):
        raise ValueError("端口编号超出范围。")
    return ports[index]

def main():
    port_name = select_port()
    events = queue.Queue()
    points = []
    polygons = {}
    selected_note = None

    def on_midi(message):
        if message.type == "note_on" and message.velocity > 0:
            events.put(message.note)

    def on_mouse(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            if selected_note is not None:
                points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("摄像头打开失败。请先关闭旧程序。")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    try:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("无法读取摄像头画面。")
        height, width = frame.shape[:2]

        if SAVE_PATH.exists():
            saved = json.loads(SAVE_PATH.read_text(encoding="utf-8"))
            if saved.get("image_size") == [width, height]:
                polygons = saved.get("keys", {})
                print(f"已加载 {len(polygons)} 个琴键。")
                print("只有摄像头和键盘位置未变化时，旧标定才有效。")
            else:
                print("画面尺寸发生变化，不加载旧标定。")

        def save():
            data = {
                "image_size": [width, height],
                "note_range": [MIN_NOTE, MAX_NOTE],
                "keys": polygons,
            }
            SAVE_PATH.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, on_mouse)

        print("\n按琴键选择音符，再沿可见边界依次点击。")
        print("Enter：保存当前琴键；右键：撤销一个点。")
        print("C：清空当前点；D：删除当前琴键的标定。")
        print("Q：保存并退出。")

        with mido.open_input(port_name, callback=on_midi):
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[:2] != (height, width):
                    raise RuntimeError("摄像头尺寸改变，请重新标定。")

                while True:
                    try:
                        note = events.get_nowait()
                    except queue.Empty:
                        break

                    if not MIN_NOTE <= note <= MAX_NOTE:
                        print(f"忽略范围外音符：{note_name(note)} ({note})")
                        continue

                    # 再按同一个音符不会清空；换音符会清空未保存的点。
                    if note != selected_note:
                        if points:
                            print("切换音符，未保存的点已清空。")
                        points.clear()
                    selected_note = note
                    print(f"当前：{note_name(note)}，MIDI={note}")

                for note_text, polygon in polygons.items():
                    contour = np.array(polygon, dtype=np.int32)
                    cv2.polylines(frame, [contour], True, (0, 200, 0), 2)
                    x, y = polygon[0]
                    cv2.putText(
                        frame, note_name(int(note_text)),
                        (x + 4, min(height - 5, y + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 200, 0), 1,
                    )

                if points:
                    contour = np.array(points, dtype=np.int32)
                    cv2.polylines(
                        frame, [contour], len(points) >= 3,
                        (0, 255, 255), 2,
                    )
                    for x, y in points:
                        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

                label = (
                    "Press a piano key"
                    if selected_note is None
                    else f"Selected: {note_name(selected_note)} ({selected_note})"
                )
                lines = [
                    label,
                    f"Saved: {len(polygons)}/32 | Points: {len(points)}",
                    "Left click: add | Right click: undo",
                    "Enter: save key | C: clear | D: delete | Q: quit",
                ]
                for index, text in enumerate(lines):
                    cv2.putText(
                        frame, text, (15, 30 + 30 * index),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2,
                    )

                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF

                if key in (10, 13):
                    if selected_note is None or len(points) < 3:
                        print("请先选择音符，并点击至少3个边界点。")
                        continue
                    contour = np.array(points, dtype=np.int32)
                    if abs(cv2.contourArea(contour)) < 20:
                        print("区域面积太小，请重新点击。")
                        continue
                    polygons[str(selected_note)] = [
                        [int(x), int(y)] for x, y in points
                    ]
                    save()
                    print(f"已保存：{note_name(selected_note)}")
                    points.clear()
                elif key == ord("c"):
                    points.clear()
                elif key == ord("d") and selected_note is not None:
                    polygons.pop(str(selected_note), None)
                    save()
                    print(f"已删除：{note_name(selected_note)}")
                elif key == ord("q"):
                    save()
                    break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    missing = [
        note_name(note)
        for note in range(MIN_NOTE, MAX_NOTE + 1)
        if str(note) not in polygons
    ]
    print(f"标定文件：{SAVE_PATH}")
    if missing:
        print("尚未标定：" + ", ".join(missing))
    else:
        print("F2到C5的32个琴键均已标定。")

if __name__ == "__main__":
    main()