import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / "keyboard_calibration.json"
CAMERA_INDEX = 0

NOTE_MIN = 41  # F2
NOTE_MAX = 72  # C5

# 按此前截图：从画面左侧到右侧，音高降低。
HIGH_NOTES_ON_LEFT = True

# 按此前截图：黑键主要在所选区域的下半部。
# 若摄像头方向相反，改成 "top"。
BLACK_SIDE = "bottom"

RECT_WIDTH = 1140
RECT_HEIGHT = 300

BLACK_PITCH_CLASSES = {1, 3, 6, 8, 10}

def note_name(note):
    names = [
        "C", "C#", "D", "D#", "E", "F",
        "F#", "G", "G#", "A", "A#", "B",
    ]
    return f"{names[note % 12]}{note // 12 - 1}"

def layout():
    notes = list(range(NOTE_MIN, NOTE_MAX + 1))
    if HIGH_NOTES_ON_LEFT:
        notes.reverse()

    whites = [
        n for n in notes if n % 12 not in BLACK_PITCH_CLASSES
    ]
    # 黑键大致位于相邻白键的分界处。
    blacks = []
    white_count = 0
    for n in notes:
        if n % 12 in BLACK_PITCH_CLASSES:
            blacks.append((n, white_count))
        else:
            white_count += 1
    return whites, blacks

def select_outer_corners(frame):
    window = "Select keyboard corners"
    points = []

    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, mouse)
    instructions = [
        "Click: TOP-LEFT, TOP-RIGHT, BOTTOM-RIGHT, BOTTOM-LEFT",
        "Select ONLY the F2-C5 key surface; keep hands away",
        "Right click: undo | C: clear | Enter: confirm | Q: cancel",
    ]

    while True:
        preview = frame.copy()
        for index, point in enumerate(points):
            cv2.circle(preview, point, 6, (0, 0, 255), -1)
            cv2.putText(
                preview, str(index + 1),
                (point[0] + 8, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 255), 2,
            )
        if len(points) >= 2:
            cv2.polylines(
                preview, [np.array(points, np.int32)],
                len(points) == 4, (0, 255, 0), 2,
            )
        for i, text in enumerate(instructions):
            cv2.putText(
                preview, text, (12, 28 + i * 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 255), 2,
            )
        cv2.imshow(window, preview)
        key = cv2.waitKey(20) & 0xFF

        if key == ord("q") or key == 27:
            cv2.destroyWindow(window)
            return None
        if key == ord("c"):
            points.clear()
        if key in (10, 13) and len(points) == 4:
            polygon = np.array(points, np.int32)
            if (
                cv2.isContourConvex(polygon)
                and abs(cv2.contourArea(polygon)) > 10000
            ):
                cv2.destroyWindow(window)
                return np.array(points, np.float32)
            print("四角顺序或区域不正确，请按C重选。")

def rectify(frame, corners):
    destination = np.float32([
        [0, 0],
        [RECT_WIDTH - 1, 0],
        [RECT_WIDTH - 1, RECT_HEIGHT - 1],
        [0, RECT_HEIGHT - 1],
    ])
    matrix = cv2.getPerspectiveTransform(corners, destination)
    inverse = cv2.getPerspectiveTransform(destination, corners)
    warped = cv2.warpPerspective(
        frame, matrix, (RECT_WIDTH, RECT_HEIGHT)
    )
    return warped, inverse

def detect_black_keys(warped, expected_blacks, white_count):
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    otsu, _ = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    # 尝试不同阈值，但只有数量和排列均通过检查才接受。
    thresholds = sorted({
        int(np.clip(otsu + offset, 20, 210))
        for offset in (-40, -20, 0, 20)
    } | {45, 65, 85, 105, 125})

    key_width = RECT_WIDTH / white_count
    best = None
    observed_counts = []

    for threshold in thresholds:
        _, mask = cv2.threshold(
            gray, threshold, 255, cv2.THRESH_BINARY_INV
        )
        # 去掉细小键缝，保留较宽的黑键。
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
        )
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        candidates = []

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if not 0.25 * key_width <= w <= 0.95 * key_width:
                continue
            if not 0.18 * RECT_HEIGHT <= h <= 0.95 * RECT_HEIGHT:
                continue
            if area < w * h * 0.50:
                continue

            # 限制在黑键应出现的一侧。
            if BLACK_SIDE == "bottom":
                if y + h < RECT_HEIGHT * 0.72:
                    continue
            else:
                if y > RECT_HEIGHT * 0.28:
                    continue

            candidates.append({
                "contour": contour,
                "box": (x, y, w, h),
                "center": x + (w - 1) / 2,
            })

        candidates.sort(key=lambda item: item["center"])
        observed_counts.append(len(candidates))
        if len(candidates) != len(expected_blacks):
            continue

        errors = [
            abs(item["center"] - boundary * key_width) / key_width
            for item, (_, boundary)
            in zip(candidates, expected_blacks)
        ]
        # 黑键中心并不严格位于白键分界线上，允许一定偏移。
        if max(errors) > 0.43:
            continue

        heights = np.array([
            item["box"][3] for item in candidates
        ], dtype=float)
        if heights.std() / max(heights.mean(), 1) > 0.30:
            continue

        score = float(np.mean(errors))
        if best is None or score < best["score"]:
            best = {
                "items": candidates,
                "threshold": threshold,
                "score": score,
            }

    if best is None:
        counts = sorted(set(observed_counts))
        raise RuntimeError(
            f"未通过黑键检测：预期{len(expected_blacks)}个，"
            f"各阈值检测到的候选数量为{counts}。\n"
            "请检查范围、遮挡、光照和BLACK_SIDE设置；"
            "本次不会覆盖原标定文件。"
        )
    return best

def estimate_white_boundaries(warped, count):
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    # 取不容易被黑键占据的一侧，辅助寻找白键分界线。
    if BLACK_SIDE == "bottom":
        band = gray[
            int(RECT_HEIGHT * 0.08):int(RECT_HEIGHT * 0.30)
        ]
    else:
        band = gray[
            int(RECT_HEIGHT * 0.70):int(RECT_HEIGHT * 0.92)
        ]

    # 去除缓慢变化的明暗背景，强调窄而暗的键缝。
    profile = band.astype(np.float32).mean(axis=0)
    baseline = cv2.GaussianBlur(
        profile.reshape(1, -1), (31, 1), 0
    ).ravel()
    darkness = baseline - profile

    spacing = RECT_WIDTH / count
    boundaries = [0]
    for i in range(1, count):
        expected = i * spacing
        radius = int(spacing * 0.16)
        left = max(1, int(expected) - radius)
        right = min(RECT_WIDTH - 2, int(expected) + radius)
        section = darkness[left:right + 1]
        position = left + int(np.argmax(section))
        # 找不到清晰键缝时，使用透视校正后的等宽估计。
        if float(section.max()) < 3.0:
            position = int(round(expected))
        boundaries.append(position)
    boundaries.append(RECT_WIDTH - 1)
    return boundaries

def mask_to_polygon(mask):
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        raise RuntimeError("琴键区域生成失败。")
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 100:
        raise RuntimeError("生成的琴键区域过小。")
    return cv2.approxPolyDP(contour, 1.2, True).reshape(-1, 2)

def build_polygons(warped, detection, whites, blacks, inverse):
    boundaries = estimate_white_boundaries(warped, len(whites))
    rect_polygons = {}
    black_mask = np.zeros(
        (RECT_HEIGHT, RECT_WIDTH), dtype=np.uint8
    )

    for item, (note, _) in zip(detection["items"], blacks):
        individual = np.zeros_like(black_mask)
        cv2.drawContours(
            individual, [item["contour"]], -1, 255, cv2.FILLED
        )
        polygon = mask_to_polygon(individual)
        rect_polygons[note] = polygon
        cv2.fillPoly(black_mask, [polygon], 255)

    # 从白键条带中减去黑键，减少区域重叠。
    for i, note in enumerate(whites):
        mask = np.zeros_like(black_mask)
        left = boundaries[i] + (1 if i > 0 else 0)
        right = boundaries[i + 1]
        cv2.rectangle(
            mask, (left, 0), (right, RECT_HEIGHT - 1),
            255, cv2.FILLED,
        )
        mask[black_mask > 0] = 0
        rect_polygons[note] = mask_to_polygon(mask)

    original_polygons = {}
    for note, polygon in rect_polygons.items():
        mapped = cv2.perspectiveTransform(
            polygon.astype(np.float32).reshape(-1, 1, 2),
            inverse,
        ).reshape(-1, 2)
        original_polygons[note] = np.rint(mapped).astype(np.int32)
    return original_polygons, rect_polygons

def draw_polygons(frame, polygons):
    preview = frame.copy()
    for note, polygon in polygons.items():
        color = (
            (0, 200, 255)
            if note % 12 in BLACK_PITCH_CLASSES
            else (0, 220, 0)
        )
        cv2.polylines(preview, [polygon], True, color, 1)
        center = np.mean(polygon, axis=0).astype(int)
        cv2.putText(
            preview, note_name(note), tuple(center),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1,
        )
    return preview

def save_calibration(frame, polygons):
    height, width = frame.shape[:2]
    data = {
        "image_size": [width, height],
        "note_range": [NOTE_MIN, NOTE_MAX],
        "keys": {
            str(note): polygons[note].tolist()
            for note in sorted(polygons)
        },
        "method": "opencv_black_keys_and_white_layout_v1",
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if OUTPUT_PATH.exists():
        backup = BASE_DIR / f"keyboard_calibration_backup_{stamp}.json"
        shutil.copy2(OUTPUT_PATH, backup)
        print(f"已备份原标定：{backup.name}")

    # 写完临时文件后再替换，降低中途写入失败的风险。
    temporary = OUTPUT_PATH.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(OUTPUT_PATH)
    print(f"已保存：{OUTPUT_PATH}")

def main():
    if BLACK_SIDE not in ("top", "bottom"):
        raise ValueError('BLACK_SIDE必须是"top"或"bottom"。')
    whites, blacks = layout()
    print(f"范围：{note_name(NOTE_MIN)}～{note_name(NOTE_MAX)}")
    print(f"预期：{len(whites)}个白键，{len(blacks)}个黑键")
    print("让手离开琴键；按SPACE冻结画面，按Q退出。")

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("摄像头打开失败。")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("摄像头读取失败。")

            preview = frame.copy()
            cv2.putText(
                preview, "SPACE: freeze | Q: quit",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2,
            )
            cv2.imshow("Camera", preview)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("q") or key == 27:
                break
            if key != 32:
                continue

            corners = select_outer_corners(frame)
            if corners is None:
                continue

            warped, inverse = rectify(frame, corners)
            try:
                detection = detect_black_keys(
                    warped, blacks, len(whites)
                )
                polygons, rect_polygons = build_polygons(
                    warped, detection, whites, blacks, inverse
                )
            except RuntimeError as error:
                print(error)
                cv2.imshow("Rectified keyboard", warped)
                print("返回实时画面；可重新冻结和选择四角。")
                continue

            print(
                f"检测通过：黑键{len(blacks)}个，"
                f"阈值={detection['threshold']}，"
                f"排列误差={detection['score']:.3f}"
            )
            print("请检查全部标签和边界：S保存，R重选，Q退出。")
            result = draw_polygons(frame, polygons)
            rect_result = draw_polygons(warped, rect_polygons)
            cv2.putText(
                result, "S: save | R: retry | Q: quit",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2,
            )
            cv2.imshow("Calibration preview", result)
            cv2.imshow("Rectified keyboard", rect_result)

            should_exit = False
            while True:
                action = cv2.waitKey(30) & 0xFF
                if action == ord("s"):
                    save_calibration(frame, polygons)
                    should_exit = True
                    break
                if action == ord("r"):
                    break
                if action == ord("q") or action == 27:
                    should_exit = True
                    break

            cv2.destroyWindow("Calibration preview")
            if should_exit:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()