import cv2
import time
from ultralytics import YOLO


MODEL_PATH = "yolo26n.pt"

SOURCE = "video/ex1.mp4"

LIMIT_VIDEO_FPS = True
TARGET_VIDEO_FPS = 15

RESIZE_DISPLAY = True
DISPLAY_MAX_WIDTH = 960
DISPLAY_MAX_HEIGHT = 540

WINDOW_NAME = "Result"

TARGET_CLASS_NAMES = ["person", "car", "cell phone"]

DISPLAY_LABELS = {
    "person": "person",
    "car": "car",
    "cell phone": "phone"
}

CLASS_COLORS = {
    "person": (0, 255, 0),
    "car": (255, 0, 0),
    "cell phone": (0, 165, 255),
}

KEY_RIGHT = 2555904
KEY_LEFT = 2424832


def get_target_class_ids(model, target_names):
    target_class_ids = {}

    for class_id, class_name in model.names.items():
        if class_name in target_names:
            target_class_ids[class_id] = class_name

    return target_class_ids


def get_resize_ratio(frame):
    frame_height, frame_width = frame.shape[:2]
    width_ratio = DISPLAY_MAX_WIDTH / frame_width
    height_ratio = DISPLAY_MAX_HEIGHT / frame_height
    return min(width_ratio, height_ratio, 1.0)


def get_ui_scale(frame):
    if not RESIZE_DISPLAY:
        return 1.0

    resize_ratio = get_resize_ratio(frame)

    if resize_ratio <= 0:
        return 1.0

    return max(1.0, 1.0 / resize_ratio)


def draw_detection(frame, box, class_name, confidence, ui_scale):
    x1, y1, x2, y2 = box
    x1 = int(x1)
    y1 = int(y1)
    x2 = int(x2)
    y2 = int(y2)

    color = CLASS_COLORS.get(class_name, (0, 165, 255))

    box_thickness = max(2, int(round(2 * ui_scale)))
    font_scale = 0.6 * ui_scale
    text_thickness = max(2, int(round(2 * ui_scale)))
    padding_x = int(round(6 * ui_scale))
    padding_y = int(round(6 * ui_scale))

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)

    display_name = DISPLAY_LABELS[class_name]
    label = display_name + " " + str(round(confidence, 2))

    (label_width, label_height), baseline = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_thickness
    )
    label_top = max(0, y1 - label_height - baseline - padding_y * 2)
    label_right = min(frame.shape[1], x1 + label_width + padding_x * 2)

    cv2.rectangle(frame, (x1, label_top), (label_right, y1), color, -1)

    cv2.putText(
        frame,
        label,
        (x1 + padding_x, y1 - baseline - padding_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        text_thickness
    )


def draw_count_info(frame, counts, fps, ui_scale):
    info_text = (
        "person: " + str(counts["person"]) +
        "  car: " + str(counts["car"]) +
        "  phone: " + str(counts["cell phone"]) +
        "  FPS: " + str(round(fps, 1))
    )

    font_scale = 0.7 * ui_scale
    thickness = max(2, int(round(2 * ui_scale)))
    margin = int(round(10 * ui_scale))
    padding_x = int(round(12 * ui_scale))
    padding_y = int(round(8 * ui_scale))

    (text_width, text_height), baseline = cv2.getTextSize(
        info_text,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        thickness
    )

    x1 = margin
    y1 = margin
    x2 = min(frame.shape[1] - margin, x1 + text_width + padding_x * 2)
    y2 = min(frame.shape[0] - margin, y1 + text_height + baseline + padding_y * 2)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), -1)

    cv2.putText(
        frame,
        info_text,
        (x1 + padding_x, y1 + padding_y + text_height),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness
    )


def resize_frame_for_display(frame):
    if not RESIZE_DISPLAY:
        return frame

    resize_ratio = get_resize_ratio(frame)

    if resize_ratio == 1.0:
        return frame

    frame_height, frame_width = frame.shape[:2]
    display_width = int(frame_width * resize_ratio)
    display_height = int(frame_height * resize_ratio)

    display_frame = cv2.resize(frame, (display_width, display_height))

    return display_frame


def on_trackbar(_value):
    pass


def main():
    try:
        model = YOLO(MODEL_PATH)
    except Exception as error:
        print("YOLO 모델을 불러오지 못했습니다.")
        print("설치 명령어를 확인하세요: pip install ultralytics opencv-python numpy")
        print("오류 내용:", error)
        return

    target_class_ids = get_target_class_ids(model, TARGET_CLASS_NAMES)

    if len(target_class_ids) == 0:
        print("탐지 대상 클래스가 모델 이름 목록에서 발견되지 않았습니다.")
        print("model.names를 확인하세요:", model.names)
        return

    cap = cv2.VideoCapture(SOURCE)

    if not cap.isOpened():
        print("웹캠 또는 영상 파일을 열 수 없습니다.")
        print("SOURCE 값이 0인지, 또는 동영상 파일 경로가 맞는지 확인하세요.")
        return

    try:
        input_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        input_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        input_fps = cap.get(cv2.CAP_PROP_FPS)

        frame_skip = 1
        if LIMIT_VIDEO_FPS and input_fps > TARGET_VIDEO_FPS:
            frame_skip = int(round(input_fps / TARGET_VIDEO_FPS))

        print("입력 영상:", input_width, "x", input_height, round(input_fps, 2), "FPS", "/ 목표 시연 FPS:", TARGET_VIDEO_FPS)

        cv2.namedWindow(WINDOW_NAME)

        cv2.createTrackbar("Confidence", WINDOW_NAME, 35, 100, on_trackbar)

        try:
            cv2.setTrackbarMin("Confidence", WINDOW_NAME, 1)
        except AttributeError:
            pass

        prev_time = time.time()

        frame_number = 0

        while True:
            ret, frame = cap.read()

            if not ret:
                print("프레임을 읽지 못했습니다. 영상이 끝났거나 입력에 문제가 있습니다.")
                break

            frame_number += 1

            if frame_skip > 1 and frame_number % frame_skip != 1:
                continue

            current_time = time.time()
            elapsed_time = current_time - prev_time
            prev_time = current_time

            if elapsed_time > 0:
                fps = 1.0 / elapsed_time
            else:
                fps = 0.0

            trackbar_value = cv2.getTrackbarPos("Confidence", WINDOW_NAME)

            if trackbar_value < 1:
                trackbar_value = 1

            confidence_threshold = trackbar_value / 100.0

            counts = {name: 0 for name in TARGET_CLASS_NAMES}

            ui_scale = get_ui_scale(frame)

            results = model(frame, conf=confidence_threshold, verbose=False)

            result = results[0]

            for box in result.boxes:
                class_id = int(box.cls[0])

                if class_id not in target_class_ids:
                    continue

                class_name = target_class_ids[class_id]

                confidence = float(box.conf[0])

                xyxy = box.xyxy[0].cpu().numpy()

                draw_detection(frame, xyxy, class_name, confidence, ui_scale)

                counts[class_name] += 1

            draw_count_info(frame, counts, fps, ui_scale)

            display_frame = resize_frame_for_display(frame)

            cv2.imshow(WINDOW_NAME, display_frame)

            key = cv2.waitKeyEx(1)

            if key == KEY_RIGHT:
                current_confidence = cv2.getTrackbarPos("Confidence", WINDOW_NAME)
                if current_confidence < 100:
                    current_confidence += 1
                cv2.setTrackbarPos("Confidence", WINDOW_NAME, current_confidence)

            elif key == KEY_LEFT:
                current_confidence = cv2.getTrackbarPos("Confidence", WINDOW_NAME)
                if current_confidence > 1:
                    current_confidence -= 1
                cv2.setTrackbarPos("Confidence", WINDOW_NAME, current_confidence)

            if key == ord("q") or key == 27:
                print("프로그램을 종료합니다.")
                break

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                print("창이 닫혀 프로그램을 종료합니다.")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
