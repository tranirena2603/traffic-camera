import cv2
import os
import time
import easyocr

from datetime import datetime
from flask import Flask, Response, render_template, jsonify
from ultralytics import YOLO

app = Flask(__name__)

cap = cv2.VideoCapture("images/video3.mp4")

vehicle_model = YOLO("model/yolov8s.pt")

plate_model = YOLO(
    "model/license_plate_detector.pt"
)

reader = easyocr.Reader(
    ['en'],
    gpu=False
)

DETECTION_FOLDER = "static/detections"

os.makedirs(
    DETECTION_FOLDER,
    exist_ok=True
)

recent_detections = []

last_save_time = {}

def generate_frames():

    global recent_detections
    global last_save_time

    while True:

        ret, frame = cap.read()

        if not ret:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                0
            )

            continue

        vehicle_results = vehicle_model(
            frame,
            verbose=False
        )

        if vehicle_results:

            for detection in vehicle_results[0].boxes:

                class_id = int(
                    detection.cls[0]
                )

                # car motorcycle bus truck
                if class_id not in [2, 3, 5, 7]:
                    continue

                confidence = float(
                    detection.conf[0]
                )

                if confidence < 0.5:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    detection.xyxy[0]
                )

                label = vehicle_model.names[
                    class_id
                ]

                crop = frame[
                    y1:y2,
                    x1:x2
                ]

                if crop.size == 0:
                    continue

                now = time.time()

                if label not in last_save_time:
                    last_save_time[label] = 0

                # lưu mỗi 2 giây / loại xe
                if now - last_save_time[label] >= 2:

                    plate_image_path = ""
                    plate_text = ""
                    plate_results = plate_model(
                        crop,
                        verbose=False
                    )

                    if (
                        len(plate_results) > 0
                        and len(
                            plate_results[0].boxes
                        ) > 0
                    ):

                        plate_box = (
                            plate_results[0]
                            .boxes[0]
                        )

                        px1, py1, px2, py2 = map(
                            int,
                            plate_box.xyxy[0]
                        )

                        plate_crop = crop[
                            py1:py2,
                            px1:px2
                        ]

                        if plate_crop.size > 0:
                            plate_filename = (
                                "plate_"
                                + datetime.now()
                                .strftime(
                                    "%Y%m%d_%H%M%S_%f"
                                )
                                + ".jpg"
                            )

                            plate_filepath = (
                                os.path.join(
                                    DETECTION_FOLDER,
                                    plate_filename
                                )
                            )

                            cv2.imwrite(
                                plate_filepath,
                                plate_crop
                            )

                            plate_image_path = (
                                f"/static/detections/{plate_filename}"
                            )

                            try:

                                gray = cv2.cvtColor(
                                    plate_crop,
                                    cv2.COLOR_BGR2GRAY
                                )

                                gray = cv2.resize(
                                    gray,
                                    None,
                                    fx=3,
                                    fy=3,
                                    interpolation=cv2.INTER_CUBIC
                                )

                                gray = cv2.GaussianBlur(
                                    gray,
                                    (3, 3),
                                    0
                                )

                                _, gray = cv2.threshold(
                                    gray,
                                    0,
                                    255,
                                    cv2.THRESH_BINARY
                                    + cv2.THRESH_OTSU
                                )

                                ocr_result = (
                                    reader.readtext(
                                        gray,
                                        detail=0
                                    )
                                )

                                if len(
                                    ocr_result
                                ) > 0:

                                    plate_text = (
                                        "".join(
                                            ocr_result
                                        )
                                    )

                                    plate_text = (
                                        plate_text
                                        .replace(
                                            " ",
                                            ""
                                        )
                                    )

                            except Exception as e:

                                print(
                                    "OCR Error:",
                                    e
                                )

                            # vẽ box biển số
                            cv2.rectangle(
                                crop,
                                (px1, py1),
                                (px2, py2),
                                (255, 0, 0),
                                2
                            )
                    vehicle_filename = (
                        f"{label}_"
                        f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
                    )

                    vehicle_filepath = (
                        os.path.join(
                            DETECTION_FOLDER,
                            vehicle_filename
                        )
                    )

                    cv2.imwrite(
                        vehicle_filepath,
                        crop
                    )

                    recent_detections.insert(
                        0,
                        {
                            "image":
                                f"/static/detections/{vehicle_filename}",

                            "plate_image":
                                plate_image_path,

                            "plate_text":
                                plate_text,

                            "label":
                                label,

                            "confidence":
                                round(
                                    confidence,
                                    2
                                ),

                            "time":
                                datetime.now()
                                .strftime(
                                    "%H:%M:%S"
                                )
                        }
                    )

                    recent_detections = (
                        recent_detections[:6]
                    )

                    last_save_time[
                        label
                    ] = now
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"{label} {confidence:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        _, buffer = cv2.imencode(
            ".jpg",
            frame
        )

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + buffer.tobytes()
            + b'\r\n'
        )

@app.route("/")
def index():

    return render_template(
        "index.html"
    )

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype=
        'multipart/x-mixed-replace; boundary=frame'
    )

@app.route("/detections")
def detections():

    return jsonify(
        recent_detections
    )

# =========================
# Run
# =========================
if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )