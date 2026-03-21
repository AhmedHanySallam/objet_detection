
from fastapi import FastAPI, UploadFile,File
from fastapi.responses import StreamingResponse
from ultralytics import YOLO
import cv2
import numpy as np
import io
import mlflow
import os
import uuid
from database import init_db, insert_data

# إنشاء فولدر للصور
os.makedirs("images/input", exist_ok=True)
os.makedirs("images/output", exist_ok=True)

# إنشاء الداتابيز
init_db()

mlflow.set_tracking_uri("http://localhost:5000")
classNames = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]



app = FastAPI()

# تحميل الموديل مرة واحدة (مهم للأداء)
model = YOLO("yolov8n.pt")


@app.post("/detect-image")
async def detect_image(file: UploadFile = File(...)):

    contents = await file.read()
    filename = str(uuid.uuid4()) + ".jpg"
    input_path = f"images/input/{filename}"
    output_path = f"images/output/{filename}"

    # حفظ الصورة الأصلية
    with open(input_path, "wb") as f:
        f.write(contents)

    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    results = model(img)

    detected_objects = []
    confidences = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            label = f"{classNames[cls]} {conf:.2f}"

            detected_objects.append(label)
            confidences.append(conf)

            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # حفظ الصورة الناتجة
    cv2.imwrite(output_path, img)
    insert_data(input_path, output_path, ",".join(detected_objects))

    # ================= MLflow Logging =================
    mlflow.set_experiment("yolo_detection_experiment")
    with mlflow.start_run():
        mlflow.log_param("input_image", input_path)
        mlflow.log_param("num_objects", len(detected_objects))
        mlflow.log_param("objects_detected", ",".join(detected_objects))
        mlflow.log_metric("avg_confidence", 
                          float(np.mean(confidences)) if confidences else 0)
        mlflow.log_artifact(output_path, artifact_path="output_images")
    # ==================================================

    # رجّع الصورة
    _, buffer = cv2.imencode(".jpg", img)
    return StreamingResponse(io.BytesIO(buffer), media_type="image/jpeg")

@app.get("/detections")
def get_detections():
    import sqlite3

    conn = sqlite3.connect("images.db")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM detections")
    data = cursor.fetchall()

    conn.close()
    return data