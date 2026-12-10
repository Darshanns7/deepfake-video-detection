
import os
import json
import uuid

import cv2
import numpy as np
import torch
import torch.nn as nn

from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from torchvision import models, transforms
from mtcnn import MTCNN


# -------------------------------
# 1. APPLICATION CONFIGURATION
# -------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "models")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_efficientnet_b0_mtcnn.pth"
)

CONFIG_PATH = os.path.join(
    MODEL_DIR,
    "final_inference_config.json"
)

os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}

device = torch.device("cpu")


# -------------------------------
# 2. LOAD MODEL CONFIGURATION
# -------------------------------

with open(CONFIG_PATH, "r") as file:
    model_config = json.load(file)


# -------------------------------
# 3. LOAD EFFICIENTNET MODEL
# -------------------------------

inference_model = models.efficientnet_b0(
    weights=None
)

in_features = inference_model.classifier[1].in_features

inference_model.classifier[1] = nn.Linear(
    in_features,
    2
)

state_dict = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

inference_model.load_state_dict(state_dict)

inference_model = inference_model.to(device)
inference_model.eval()


# -------------------------------
# 4. INITIALIZE MTCNN
# -------------------------------

face_detector = MTCNN(device="CPU:0")


# -------------------------------
# 5. IMAGE TRANSFORMATION
# -------------------------------

inference_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# -------------------------------
# 6. FACE PREPROCESSING
# -------------------------------

def preprocess_frame(frame):

    resized_frame = cv2.resize(
        frame,
        (224, 224)
    )

    rgb_frame = cv2.cvtColor(
        resized_frame,
        cv2.COLOR_BGR2RGB
    )

    faces = face_detector.detect_faces(rgb_frame)

    valid_faces = [
        face for face in faces
        if face["confidence"] >= model_config["face_confidence_threshold"]
        and face["box"][2] > 0
        and face["box"][3] > 0
    ]

    if valid_faces:

        largest_face = max(
            valid_faces,
            key=lambda face: face["box"][2] * face["box"][3]
        )

        x, y, w, h = largest_face["box"]

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(224, x + w)
        y2 = min(224, y + h)

        face_crop = rgb_frame[y1:y2, x1:x2]

        if face_crop.size > 0:

            processed = cv2.resize(
                face_crop,
                (224, 224)
            )

            return processed, True

    return rgb_frame, False


# -------------------------------
# 7. VIDEO FRAME EXTRACTION
# -------------------------------

def extract_video_frames(video_path):

    num_frames = model_config["frames_per_video"]

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Unable to open video.")

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if total_frames < 1:
        cap.release()
        raise ValueError("Video contains no readable frames.")

    frame_indices = np.linspace(
        0,
        total_frames - 1,
        num_frames,
        dtype=int
    )

    extracted_frames = []

    for frame_index in frame_indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        success, frame = cap.read()

        if success:
            extracted_frames.append(frame)

    cap.release()

    if len(extracted_frames) != num_frames:
        raise ValueError("Unable to extract all required frames.")

    return extracted_frames


# -------------------------------
# 8. VIDEO PREDICTION
# -------------------------------

def predict_video(video_path):

    frames = extract_video_frames(video_path)

    processed_frames = []
    detected_faces = 0

    for frame in frames:

        processed, face_found = preprocess_frame(frame)

        processed_frames.append(processed)

        if face_found:
            detected_faces += 1

    input_batch = torch.stack([
        inference_transform(frame)
        for frame in processed_frames
    ]).to(device)

    with torch.no_grad():

        outputs = inference_model(input_batch)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        fake_probabilities = probabilities[:, 0].numpy()

    average_fake_probability = float(
        np.mean(fake_probabilities)
    )

    average_real_probability = (
        1 - average_fake_probability
    )

    threshold = model_config["prediction_threshold"]

    prediction = (
        "FAKE"
        if average_fake_probability >= threshold
        else "REAL"
    )

    return {
        "prediction": prediction,
        "fake_probability": round(
            average_fake_probability * 100, 2
        ),
        "real_probability": round(
            average_real_probability * 100, 2
        ),
        "frames_processed": len(frames),
        "faces_detected": detected_faces,
        "fallback_frames": len(frames) - detected_faces
    }


# -------------------------------
# 9. FILE VALIDATION
# -------------------------------

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# -------------------------------
# 10. HOME ROUTE
# -------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# -------------------------------
# 11. VIDEO PREDICTION API
# -------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    if "video" not in request.files:

        return jsonify({
            "error": "No video file provided."
        }), 400

    file = request.files["video"]

    if file.filename == "":

        return jsonify({
            "error": "No file selected."
        }), 400

    if not allowed_file(file.filename):

        return jsonify({
            "error": "Unsupported file format."
        }), 400

    safe_name = secure_filename(file.filename)

    unique_name = f"{uuid.uuid4().hex}_{safe_name}"

    video_path = os.path.join(
        UPLOAD_DIR,
        unique_name
    )

    try:

        file.save(video_path)

        result = predict_video(video_path)

        result["warning"] = (
            "Experimental AI prediction. "
            "This result is not a guarantee of authenticity."
        )

        return jsonify(result)

    except ValueError as error:

        return jsonify({
            "error": str(error)
        }), 400

    except Exception:

        app.logger.exception("Video prediction failed.")

        return jsonify({
            "error": "Video processing failed."
        }), 500

    finally:

        if os.path.exists(video_path):
            os.remove(video_path)


# -------------------------------
# 12. APPLICATION ENTRY POINT
# -------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
