"""
ASL Sign Language Recognition — Web App
Opens in your browser with a modern interface.
"""
import os
import sys
from pathlib import Path

from flask import Flask, render_template, request, jsonify, Response
import torch
from PIL import Image
import cv2
import numpy as np
import io
import base64

sys.path.insert(0, os.path.dirname(__file__))
from src.dataset import ASLTransforms
from src.model import build_model

app = Flask(__name__)

# ============================================================
# MODEL LOADING
# ============================================================
model = None
idx_to_class = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model():
    global model, idx_to_class
    model_path = Path("models/best_model.pt")
    if not model_path.exists():
        print("[ERROR] Model not found! Run train first.")
        return

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    class_to_idx = checkpoint.get('class_to_idx', {})
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    num_classes = len(class_to_idx)
    model = build_model("mobilenet_v2", num_classes, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.to(device)
    model.eval()
    print(f"[OK] Model loaded: {num_classes} classes on {device}")

load_model()

# ============================================================
# PREDICTION
# ============================================================
def predict_image(image: Image.Image):
    if model is None:
        return "No Model", 0.0

    transform = ASLTransforms.get_val_transforms(224)
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = probs.max(1)

    class_name = idx_to_class.get(pred.item(), str(pred.item()))
    return class_name, conf.item()

# ============================================================
# ASL REFERENCE
# ============================================================
ASL_REFERENCE = {
    'A': 'Thumb on side of fist', 'B': 'Flat hand, thumb tucked',
    'C': 'Curved hand like C', 'D': 'Index up, others touch thumb tip',
    'E': 'Fingers curled, thumb over fingers', 'F': 'Thumb touches middle finger',
    'G': 'Index and thumb out pointing', 'H': 'Index and middle together pointing',
    'I': 'Pinky up, fist', 'J': 'I with motion', 'K': 'Index, middle up, thumb between',
    'L': 'L shape with thumb and index', 'M': 'Thumb under 3 fingers',
    'N': 'Thumb under 2 fingers', 'O': 'All fingertips touch thumb in O',
    'P': 'K pointing down', 'Q': 'G pointing down', 'R': 'Index and middle crossed',
    'S': 'Fist with thumb on front', 'T': 'Thumb between index and middle',
    'U': 'Index and middle together up', 'V': 'Peace sign',
    'W': 'Three fingers up', 'X': 'Index bent like hook', 'Y': 'Thumb and pinky out',
    'Z': 'Index draws Z in air', 'del': 'Fist rubbing on palm',
    'space': 'Open hand waggle', 'nothing': 'Neutral / no sign'
}

# ============================================================
# PAGES
# ============================================================
@app.route('/')
def index():
    classes = sorted(idx_to_class.values()) if idx_to_class else []
    return render_template('index.html', classes=classes,
                           reference=ASL_REFERENCE, device=str(device))

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'})

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})

    try:
        image = Image.open(file.stream).convert('RGB')
        class_name, confidence = predict_image(image)
        reference = ASL_REFERENCE.get(class_name, "No description")

        return jsonify({
            'class_name': class_name,
            'confidence': round(confidence * 100, 1),
            'reference': reference
        })
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/webcam_feed')
def webcam_feed():
    """Streaming webcam with real-time prediction overlay."""
    def generate():
        cap = cv2.VideoCapture(0)
        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame_rgb.shape[:2]

            # Border
            cv2.rectangle(frame_rgb, (30, 30), (w - 30, h - 30), (88, 166, 255), 3)

            # Predict every 15 frames
            if frame_count % 15 == 0 and model is not None:
                pil_img = Image.fromarray(frame_rgb)
                class_name, conf = predict_image(pil_img)

                # Draw prediction
                label = f"{class_name}  {conf * 100:.0f}%"
                cv2.putText(frame_rgb, label, (40, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.8, (88, 166, 255), 4)

            # Encode to JPEG
            ret_jpeg = cv2.imencode('.jpg', cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))[1]
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + ret_jpeg.tobytes() + b'\r\n')

            frame_count += 1

        cap.release()

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/webcam_predict', methods=['POST'])
def webcam_predict():
    """Predict a single frame from webcam."""
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'error': 'No image data'})

    try:
        # Decode base64 image
        img_bytes = base64.b64decode(data['image'].split(',')[1])
        image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        class_name, confidence = predict_image(image)
        reference = ASL_REFERENCE.get(class_name, "No description")

        return jsonify({
            'class_name': class_name,
            'confidence': round(confidence * 100, 1),
            'reference': reference
        })
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("  ASL Sign Language Recognition — Web App")
    print("  Open: http://127.0.0.1:5000")
    print("=" * 50 + "\n")
    app.run(debug=True, port=5000)