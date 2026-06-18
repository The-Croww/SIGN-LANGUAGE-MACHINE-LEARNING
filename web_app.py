"""
signyarn! — ASL Sign Language Recognition Web App
Landing page + Main application
"""
import os
import sys
from pathlib import Path

from flask import Flask, render_template, request, jsonify, send_file
import torch
from PIL import Image
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from src.model import build_model

app = Flask(__name__)
app.static_folder = 'static'

# ============================================================
# FIND DATASET PATH
# ============================================================
def find_dataset_path():
    possible_paths = [
        Path("data"),
        Path("C:/Users/redar/.cache/kagglehub/datasets/ayuraj/asl-dataset/versions/1/asl_dataset"),
        Path("../data"),
    ]
    for p in possible_paths:
        if p.exists():
            return p.resolve()
    return None

DATASET_PATH = find_dataset_path()
print(f"[Dataset] Path: {DATASET_PATH}")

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
        print("[ERROR] Model not found!")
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
# TRANSFORMS
# ============================================================
from torchvision import transforms

def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

# ============================================================
# PREDICTION
# ============================================================
def predict_image(image: Image.Image):
    if model is None:
        return "No Model", 0.0

    transform = get_transform()
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = probs.max(1)

    class_name = idx_to_class.get(pred.item(), str(pred.item()))
    return class_name, conf.item()

# ============================================================
# FIND IMAGE FOR A CLASS
# ============================================================
def find_sign_image(class_name: str):
    """Find a sign image for a given class name."""
    if DATASET_PATH is None:
        return None

    names_to_try = [class_name.upper(), class_name.lower(), class_name]

    for name in names_to_try:
        class_dir = DATASET_PATH / name
        if class_dir.exists() and class_dir.is_dir():
            jpg_files = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.JPG"))
            if jpg_files:
                return str(jpg_files[0])
            jpeg_files = list(class_dir.glob("*.jpeg")) + list(class_dir.glob("*.JPEG"))
            if jpeg_files:
                return str(jpeg_files[0])
            png_files = list(class_dir.glob("*.png")) + list(class_dir.glob("*.PNG"))
            if png_files:
                return str(png_files[0])

    return None

# ============================================================
# ASL REFERENCE
# ============================================================
ASL_REFERENCE = {
    'A': 'Thumb on side of fist', 'B': 'Flat hand, thumb tucked',
    'C': 'Curved hand like C', 'D': 'Index up, others touch thumb',
    'E': 'Fingers curled, thumb over', 'F': 'Thumb touches middle finger',
    'G': 'Index and thumb out pointing', 'H': 'Index and middle together',
    'I': 'Pinky up, fist', 'J': 'I with circular motion',
    'K': 'Index, middle up, thumb between', 'L': 'L shape with thumb and index',
    'M': 'Thumb under 3 fingers', 'N': 'Thumb under 2 fingers',
    'O': 'Fingertips touch thumb in O', 'P': 'K pointing down',
    'Q': 'G pointing down', 'R': 'Index and middle crossed',
    'S': 'Fist with thumb on front', 'T': 'Thumb between index and middle',
    'U': 'Index and middle together up', 'V': 'Peace sign',
    'W': 'Three fingers up spread', 'X': 'Index bent like hook',
    'Y': 'Thumb and pinky out', 'Z': 'Index draws Z in air',
    'DEL': 'Fist rubbing on palm', 'SPACE': 'Space between words',
    'NOTHING': 'Neutral hand', '0': 'Zero / open hand',
    '1': 'Index finger pointing', '2': 'Peace sign / V',
    '3': 'Three fingers up', '4': 'Four fingers spread',
    '5': 'Five fingers spread', '6': 'Thumb and pinky out',
    '7': 'Thumb and ring touch', '8': 'Index and thumb touch',
    '9': 'Pinky and thumb out',
}

# ============================================================
# PAGES
# ============================================================
@app.route('/')
def landing():
    """Landing page — signyarn! homepage"""
    return render_template('landing.html')

@app.route('/presentation')
def presentation():
    return render_template('presentation.html')

@app.route('/walkthrough')
def walkthrough():
    return render_template('walkthrough.html')

@app.route('/slides')
def slides():
    """Full-screen ML analysis slide deck presentation"""
    return render_template('slides.html')

@app.route('/stats')
def stats():
    """Statistical analysis and ML overview page"""
    return render_template('stats.html')

@app.route('/app')
def app_page():
    """Main application page — the ASL translator"""
    classes = sorted(idx_to_class.values()) if idx_to_class else []
    return render_template('index.html', classes=classes, device=str(device),
                           dataset_found=DATASET_PATH is not None)

@app.route('/get_sign_images', methods=['POST'])
def get_sign_images():
    """Get ASL sign images for a given word."""
    data = request.get_json()
    word = data.get('word', '').upper()

    results = []

    for char in word:
        if char == ' ':
            results.append({
                'char': ' ',
                'label': 'SPACE',
                'has_image': False,
                'reference': 'Space between words',
                'confidence': 100
            })
        else:
            img_path = find_sign_image(char)

            if img_path:
                try:
                    image = Image.open(img_path).convert('RGB')
                    pred_class, conf = predict_image(image)
                    conf_pct = round(conf * 100, 1)
                except:
                    conf_pct = 0

                results.append({
                    'char': char,
                    'label': char,
                    'has_image': True,
                    'reference': ASL_REFERENCE.get(char, 'ASL sign'),
                    'confidence': conf_pct
                })
            else:
                results.append({
                    'char': char,
                    'label': char,
                    'has_image': False,
                    'reference': ASL_REFERENCE.get(char, 'ASL sign'),
                    'confidence': 0
                })

    return jsonify({'signs': results, 'word': word})

@app.route('/img/<class_name>')
def serve_sign_image(class_name):
    """Serve a sign image for a given class name."""
    img_path = find_sign_image(class_name)

    if img_path is None:
        return "Image not found", 404

    try:
        return send_file(img_path, mimetype='image/jpeg')
    except Exception as e:
        print(f"Error serving image {img_path}: {e}")
        return "Error loading image", 500

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image'})

        file = request.files['image']
        image = Image.open(file.stream).convert('RGB')

        img_array = np.array(image)
        if np.mean(img_array) < 20:
            return jsonify({'class_name': '—', 'confidence': 0, 'reference': 'Image too dark'})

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
    print("  signyarn! — ASL Sign Language Translator")
    print(f"  Dataset: {DATASET_PATH}")
    print("  Open: http://0.0.0.0:5000")
    print("=" * 50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)