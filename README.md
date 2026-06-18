# 🤟 ASL Sign Language Recognition

A complete machine learning web application that recognizes **American Sign Language (ASL)** alphabet signs from images using deep learning.

---

## ✨ Features

* 📷 Upload an ASL sign image and get predictions instantly
* 🔤 Type a word and display all corresponding ASL sign images
* 🔊 Text-to-speech support for spelled words
* 🎯 Achieves **98.4% accuracy** on **37 ASL classes**
* 🌐 Modern browser-based web interface
* ⚡ Powered by PyTorch and Flask

---

## 📸 Demo

| Feature          | Preview                                |
| ---------------- | -------------------------------------- |
| Image Prediction | Upload an image and classify ASL signs |
| Word to ASL      | Convert words into sign sequences      |
| Speech Output    | Hear spelled words with text-to-speech |

---

# 📋 Requirements

Before starting, install the following:

* Python **3.10** or **3.11**
* pip (included with Python)

### Download Python

https://www.python.org/downloads/

---

# 🚀 Quick Start

## 1️⃣ Clone or Copy the Project

```bash
git clone <your-repo-url>
cd sign-lang-project
```

---

## 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### Installed Packages

* torch
* torchvision
* flask
* kagglehub
* pillow
* numpy
* scikit-learn
* pyyaml
* tqdm
* matplotlib
* seaborn

---

## 3️⃣ Download the Dataset

```bash
python main.py --mode download
```

This downloads approximately **2,515 ASL images** across **37 classes** into the `data/` folder.

---

## 4️⃣ Train the Model

```bash
python main.py --mode train
```

### Expected Training Time

| Hardware | Time          |
| -------- | ------------- |
| GPU      | 3–5 minutes   |
| CPU      | 30–45 minutes |

### Output

```bash
Test Accuracy: 98.4%
Best model saved: models/best_model.pt
```

---

## 5️⃣ Run the Web Application

```bash
python web_app.py
```

Open your browser:

```text
http://127.0.0.1:5000
```

---

# 📁 Project Structure

```text
sign-lang-project/
│
├── web_app.py                 # Flask web application
├── main.py                    # CLI tool
├── requirements.txt           # Python dependencies
│
├── configs/
│   └── config.yaml            # Training configuration
│
├── src/
│   ├── __init__.py
│   ├── dataset.py             # Data loading & augmentation
│   ├── model.py               # Neural network architecture
│   ├── train.py               # Training pipeline
│   ├── evaluate.py            # Evaluation metrics
│   ├── predict.py             # Prediction/inference
│   └── download_dataset.py
│
├── templates/
│   └── index.html             # Web UI template
│
├── static/
│   ├── style.css              # Frontend styles
│   └── script.js              # Frontend JavaScript
│
├── models/
│   └── best_model.pt          # Trained model
│
├── data/                      # Downloaded dataset
│   ├── A/
│   ├── B/
│   └── ...
│
└── logs/                      # TensorBoard logs
```

---

# 🎯 Available Commands

## Download Dataset

```bash
python main.py --mode download
```

## Train Model

```bash
python main.py --mode train
```

## Evaluate Model

```bash
python main.py --mode evaluate --model models/best_model.pt
```

## Predict a Single Image

```bash
python main.py --mode predict --model models/best_model.pt --image path/to/image.jpg
```

## Run Full Pipeline

```bash
python main.py --mode full
```

## Launch Web App

```bash
python web_app.py
```

---

# ⚙️ Configuration

Modify training settings in:

```text
configs/config.yaml
```

Example:

```yaml
train:
  batch_size: 32
  epochs: 50
  learning_rate: 0.001

model:
  name: "mobilenet_v2"
  num_classes: 37
  pretrained: true
```

### Supported Models

* MobileNetV2
* ResNet18
* EfficientNet-B0

---

# 📊 Model Performance

| Metric            | Score  |
| ----------------- | ------ |
| Test Accuracy     | 98.41% |
| F1 Score          | 0.9838 |
| Classes           | 37     |
| Training Images   | 1,761  |
| Validation Images | 377    |
| Test Images       | 377    |

---

# 🧠 Technologies Used

| Technology        | Purpose                        |
| ----------------- | ------------------------------ |
| Python            | Programming Language           |
| PyTorch           | Deep Learning Framework        |
| Torchvision       | Pretrained Models & Transforms |
| Flask             | Backend Web Framework          |
| HTML/CSS/JS       | Frontend Interface             |
| MobileNetV2       | CNN Architecture               |
| Transfer Learning | Faster & Better Training       |

---

# ⚠️ Troubleshooting

## Module Not Found Error

```bash
pip install -r requirements.txt
```

---

## Dataset Not Found

```bash
python main.py --mode download
```

---

## Webcam Not Working

* Allow camera access in your browser
* Ensure no other app is using the webcam
* Use Chrome or Edge browser

---

## Training Is Too Slow

### Option 1 — Use GPU with CUDA

Install NVIDIA CUDA support.

### Option 2 — Reduce Epochs

```yaml
train:
  epochs: 10
```

---

## Low Model Accuracy

Try the following:

* Increase training epochs
* Increase batch size
* Verify dataset download completed correctly
* Ensure `num_classes` matches dataset classes

---

# 🔄 Updating the Model

## Retrain the Model

```bash
rm models/best_model.pt
python main.py --mode train
```

---

## Change the Dataset

1. Update `dataset_name` in `configs/config.yaml`
2. Delete the `data/` folder
3. Run:

```bash
python main.py --mode download
```

---

# 📌 Quick Reference

```bash
# Navigate to project
cd sign-lang-project

# Install dependencies
pip install -r requirements.txt

# Download dataset
python main.py --mode download

# Train model
python main.py --mode train

# Run web app
python web_app.py
```

Open:

```text
http://127.0.0.1:5000
```

---

# ⭐ Future Improvements

* 🎥 Real-time webcam recognition
* 📱 Mobile-responsive UI
* 🌍 Support for multiple sign languages
* ☁️ Cloud deployment
* 📊 Live prediction confidence charts

---

# 📄 License

This project is open-source and available under the MIT License.

---

# 🙌 Acknowledgements

* PyTorch
* Flask
* Kaggle Dataset Contributors
* Open-source ML community
