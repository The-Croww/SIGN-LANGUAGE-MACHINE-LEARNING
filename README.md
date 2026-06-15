================================================================================
🤟 ASL SIGN LANGUAGE RECOGNITION
================================================================================

A complete machine learning web application that recognizes American Sign 
Language (ASL) alphabet from images.

Features:
- Upload any sign image to get a prediction
- Type a word → See all ASL sign images displayed in a row
- Text-to-speech to speak spelled words
- 98.4% accuracy on 37 ASL classes
- Modern web interface (runs in browser)

================================================================================
📋 REQUIREMENTS
================================================================================

Before you start, make sure you have these installed:

1. Python 3.10 or 3.11
   Download: https://www.python.org/downloads/

2. pip (comes with Python automatically)

================================================================================
🚀 QUICK START (5 STEPS)
================================================================================

STEP 1: COPY PROJECT FILES
--------------------------
Copy all project files to your computer. Keep the folder structure intact.

STEP 2: INSTALL PYTHON PACKAGES
-------------------------------
Open your terminal/command prompt and run:

    cd sign-lang-project
    pip install -r requirements.txt

Packages installed:
- torch (PyTorch)
- torchvision
- flask (web server)
- kagglehub (dataset downloader)
- pillow (image handling)
- numpy
- scikit-learn
- pyyaml
- tqdm
- matplotlib
- seaborn

STEP 3: DOWNLOAD THE DATASET
----------------------------
Run this command to download the ASL dataset:

    python main.py --mode download

This will download ~2,515 ASL sign images (37 classes) into the data/ folder.

STEP 4: TRAIN THE MODEL
-----------------------
Run this command to train the machine learning model:

    python main.py --mode train

Expected training time:
- With GPU: 3-5 minutes
- With CPU: 30-45 minutes

After training, you will see:
    Test Accuracy: 98.4%
    Best model saved: models/best_model.pt

STEP 5: RUN THE WEB APP
-----------------------
Start the web application:

    python web_app.py

Then open your browser and go to:

    http://127.0.0.1:5000

================================================================================
📁 PROJECT STRUCTURE
================================================================================

sign-lang-project/
├── web_app.py           ← Web application (runs on port 5000)
├── main.py              ← CLI tool (download, train, evaluate, predict)
├── requirements.txt     ← List of Python packages
├── configs/
│   └── config.yaml      ← Hyperparameters for training
├── src/
│   ├── __init__.py
│   ├── dataset.py       ← Data loading & augmentation
│   ├── model.py         ← Neural network architecture
│   ├── train.py         ← Training loop
│   ├── evaluate.py      ← Evaluation & metrics
│   ├── predict.py       ← Inference script
│   └── download_dataset.py
├── templates/
│   └── index.html       ← HTML for web app
├── static/
│   ├── style.css        ← CSS styles
│   └── script.js        ← JavaScript
├── models/
│   └── best_model.pt    ← Trained model (created after training)
├── data/                ← Dataset images (created after download)
│   ├── A/               ← Images of letter A
│   ├── B/               ← Images of letter B
│   └── ... (37 folders)
└── logs/                ← TensorBoard training logs

================================================================================
🎯 AVAILABLE COMMANDS
================================================================================

Download dataset:
    python main.py --mode download

Train model:
    python main.py --mode train

Evaluate model:
    python main.py --mode evaluate --model models/best_model.pt

Predict a single image:
    python main.py --mode predict --model models/best_model.pt --image path/to/image.jpg

Run everything (download + train + evaluate):
    python main.py --mode full

Run web app:
    python web_app.py

================================================================================
🔧 CONFIGURATION
================================================================================

Edit configs/config.yaml to change training settings:

    train:
      batch_size: 32          # Increase for faster training
      epochs: 50              # Decrease for quicker tests
      learning_rate: 0.001    # Adjust learning speed

    model:
      name: "mobilenet_v2"    # Can also use: resnet18, efficientnet_b0
      num_classes: 37         # Number of ASL signs
      pretrained: true        # Use pre-trained weights

================================================================================
📊 MODEL PERFORMANCE
================================================================================

    Test Accuracy: 98.41%
    Test F1 Score: 0.9838
    Number of Classes: 37
    Training Images: 1,761
    Validation Images: 377
    Test Images: 377

================================================================================
⚠️ TROUBLESHOOTING
================================================================================

PROBLEM: "Module not found" error
SOLUTION: Run this:
    pip install -r requirements.txt

PROBLEM: "Dataset not found" error
SOLUTION: Run this first:
    python main.py --mode download

PROBLEM: Webcam not working
SOLUTION:
    - Allow camera access in your browser
    - Make sure no other app is using the camera
    - Try Chrome or Edge browser

PROBLEM: Training is too slow
SOLUTION:
    - If you have an NVIDIA GPU, install CUDA
    - Or reduce epochs in config.yaml:
        train:
          epochs: 10

PROBLEM: Model accuracy is low
SOLUTION:
    - Increase training epochs
    - Increase batch size
    - Make sure dataset downloaded correctly
    - Check num_classes in config matches actual classes

================================================================================
🔄 UPDATING THE MODEL
================================================================================

To train a new model:
    1. Delete models/best_model.pt
    2. Run: python main.py --mode train
    3. New model will be saved automatically

To change the dataset:
    1. Update dataset_name in configs/config.yaml
    2. Delete the old data/ folder
    3. Run: python main.py --mode download

================================================================================
📚 TECHNOLOGIES USED
================================================================================

    Python         - Programming language
    PyTorch        - Deep learning framework
    Torchvision    - Pre-trained models & transforms
    Flask          - Web application framework
    HTML/CSS/JS    - Frontend interface
    MobileNetV2    - Pre-trained CNN architecture
    Transfer Learning - Using pre-trained weights

================================================================================
COPY-PASTE QUICK REFERENCE
================================================================================

# Navigate to project folder
cd sign-lang-project

# Install all packages
pip install -r requirements.txt

# Download dataset
python main.py --mode download

# Train model
python main.py --mode train

# Run web app
python web_app.py

# Open browser
http://127.0.0.1:5000

================================================================================