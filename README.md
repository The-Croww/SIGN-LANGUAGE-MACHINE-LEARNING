# ASL Sign Language Recognition

A complete ML pipeline for ASL sign language recognition using PyTorch + transfer learning.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download dataset
python main.py --mode download

# Train
python main.py --mode train

# Predict
python main.py --mode predict --model models/best_model.pt --image test.jpg