"""
ASL Sign Language Recognition GUI
A modern, unique interface for sign language prediction.
"""
import os
import sys
import threading
import time
from pathlib import Path

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import torch
from PIL import Image, ImageTk
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.dataset import ASLTransforms
from src.model import build_model

BG_DARK = "#0D1117"
BG_CARD = "#161B22"
BG_CARD2 = "#1C2128"
ACCENT = "#58A6FF"
ACCENT_GREEN = "#3FB950"
ACCENT_RED = "#F85149"
ACCENT_YELLOW = "#D29922"
TEXT_PRIMARY = "#E6EDF3"
TEXT_SECONDARY = "#8B949E"

FONT_TITLE = ("Segoe UI", 20, "bold")
FONT_SUB = ("Segoe UI", 13, "bold")
FONT_BODY = ("Segoe UI", 11)
FONT_SMALL = ("Segoe UI", 9)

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


class ASLClassifierGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("ASL Sign Language Recognizer")
        self.root.configure(bg=BG_DARK)
        self.root.geometry("1100x750")
        self.root.minsize(900, 650)

        # State variables
        self.model = None
        self.class_to_idx = None
        self.idx_to_class = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cap = None
        self.is_webcam_running = False
        self.webcam_thread = None
        self.predicted_class = tk.StringVar(value="—")
        self.confidence = tk.DoubleVar(value=0.0)
        self.spelled_word = ""
        self.confidence_history = []

        # Build UI first
        self._setup_ui()
        # Then load model
        self._load_model()

    def _load_model(self):
        model_path = Path("models/best_model.pt")
        if not model_path.exists():
            self._update_status(f"Model not found at {model_path.resolve()}. Train first!", "red")
            return

        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            self.class_to_idx = checkpoint.get('class_to_idx', {})
            self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

            num_classes = len(self.class_to_idx)
            self.model = build_model("mobilenet_v2", num_classes, pretrained=False)
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            self.model.to(self.device)
            self.model.eval()

            self._update_status(f"Model loaded! ({num_classes} classes) on {self.device}", "green")

            # Populate class list
            if self.idx_to_class:
                for idx in sorted(self.idx_to_class.keys()):
                    name = self.idx_to_class[idx]
                    color = ACCENT if name not in ('del', 'space', 'nothing') else TEXT_SECONDARY
                    lbl = tk.Label(self.scroll_frame, text=f"  {name}", font=FONT_SMALL,
                                   fg=color, bg=BG_CARD, anchor="w", padx=5, pady=1)
                    lbl.pack(fill="x")

        except Exception as e:
            self._update_status(f"Model load error: {e}", "red")

    def _setup_ui(self):
        # Header
        header = tk.Frame(self.root, bg=BG_DARK)
        header.pack(fill="x", padx=20, pady=(15, 5))

        tk.Label(header, text="ASL Sign Language Recognizer",
                 font=FONT_TITLE, fg=ACCENT, bg=BG_DARK).pack(side="left")

        tk.Label(header, text=f"Device: {self.device}",
                 font=FONT_SMALL, fg=TEXT_SECONDARY, bg=BG_DARK).pack(side="right", pady=5)

        ttk.Separator(self.root, orient="horizontal").pack(fill="x", padx=15)

        # Main content
        main = tk.Frame(self.root, bg=BG_DARK)
        main.pack(fill="both", expand=True, padx=20, pady=10)

        # Left panel
        left = tk.Frame(main, bg=BG_CARD, width=600)
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))
        left.pack_propagate(False)
        self._setup_left_panel(left)

        # Right panel
        right = tk.Frame(main, bg=BG_CARD, width=350)
        right.pack(side="right", fill="both", padx=(10, 0))
        right.pack_propagate(False)
        self._setup_right_panel(right)

        # Bottom bar
        bottom = tk.Frame(self.root, bg=BG_CARD, height=60)
        bottom.pack(fill="x", padx=15, pady=(5, 10))

        tk.Label(bottom, text="Word Builder:",
                 font=FONT_SUB, fg=TEXT_SECONDARY, bg=BG_CARD).pack(side="left", padx=(15, 5), pady=15)

        self.word_label = tk.Label(bottom, text="",
                                   font=("Segoe UI", 18, "bold"), fg=ACCENT, bg=BG_CARD)
        self.word_label.pack(side="left", pady=10)

        tk.Button(bottom, text="Speak", font=FONT_BODY,
                  bg=ACCENT, fg="white", relief="flat", padx=15,
                  command=self._speak_word).pack(side="right", padx=(0, 10), pady=10)

        tk.Button(bottom, text="Clear", font=FONT_BODY,
                  bg=BG_CARD2, fg=TEXT_PRIMARY, relief="flat", padx=15,
                  command=self._clear_word).pack(side="right", padx=(0, 10), pady=10)

        # Status bar
        self.status_bar = tk.Label(self.root, text="Ready",
                                   font=FONT_SMALL, fg=TEXT_SECONDARY, bg=BG_DARK, anchor="w")
        self.status_bar.pack(fill="x", padx=20, pady=(0, 5))

    def _setup_left_panel(self, parent):
        # Webcam / image display
        self.video_label = tk.Label(parent, bg="#0D1117", width=560, height=380,
                                    text="\n  Click 'Start Webcam' or 'Upload Image'\n  to get started\n",
                                    font=FONT_BODY, fg=TEXT_SECONDARY)
        self.video_label.pack(pady=(15, 10))

        # Controls
        controls = tk.Frame(parent, bg=BG_CARD)
        controls.pack(fill="x", padx=15, pady=(0, 10))

        self.webcam_btn = tk.Button(controls, text="Start Webcam", font=FONT_BODY,
                                    bg=ACCENT_GREEN, fg="white", relief="flat",
                                    padx=20, pady=8, command=self._toggle_webcam)
        self.webcam_btn.pack(side="left", padx=(0, 10))

        tk.Button(controls, text="Upload Image", font=FONT_BODY,
                  bg=BG_CARD2, fg=TEXT_PRIMARY, relief="flat", padx=20, pady=8,
                  command=self._upload_image).pack(side="left")

        self.image_path_label = tk.Label(controls, text="No image selected",
                                         font=FONT_SMALL, fg=TEXT_SECONDARY, bg=BG_CARD)
        self.image_path_label.pack(side="right", padx=5)

    def _setup_right_panel(self, parent):
        # Prediction card
        pred_card = tk.Frame(parent, bg=BG_CARD2, relief="solid", bd=1)
        pred_card.pack(fill="x", padx=15, pady=(15, 10))

        tk.Label(pred_card, text="PREDICTION", font=FONT_SMALL,
                 fg=ACCENT, bg=BG_CARD2).pack(pady=(12, 5))

        self.pred_class_label = tk.Label(pred_card, text="—",
                                         font=("Segoe UI", 48, "bold"), fg=ACCENT, bg=BG_CARD2)
        self.pred_class_label.pack(pady=(0, 5))

        conf_frame = tk.Frame(pred_card, bg=BG_CARD2)
        conf_frame.pack(fill="x", padx=15, pady=(0, 5))

        tk.Label(conf_frame, text="Confidence:", font=FONT_SMALL,
                 fg=TEXT_SECONDARY, bg=BG_CARD2).pack(side="left")

        self.conf_label = tk.Label(conf_frame, text="0.0%",
                                   font=FONT_SMALL, fg=ACCENT_YELLOW, bg=BG_CARD2)
        self.conf_label.pack(side="right")

        self.conf_bar = ttk.Progressbar(pred_card, length=260, mode='determinate', maximum=100)
        self.conf_bar.pack(pady=(5, 12))

        # Reference card
        ref_card = tk.Frame(parent, bg=BG_CARD2, relief="solid", bd=1)
        ref_card.pack(fill="x", padx=15, pady=(0, 15))

        tk.Label(ref_card, text="Sign Reference", font=FONT_SMALL,
                 fg=ACCENT_YELLOW, bg=BG_CARD2).pack(pady=(12, 5))

        self.ref_label = tk.Label(ref_card, text="Upload an image or start\nwebcam to see reference",
                                  font=FONT_BODY, fg=TEXT_SECONDARY, bg=BG_CARD2,
                                  wraplength=280, justify="center")
        self.ref_label.pack(pady=(0, 12))

        # Class list
        tk.Label(parent, text="Classes", font=FONT_SMALL,
                 fg=TEXT_SECONDARY, bg=BG_CARD).pack(pady=(5, 3))

        canvas_frame = tk.Frame(parent, bg=BG_CARD)
        canvas_frame.pack(fill="both", expand=True, padx=15, pady=(0, 10))

        canvas = tk.Canvas(canvas_frame, bg=BG_CARD, highlightthickness=0)
        scrollbar = ttk.Scrollbar(canvas_frame, orient="vertical", command=canvas.yview)
        self.scroll_frame = tk.Frame(canvas, bg=BG_CARD)

        self.scroll_frame.bind("<Configure>",
                               lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def _update_status(self, msg, color="secondary"):
        colors = {"green": ACCENT_GREEN, "yellow": ACCENT_YELLOW, "red": ACCENT_RED,
                  "blue": ACCENT, "secondary": TEXT_SECONDARY}
        self.status_bar.config(text=msg, fg=colors.get(color, TEXT_SECONDARY))

    def _predict_image(self, image: Image.Image):
        if self.model is None:
            return "No Model", 0.0

        transform = ASLTransforms.get_val_transforms(224)
        input_tensor = transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            conf, pred = probs.max(1)

        class_name = self.idx_to_class.get(pred.item(), str(pred.item()))
        return class_name, conf.item()

    def _display_prediction(self, class_name: str, confidence: float, add_to_word=False):
        self.pred_class_label.config(text=class_name)
        self.conf_bar["value"] = confidence * 100
        self.conf_label.config(text=f"{confidence * 100:.1f}%")

        if confidence >= 0.90:
            self.conf_label.config(fg=ACCENT_GREEN)
        elif confidence >= 0.70:
            self.conf_label.config(fg=ACCENT_YELLOW)
        else:
            self.conf_label.config(fg=ACCENT_RED)

        description = ASL_REFERENCE.get(class_name, "No description")
        self.ref_label.config(text=f"{class_name}: {description}")

        if add_to_word and confidence >= 0.75 and class_name not in ('del', 'nothing'):
            if class_name == 'space':
                self.spelled_word += " "
            else:
                self.spelled_word += class_name
            self.word_label.config(text=self.spelled_word)

    def _toggle_webcam(self):
        if self.is_webcam_running:
            self._stop_webcam()
        else:
            self._start_webcam()

    def _start_webcam(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self._update_status("Cannot open webcam. Is it in use?", "red")
            return

        self.is_webcam_running = True
        self.webcam_btn.config(text="Stop Webcam", bg=ACCENT_RED, fg="white")
        self.spelled_word = ""
        self.word_label.config(text="")
        self.confidence_history = []
        self._update_status("Webcam running...", "green")

        self.webcam_thread = threading.Thread(target=self._webcam_loop, daemon=True)
        self.webcam_thread.start()

    def _stop_webcam(self):
        self.is_webcam_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.webcam_btn.config(text="Start Webcam", bg=ACCENT_GREEN, fg="white")
        self._update_status("Webcam stopped", "secondary")

    def _webcam_loop(self):
        frame_count = 0

        while self.is_webcam_running:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame_rgb.shape[:2]

            # Draw border
            cv2.rectangle(frame_rgb, (30, 30), (w - 30, h - 30), (88, 166, 255), 2)

            # Predict every 15 frames
            if frame_count % 15 == 0:
                pil_img = Image.fromarray(frame_rgb)
                class_name, conf = self._predict_image(pil_img)
                self._display_prediction(class_name, conf, add_to_word=True)

                # Draw on frame
                cv2.putText(frame_rgb, f"{class_name} {conf * 100:.0f}%",
                            (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (88, 166, 255), 3)

            # Resize for display
            display = cv2.resize(frame_rgb, (540, 360))
            imgtk = ImageTk.PhotoImage(Image.fromarray(display))

            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk, text="")

            frame_count += 1
            time.sleep(0.01)

        # Reset label
        try:
            self.video_label.configure(image="",
                                       text="\n  Click 'Start Webcam' or 'Upload Image'\n  to get started\n")
        except:
            pass

    def _upload_image(self):
        if self.is_webcam_running:
            self._stop_webcam()

        path = filedialog.askopenfilename(
            title="Select ASL Sign Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")]
        )
        if not path:
            return

        self.image_path_label.config(text=Path(path).name)
        self._update_status(f"Loading: {Path(path).name}", "blue")

        try:
            image = Image.open(path).convert('RGB')

            # Display image
            display = image.copy()
            display.thumbnail((540, 360))
            imgtk = ImageTk.PhotoImage(display)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk, text="")

            # Predict
            class_name, conf = self._predict_image(image)
            self._display_prediction(class_name, conf, add_to_word=False)
            self._update_status(f"Predicted: {class_name} ({conf * 100:.1f}%)", "green")

        except Exception as e:
            self._update_status(f"Error: {e}", "red")

    def _clear_word(self):
        self.spelled_word = ""
        self.word_label.config(text="")

    def _speak_word(self):
        if not self.spelled_word.strip():
            return
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.say(self.spelled_word.strip())
            engine.runAndWait()
        except ImportError:
            self._update_status("pip install pyttsx3 for speech", "yellow")
        except Exception:
            pass

    def on_close(self):
        self._stop_webcam()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = ASLClassifierGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()