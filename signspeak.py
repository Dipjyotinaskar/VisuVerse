# signspeak.py
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import cv2
import numpy as np
import tkinter as tk
from tkinter import *
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import tensorflow as tf
import threading
import queue
import pyttsx3
import time
import datetime
import json

# =========================
# SIGN SPEAK APPLICATION
# =========================

class SignSpeakApp:

    def __init__(self, root):

        # -------------------------
        # WINDOW SETUP
        # -------------------------
        self.root = root
        self.root.title("SignSpeak - ASL Recognition")
        self.root.geometry("1300x750")

        # THEME (light/dark) - defined before UI build so widgets can use it
        self.themes = {
            "light": {
                "bg": "#f5f5f5", "panel": "#ffffff", "card": "#eeeeee",
                "fg": "#111111", "video_bg": "black"
            },
            "dark": {
                "bg": "#1e1e1e", "panel": "#2a2a2a", "card": "#333333",
                "fg": "#f0f0f0", "video_bg": "black"
            }
        }
        self.theme_name = "light"

        self.root.configure(bg=self.themes[self.theme_name]["bg"])

        # -------------------------
        # VARIABLES
        # -------------------------
        self.is_running = False
        self.is_speaking = False
        self.collect_mode = False

        self.prev_prediction = ""
        self.stable_count = 0
        self.cooldown = 0

        self.current_sequence = []

        self.frame_queue = queue.Queue(maxsize=5)
        self.current_roi = None  # kept for data-collection captures

        # FPS tracking
        self._fps_last_time = time.time()
        self._fps_frame_count = 0
        self.fps = 0.0

        # Confidence threshold is adjustable at runtime now
        self.confidence_threshold = tk.DoubleVar(value=0.70)

        # Detection history (letter, confidence, timestamp)
        self.history = []

        # ASL LABELS (loaded from label_map.json when available — see
        # load_labels() below. This used to be hardcoded here with
        # 'space' before 'del', but the training scripts assign indices
        # by alphabetically sorting folder names, which puts 'del'
        # before 'space' ('d' < 's'). That mismatch meant space/delete
        # predictions came out swapped. Reading the real mapping the
        # model was trained with removes the possibility of drift.
        self.labels = self.load_labels()

        # -------------------------
        # TEXT TO SPEECH  (made non-fatal: some Windows setups have no
        # registered voices and pyttsx3.init() throws SAPI errors)
        # -------------------------
        try:
            self.tts_engine = pyttsx3.init()
        except Exception as e:
            print("TTS init failed, speech disabled:", e)
            self.tts_engine = None

        # -------------------------
        # UI
        # -------------------------
        self.create_ui()
        self.bind_shortcuts()

        # -------------------------
        # LOAD MODEL
        # -------------------------
        self.load_model()

    # =====================================
    # UI CREATION
    # =====================================

    def create_ui(self):

        t = self.themes[self.theme_name]

        # LEFT SIDE VIDEO
        self.video_frame = Frame(self.root, bg=t["video_bg"])
        self.video_frame.pack(side=LEFT, fill=BOTH, expand=True, padx=10, pady=10)

        self.video_label = Label(self.video_frame, bg=t["video_bg"])
        self.video_label.pack(fill=BOTH, expand=True)

        # RIGHT PANEL (scrollable-ish fixed width panel)
        self.control_panel = Frame(self.root, bg=t["panel"], width=380)
        self.control_panel.pack(side=RIGHT, fill=Y, padx=10, pady=10)

        # TOP BAR: title + theme toggle
        top_bar = Frame(self.control_panel, bg=t["panel"])
        top_bar.pack(fill=X, pady=(15, 0), padx=10)

        title = Label(
            top_bar, text="SignSpeak", font=("Arial", 22, "bold"),
            bg=t["panel"], fg=t["fg"]
        )
        title.pack(side=LEFT)

        self.theme_button = Button(
            top_bar, text="🌙", font=("Arial", 12), bd=0,
            command=self.toggle_theme
        )
        self.theme_button.pack(side=RIGHT)

        subtitle = Label(
            self.control_panel, text="ASL Recognition System",
            font=("Arial", 11), bg=t["panel"], fg=t["fg"]
        )
        subtitle.pack(pady=(0, 15))

        # CURRENT SIGN
        self.sign_frame = Frame(self.control_panel, bg=t["card"], bd=2, relief="ridge")
        self.sign_frame.pack(fill=X, padx=10, pady=8)

        Label(
            self.sign_frame, text="Current Sign", font=("Arial", 13),
            bg=t["card"], fg=t["fg"]
        ).pack(pady=(8, 0))

        self.current_sign_label = Label(
            self.sign_frame, text="--", font=("Arial", 38, "bold"),
            bg=t["card"], fg=t["fg"]
        )
        self.current_sign_label.pack(pady=(0, 4))

        # NEW: confidence progress bar under the current sign
        self.confidence_bar = ttk.Progressbar(
            self.sign_frame, orient=HORIZONTAL, length=280,
            mode='determinate', maximum=100
        )
        self.confidence_bar.pack(pady=(0, 10))

        # NEW: FPS + confidence readout
        self.metrics_label = Label(
            self.sign_frame, text="FPS: -- | Confidence: --",
            font=("Arial", 10), bg=t["card"], fg=t["fg"]
        )
        self.metrics_label.pack(pady=(0, 8))

        # NEW: confidence threshold slider
        thresh_frame = Frame(self.control_panel, bg=t["panel"])
        thresh_frame.pack(fill=X, padx=10, pady=(0, 8))

        Label(
            thresh_frame, text="Detection Sensitivity (min confidence)",
            font=("Arial", 10), bg=t["panel"], fg=t["fg"]
        ).pack(anchor=W)

        self.thresh_slider = Scale(
            thresh_frame, from_=0.30, to=0.99, resolution=0.01,
            orient=HORIZONTAL, variable=self.confidence_threshold,
            bg=t["panel"], fg=t["fg"], highlightthickness=0
        )
        self.thresh_slider.pack(fill=X)

        # TEXT OUTPUT
        text_frame = Frame(self.control_panel, bg=t["card"], bd=2, relief="ridge")
        text_frame.pack(fill=X, padx=10, pady=8)

        Label(
            text_frame, text="Recognized Text", font=("Arial", 13),
            bg=t["card"], fg=t["fg"]
        ).pack(pady=5)

        self.text_display = Label(
            text_frame, text="", font=("Arial", 16), bg=t["card"], fg=t["fg"],
            wraplength=330, justify=LEFT
        )
        self.text_display.pack(padx=10, pady=10)

        # BUTTON GRID
        btn_frame = Frame(self.control_panel, bg=t["panel"])
        btn_frame.pack(fill=X, padx=10, pady=5)

        self.start_button = Button(
            btn_frame, text="Start Camera", font=("Arial", 12, "bold"),
            bg="#4CAF50", fg="white", command=self.toggle_camera
        )
        self.start_button.pack(fill=X, pady=4)

        # NEW: pick up a freshly (re)trained model without restarting the app
        self.reload_button = Button(
            btn_frame, text="🔄 Reload Model", font=("Arial", 11, "bold"),
            bg="#607D8B", fg="white", command=self.reload_model
        )
        self.reload_button.pack(fill=X, pady=4)

        row1 = Frame(btn_frame, bg=t["panel"])
        row1.pack(fill=X, pady=4)

        self.speak_button = Button(
            row1, text="Speak (Space)", font=("Arial", 11, "bold"),
            bg="#FF9800", fg="white", command=self.speak_text
        )
        self.speak_button.pack(side=LEFT, fill=X, expand=True, padx=(0, 4))

        self.clear_button = Button(
            row1, text="Clear (C)", font=("Arial", 11, "bold"),
            bg="#f44336", fg="white", command=self.clear_text
        )
        self.clear_button.pack(side=LEFT, fill=X, expand=True, padx=(4, 0))

        # NEW: save text to file
        self.save_button = Button(
            btn_frame, text="💾 Save Text to File", font=("Arial", 11, "bold"),
            bg="#2196F3", fg="white", command=self.save_text_to_file
        )
        self.save_button.pack(fill=X, pady=4)

        # NEW: dataset collection controls (useful since the fallback
        # model is untrained — this lets you gather training images
        # for each letter straight from the webcam feed)
        collect_frame = Frame(self.control_panel, bg=t["card"], bd=2, relief="ridge")
        collect_frame.pack(fill=X, padx=10, pady=8)

        Label(
            collect_frame, text="Training Data Collector", font=("Arial", 12, "bold"),
            bg=t["card"], fg=t["fg"]
        ).pack(pady=(8, 2))

        Label(
            collect_frame, text="Capture ROI snapshots to build a dataset",
            font=("Arial", 9), bg=t["card"], fg=t["fg"]
        ).pack(pady=(0, 6))

        collect_row = Frame(collect_frame, bg=t["card"])
        collect_row.pack(pady=(0, 10))

        Label(collect_row, text="Label:", bg=t["card"], fg=t["fg"]).pack(side=LEFT, padx=4)

        self.label_var = tk.StringVar(value=self.labels[0])
        self.label_dropdown = ttk.Combobox(
            collect_row, textvariable=self.label_var, values=self.labels,
            width=6, state="readonly"
        )
        self.label_dropdown.pack(side=LEFT, padx=4)

        self.capture_button = Button(
            collect_row, text="📸 Capture (S)", bg="#9C27B0", fg="white",
            command=self.capture_training_image
        )
        self.capture_button.pack(side=LEFT, padx=4)

        self.collect_count_label = Label(
            collect_frame, text="Captured this session: 0",
            font=("Arial", 9), bg=t["card"], fg=t["fg"]
        )
        self.collect_count_label.pack(pady=(0, 8))
        self.collect_count = 0

        # NEW: detection history log
        history_frame = Frame(self.control_panel, bg=t["card"], bd=2, relief="ridge")
        history_frame.pack(fill=BOTH, padx=10, pady=8, expand=True)

        Label(
            history_frame, text="Detection History", font=("Arial", 12, "bold"),
            bg=t["card"], fg=t["fg"]
        ).pack(pady=(8, 2))

        hist_inner = Frame(history_frame, bg=t["card"])
        hist_inner.pack(fill=BOTH, expand=True, padx=8, pady=(0, 8))

        hist_scroll = Scrollbar(hist_inner)
        hist_scroll.pack(side=RIGHT, fill=Y)

        self.history_listbox = Listbox(
            hist_inner, height=6, yscrollcommand=hist_scroll.set,
            font=("Consolas", 9)
        )
        self.history_listbox.pack(side=LEFT, fill=BOTH, expand=True)
        hist_scroll.config(command=self.history_listbox.yview)

        # STATUS BAR
        self.status_bar = Label(
            self.root, text="Ready", bd=1, relief=SUNKEN, anchor=W
        )
        self.status_bar.pack(side=BOTTOM, fill=X)

    # =====================================
    # KEYBOARD SHORTCUTS (new)
    # =====================================

    def bind_shortcuts(self):
        self.root.bind('<space>', lambda e: self.speak_text())
        self.root.bind('c', lambda e: self.clear_text())
        self.root.bind('C', lambda e: self.clear_text())
        self.root.bind('s', lambda e: self.capture_training_image())
        self.root.bind('S', lambda e: self.capture_training_image())

    # =====================================
    # THEME TOGGLE (new)
    # =====================================

    def toggle_theme(self):
        self.theme_name = "dark" if self.theme_name == "light" else "light"

        # simplest reliable way to re-theme a mixed tk widget tree:
        # rebuild the control panel & apply new root bg
        t = self.themes[self.theme_name]
        self.root.configure(bg=t["bg"])

        for widget in self.control_panel.winfo_children():
            widget.destroy()
        self.control_panel.destroy()

        # re-create just the control panel with new theme
        old_video_frame = self.video_frame
        self.create_ui()
        # remove the duplicate video frame created by create_ui,
        # keep the original so the running camera feed isn't interrupted
        self.video_frame.destroy()
        self.video_label.destroy()
        self.video_frame = old_video_frame
        self.video_label = old_video_frame.winfo_children()[0] if old_video_frame.winfo_children() else Label(old_video_frame, bg=t["video_bg"])

    # =====================================
    # LABEL LOADING (new)
    # =====================================

    def load_labels(self):
        """Loads label order from label_map.json, written by the
        training scripts as {"0": "A", "1": "B", ..., "27": "space"}.
        Falls back to the alphabetically-sorted default (what
        sorted(os.listdir(...)) actually produces) if the file isn't
        there yet — e.g. before you've ever trained a model."""

        label_map_path = "label_map.json"

        default_labels = [
            'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H',
            'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P',
            'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X',
            'Y', 'Z', 'del', 'space'  # alphabetical: 'del' < 'space'
        ]

        if os.path.exists(label_map_path):
            try:
                with open(label_map_path, 'r') as f:
                    mapping = json.load(f)

                ordered = [mapping[str(i)] for i in range(len(mapping))]
                print(f"Loaded {len(ordered)} labels from label_map.json: {ordered}")
                return ordered

            except Exception as e:
                print(f"Could not read label_map.json ({e}), using default label order")

        print("No label_map.json found yet, using default alphabetical label order")
        return default_labels

    # =====================================
    # TRAINING METADATA CHECK (new)
    # =====================================

    def check_training_meta(self):
        """Purely informational: if training_meta.json exists (written
        by model_trainer.py) and its recorded TensorFlow version doesn't
        match what's currently running, warn early instead of only
        surfacing a cryptic deserialization error after the fact."""

        meta_path = "training_meta.json"

        if not os.path.exists(meta_path):
            return

        try:
            with open(meta_path, 'r') as f:
                meta = json.load(f)

            trained_tf = meta.get("tensorflow_version")
            current_tf = tf.__version__

            if trained_tf and trained_tf != current_tf:
                print(
                    f"NOTE: model was trained with TensorFlow {trained_tf}, "
                    f"this environment is running {current_tf}. "
                    f"If loading fails below, this version difference is likely why."
                )

        except Exception:
            pass  # informational only, never worth crashing over

    # =====================================
    # MODEL LOADING
    # =====================================

    def load_model(self):

        self.check_training_meta()

        # NEW: prefer the modern .keras format, fall back to legacy .h5
        # for anyone with an older trained file lying around
        candidates = ["asl_model.keras", "asl_model.h5"]
        model_path = next((p for p in candidates if os.path.exists(p)), None)

        if model_path is None:
            print(f"No model file found (looked for: {', '.join(candidates)})")
            self.model = self.create_model()
            self.update_status(
                "No trained model found — running untrained. "
                "Use the Training Data Collector to gather images, then train separately."
            )
            return

        try:

            print(f"Loading model from: {os.path.abspath(model_path)}")

            self.model = tf.keras.models.load_model(model_path)

            # CHECK OUTPUT SHAPE
            output_shape = self.model.output_shape[-1]

            print("\nModel Output Shape:", output_shape)

            if output_shape != len(self.labels):
                raise ValueError(
                    f"Incorrect model output shape.\n"
                    f"Expected: {len(self.labels)}\n"
                    f"Found: {output_shape}"
                )

            print("\nMODEL LOADED SUCCESSFULLY")
            self.model.summary()

            self.update_status(f"Model loaded successfully ({model_path})")

        except TypeError as e:

            # NEW: this specific exception type + wording is the
            # signature of a Keras-version skew (e.g. a model saved
            # under Keras 2's BatchNormalization, which serializes
            # renorm* kwargs Keras 3 no longer accepts). Worth a
            # distinct, actionable message instead of a generic catch.
            print("\n==============================")
            print("MODEL LOAD ERROR (likely Keras version mismatch)")
            print("==============================")
            print(e)

            if "renorm" in str(e) or "Unrecognized keyword arguments" in str(e):
                print(
                    "\nThis looks like a Keras-version skew: the model was saved under an "
                    "older Keras\nBatchNormalization implementation, which always serializes "
                    "extra 'renorm*' config\nkeys — Keras 3 no longer accepts them. Fix: run "
                    "fix_legacy_model.py on the old\nfile, or retrain with the current "
                    "model_trainer.py (it now saves in .keras format)."
                )
            print("==============================\n")

            self.model = self.create_model()
            self.update_status(
                "Model file is from an incompatible Keras version — running untrained. "
                "See console for the fix (fix_legacy_model.py or retrain)."
            )

        except Exception as e:

            print("\n==============================")
            print("MODEL LOAD ERROR")
            print("==============================")
            print(type(e).__name__)
            print(e)
            print("==============================\n")

            self.model = self.create_model()
            self.update_status(
                "No trained model found — running untrained. "
                "Use the Training Data Collector to gather images, then train separately."
            )

    # =====================================
    # RELOAD MODEL (new)
    # =====================================

    def reload_model(self):
        """Lets you retrain in another terminal and pick up the new
        model + labels without restarting the whole app."""
        self.update_status("Reloading model...")
        self.labels = self.load_labels()
        if hasattr(self, "label_dropdown"):
            self.label_dropdown['values'] = self.labels
        self.load_model()

    # =====================================
    # CREATE MODEL
    # =====================================

    def create_model(self):

        model = tf.keras.Sequential([

            tf.keras.Input(shape=(64, 64, 1)),

            tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D((2, 2)),

            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D((2, 2)),

            tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
            tf.keras.layers.MaxPooling2D((2, 2)),

            tf.keras.layers.Flatten(),

            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.5),

            tf.keras.layers.Dense(len(self.labels), activation='softmax')
        ])

        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        return model

    # =====================================
    # CAMERA CONTROL
    # =====================================

    def toggle_camera(self):

        if self.is_running:

            self.is_running = False

            self.start_button.config(text="Start Camera", bg="#4CAF50")
            self.update_status("Camera stopped")

        else:

            self.is_running = True

            self.start_button.config(text="Stop Camera", bg="#f44336")
            self.update_status("Camera started")

            threading.Thread(target=self.video_capture, daemon=True).start()
            threading.Thread(target=self.process_frames, daemon=True).start()

    # =====================================
    # VIDEO CAPTURE
    # =====================================

    def video_capture(self):

        cap = cv2.VideoCapture(0)

        try:
            if not cap.isOpened():
                self.update_status("Cannot open webcam")
                self.is_running = False
                return

            while self.is_running:

                ret, frame = cap.read()

                if not ret:
                    break

                frame = cv2.flip(frame, 1)

                # ROI BOX
                roi_size = 224

                x1 = int((frame.shape[1] - roi_size) / 2)
                y1 = int((frame.shape[0] - roi_size) / 2)

                x2 = x1 + roi_size
                y2 = y1 + roi_size

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                roi = frame[y1:y2, x1:x2]
                self.current_roi = roi.copy()

                if not self.frame_queue.full():
                    self.frame_queue.put((frame, roi))

                # NEW: FPS calculation
                self._fps_frame_count += 1
                now = time.time()
                elapsed = now - self._fps_last_time
                if elapsed >= 0.5:
                    self.fps = self._fps_frame_count / elapsed
                    self._fps_frame_count = 0
                    self._fps_last_time = now

                # NEW: overlay FPS on the frame itself
                cv2.putText(
                    frame, f"FPS: {self.fps:.1f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                )

                self.display_frame(frame)

                time.sleep(0.03)

        finally:
            cap.release()

    # =====================================
    # DISPLAY FRAME
    # =====================================

    def display_frame(self, frame):

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)

        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk)

    # =====================================
    # PREPROCESS
    # =====================================

    def preprocess_frame(self, roi):

        try:

            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)

            _, thresh = cv2.threshold(
                blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )

            resized = cv2.resize(thresh, (64, 64))
            normalized = resized / 255.0

            processed = np.expand_dims(
                np.expand_dims(normalized, axis=-1), axis=0
            )

            return processed

        except Exception as e:
            print("Preprocessing Error:", e)
            return None

    # =====================================
    # PROCESS FRAMES
    # =====================================

    def process_frames(self):

        while self.is_running:

            if not self.frame_queue.empty():

                frame, roi = self.frame_queue.get()

                processed = self.preprocess_frame(roi)

                if processed is not None:

                    try:

                        prediction = self.model.predict(processed, verbose=0)

                        predicted_class = int(np.argmax(prediction[0]))
                        confidence = float(prediction[0][predicted_class])

                        # NEW: uses the adjustable slider value instead of a fixed 0.70
                        if confidence > self.confidence_threshold.get():

                            sign = self.labels[predicted_class]

                            self.root.after(
                                0,
                                lambda s=sign, c=confidence: self.update_prediction(s, c)
                            )
                        else:
                            self.root.after(0, lambda c=confidence: self.update_confidence_only(c))

                    except Exception as e:
                        print("Prediction Error:", e)

            time.sleep(0.1)

    def update_confidence_only(self, confidence):
        """NEW: keep the confidence bar live even on low-confidence frames
        so the user gets feedback on how close they are to a detection."""
        self.confidence_bar['value'] = confidence * 100
        self.metrics_label.config(text=f"FPS: {self.fps:.1f} | Confidence: {confidence:.2f}")

    # =====================================
    # UPDATE PREDICTION
    # =====================================

    def update_prediction(self, sign, confidence):

        self.current_sign_label.config(text=sign)
        self.confidence_bar['value'] = confidence * 100
        self.metrics_label.config(text=f"FPS: {self.fps:.1f} | Confidence: {confidence:.2f}")

        # STABILIZATION
        if sign == self.prev_prediction:

            self.stable_count += 1

            if self.stable_count >= 10 and self.cooldown == 0:

                current_text = self.text_display.cget("text")

                if sign == "space":
                    current_text += " "
                elif sign == "del":
                    current_text = current_text[:-1]
                else:
                    current_text += sign

                self.text_display.config(text=current_text)

                # NEW: log every accepted detection with a timestamp
                self.log_history(sign, confidence)

                self.cooldown = 15
                self.stable_count = 0

        else:
            self.stable_count = 0

        self.prev_prediction = sign

        if self.cooldown > 0:
            self.cooldown -= 1

        self.update_status(f"Detected: {sign} | Confidence: {confidence:.2f}")

    # =====================================
    # NEW: HISTORY LOG
    # =====================================

    def log_history(self, sign, confidence):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        entry = f"[{ts}] {sign}  ({confidence:.2f})"
        self.history.append(entry)
        self.history_listbox.insert(END, entry)
        self.history_listbox.see(END)

    # =====================================
    # NEW: SAVE TEXT TO FILE
    # =====================================

    def save_text_to_file(self):
        text = self.text_display.cget("text")

        if text.strip() == "":
            self.update_status("Nothing to save — text is empty")
            return

        default_name = f"signspeak_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            initialfile=default_name,
            filetypes=[("Text files", "*.txt")]
        )

        if not path:
            return

        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            self.update_status(f"Saved to {path}")
        except Exception as e:
            self.update_status(f"Save failed: {e}")

    # =====================================
    # NEW: TRAINING DATA COLLECTOR
    # =====================================

    def capture_training_image(self):
        """Saves the current ROI (the same 224x224 crop fed to the model)
        into dataset/<label>/ so you can build a real training set from
        your own webcam instead of relying on a public dataset."""

        if self.current_roi is None:
            self.update_status("Start the camera before capturing")
            return

        label = self.label_var.get()
        out_dir = os.path.join("dataset", label)
        os.makedirs(out_dir, exist_ok=True)

        filename = os.path.join(
            out_dir, f"{label}_{int(time.time() * 1000)}.jpg"
        )

        try:
            cv2.imwrite(filename, self.current_roi)
            self.collect_count += 1
            self.collect_count_label.config(
                text=f"Captured this session: {self.collect_count}"
            )
            self.update_status(f"Saved training image: {filename}")
        except Exception as e:
            self.update_status(f"Capture failed: {e}")

    # =====================================
    # SPEAK TEXT
    # =====================================

    def speak_text(self):

        if self.is_speaking:
            return

        if self.tts_engine is None:
            self.update_status("Text-to-speech unavailable on this system")
            return

        text = self.text_display.cget("text")

        if text.strip() == "":
            self.update_status("No text to speak")
            return

        self.is_speaking = True

        threading.Thread(target=self.tts_thread, args=(text,), daemon=True).start()

    def tts_thread(self, text):

        try:
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
        except Exception as e:
            print("TTS Error:", e)

        self.is_speaking = False

    # =====================================
    # CLEAR TEXT
    # =====================================

    def clear_text(self):

        self.text_display.config(text="")
        self.current_sequence = []
        self.update_status("Text cleared")

    # =====================================
    # STATUS UPDATE
    # =====================================

    def update_status(self, message):
        self.status_bar.config(text=message)

    # =====================================
    # CLEAN SHUTDOWN (new)
    # =====================================

    def on_close(self):
        self.is_running = False
        time.sleep(0.1)  # give capture thread a moment to exit its loop
        self.root.destroy()

# =====================================
# MAIN
# =====================================

def main():

    print("Creating application window...")

    root = tk.Tk()

    app = SignSpeakApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)

    print("Application started successfully")

    root.mainloop()

# =====================================

if __name__ == "__main__":
    main()