#!/usr/bin/env python3
"""
Face Recognition Program
========================
A comprehensive face recognition system that can:
- Detect faces in images and video
- Store face data for recognition
- Real-time face detection using webcam
- Simple face recognition using OpenCV

Requirements:
- opencv-contrib-python
- numpy
- pillow (optional)

Author: Maro Face Recognition System
Date: May 30, 2025
"""

import cv2
import numpy as np
import os
import pickle
import json
import shutil
from datetime import datetime
from typing import List, Tuple, Dict
import argparse
import sys
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox, ttk, scrolledtext
import threading


# Make sure cv2 windows do not block Tkinter GUI
cv2.startWindowThread = lambda: None

class FaceRecognitionSystem:
    def __init__(self, encodings_file="face_data.pkl", config_file="config.json"):
        """Initialize the face recognition system."""
        self.encodings_file = encodings_file
        self.config_file = config_file
        self.known_faces = []  # Store face data with names
        self.known_names = []
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

        # IMPORTANT: opencv-contrib-python is required for cv2.face!
        if not hasattr(cv2, 'face'):
            raise ImportError("cv2.face module not found. Install opencv-contrib-python instead of opencv-python.")

        self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.is_trained = False

        # Load existing data and configuration
        self.load_face_data()
        self.load_config()

    def load_config(self):
        """Load configuration settings."""
        default_config = {
            "scale_factor": 1.1,
            "min_neighbors": 5,
            "min_size": [30, 30],
            "confidence_threshold": 100
        }

        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    self.config = json.load(f)
            except Exception:
                self.config = default_config
        else:
            self.config = default_config
            self.save_config()

    def save_config(self):
        """Save configuration settings."""
        with open(self.config_file, 'w') as f:
            json.dump(self.config, f, indent=4)

    def load_face_data(self):
        """Load known face data from file."""
        if os.path.exists(self.encodings_file):
            try:
                with open(self.encodings_file, 'rb') as f:
                    data = pickle.load(f)
                    self.known_faces = data.get('faces', [])
                    self.known_names = data.get('names', [])
                print(f"Loaded {len(self.known_names)} known faces")
                if self.known_faces:
                    self.train_recognizer()
            except Exception as e:
                print(f"Error loading face data: {e}")
                self.known_faces = []
                self.known_names = []

    def save_face_data(self):
        """Save known face data to file."""
        try:
            data = {
                'faces': self.known_faces,
                'names': self.known_names
            }
            with open(self.encodings_file, 'wb') as f:
                pickle.dump(data, f)
            print(f"Saved {len(self.known_names)} face encodings")
            self.train_recognizer()
        except Exception as e:
            print(f"Error saving face data: {e}")

    def train_recognizer(self):
        """Train the face recognizer with known faces."""
        if len(self.known_faces) > 0:
            try:
                faces = []
                labels = []
                for i, face_data in enumerate(self.known_faces):
                    faces.extend(face_data)
                    labels.extend([i] * len(face_data))
                if faces:
                    self.face_recognizer.train(faces, np.array(labels))
                    self.is_trained = True
                    print("Face recognizer trained successfully")
            except Exception as e:
                print(f"Error training recognizer: {e}")
                self.is_trained = False

    def detect_faces(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detect faces in an image."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.config['scale_factor'],
            minNeighbors=self.config['min_neighbors'],
            minSize=tuple(self.config['min_size'])
        )
        return faces, gray

    def add_face_from_image(self, image_path: str, person_name: str) -> bool:
        """Add a new face to the known faces database from an image file."""
        try:
            image = cv2.imread(image_path)
            if image is None:
                print(f"Could not load image {image_path}")
                return False

            faces, gray = self.detect_faces(image)
            if len(faces) == 0:
                print(f"No face found in {image_path}")
                return False
            if len(faces) > 1:
                print(f"Multiple faces found in {image_path}. Using the largest one.")

            # Use the largest face
            face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = face

            face_img = gray[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (100, 100))

            if person_name in self.known_names:
                index = self.known_names.index(person_name)
                self.known_faces[index].append(face_img)
            else:
                self.known_faces.append([face_img])
                self.known_names.append(person_name)

            print(f"Added {person_name} to the database")
            self.save_face_data()
            return True
        except Exception as e:
            print(f"Error adding face from {image_path}: {e}")
            return False

    def add_face_from_webcam(self, person_name: str) -> bool:
        """Add a new face to the database using webcam capture."""
        video_capture = cv2.VideoCapture(0)

        if not video_capture.isOpened():
            print("Error: Could not open webcam")
            return False

        print(f"Position your face in the camera and press SPACE to capture for {person_name}")
        print("Press ESC to cancel")

        while True:
            ret, frame = video_capture.read()
            if not ret:
                break

            faces, gray = self.detect_faces(frame)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

            cv2.putText(frame, f"Capturing for: {person_name}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, "Press SPACE to capture, ESC to cancel", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow('Add New Face', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == 32:  # SPACE
                if len(faces) == 0:
                    print("No face detected. Please try again.")
                    continue
                if len(faces) > 1:
                    print("Multiple faces detected. Please ensure only one face is visible.")
                    continue

                x, y, w, h = faces[0]
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (100, 100))

                if person_name in self.known_names:
                    index = self.known_names.index(person_name)
                    self.known_faces[index].append(face_img)
                else:
                    self.known_faces.append([face_img])
                    self.known_names.append(person_name)

                print(f"Successfully added {person_name} to the database!")
                self.save_face_data()
                video_capture.release()
                cv2.destroyAllWindows()
                return True

        video_capture.release()
        cv2.destroyAllWindows()
        return False

    def recognize_faces_in_image(self, image_path: str, show_image: bool = True) -> List[Dict]:
        """Recognize faces in a single image."""
        try:
            image = cv2.imread(image_path)
            if image is None:
                print(f"Could not load image {image_path}")
                return []

            faces, gray = self.detect_faces(image)
            results = []

            for (x, y, w, h) in faces:
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (100, 100))

                name = "Unknown"
                confidence = 0.0

                if self.is_trained:
                    label, conf = self.face_recognizer.predict(face_img)
                    if conf < self.config['confidence_threshold']:
                        name = self.known_names[label]
                        confidence = (self.config['confidence_threshold'] - conf) / self.config['confidence_threshold']

                results.append({
                    'name': name,
                    'confidence': confidence,
                    'location': (x, y, w, h)
                })

                if show_image:
                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                    cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)
                    label_text = f"{name} ({confidence:.2f})"
                    cv2.putText(image, label_text, (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

            if show_image and len(results) > 0:
                cv2.imshow('Face Recognition Results', image)
                cv2.waitKey(0)
                cv2.destroyAllWindows()

            return results

        except Exception as e:
            print(f"Error recognizing faces in {image_path}: {e}")
            return []

    def real_time_recognition(self):
        """Start real-time face recognition using webcam."""
        video_capture = cv2.VideoCapture(0)

        if not video_capture.isOpened():
            print("Error: Could not open webcam")
            return

        print("Starting real-time face recognition...")
        print("Press 'q' to quit, 's' to save current frame")

        while True:
            ret, frame = video_capture.read()
            if not ret:
                break

            faces, gray = self.detect_faces(frame)

            for (x, y, w, h) in faces:
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (100, 100))

                name = "Unknown"
                confidence = 0.0
                color = (0, 0, 255)

                if self.is_trained:
                    label, conf = self.face_recognizer.predict(face_img)
                    if conf < self.config['confidence_threshold']:
                        name = self.known_names[label]
                        confidence = (self.config['confidence_threshold'] - conf) / self.config['confidence_threshold']
                        color = (0, 255, 0)

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                label_text = f"{name} ({confidence:.2f})"
                cv2.putText(frame, label_text, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

            cv2.putText(frame, f"Known faces: {len(self.known_names)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "Press 'q' to quit, 's' to save frame", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.imshow('Real-time Face Recognition', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"capture_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Frame saved as {filename}")

        video_capture.release()
        cv2.destroyAllWindows()

    def list_known_faces(self):
        """List all known faces in the database."""
        if len(self.known_names) == 0:
            print("No known faces in the database.")
        else:
            print(f"\nKnown faces ({len(self.known_names)}):")
            for i, name in enumerate(self.known_names, 1):
                print(f"{i}. {name}")

    def remove_face(self, name: str) -> bool:
        """Remove a face from the database."""
        try:
            if name in self.known_names:
                index = self.known_names.index(name)
                self.known_names.pop(index)
                self.known_faces.pop(index)
                self.save_face_data()
                print(f"Removed {name} from the database")
                return True
            else:
                print(f"{name} not found in the database")
                return False
        except Exception as e:
            print(f"Error removing face: {e}")
            return False

def main():
    """Main function with command-line interface."""
    parser = argparse.ArgumentParser(description="Face Recognition System")
    parser.add_argument('--mode', choices=['realtime', 'image', 'add', 'list', 'remove'],
                       default='realtime', help='Operation mode')
    parser.add_argument('--image', help='Path to image file')
    parser.add_argument('--name', help='Person name for adding faces')
    parser.add_argument('--webcam', action='store_true', help='Use webcam for adding faces')

    args = parser.parse_args()

    # Initialize face recognition system
    fr_system = FaceRecognitionSystem()

    if args.mode == 'realtime':
        fr_system.real_time_recognition()

    elif args.mode == 'image':
        if not args.image:
            print("Please provide image path with --image")
            return
        if not os.path.exists(args.image):
            print(f"Image file {args.image} not found")
            return

        results = fr_system.recognize_faces_in_image(args.image)
        print(f"\nRecognition results for {args.image}:")
        for i, result in enumerate(results, 1):
            print(f"Face {i}: {result['name']} (confidence: {result['confidence']:.2f})")

    elif args.mode == 'add':
        if not args.name:
            print("Please provide person name with --name")
            return

        if args.webcam:
            fr_system.add_face_from_webcam(args.name)
        elif args.image:
            if not os.path.exists(args.image):
                print(f"Image file {args.image} not found")
                return
            fr_system.add_face_from_image(args.image, args.name)
        else:
            print("Please specify either --webcam or --image for adding faces")

    elif args.mode == 'list':
        fr_system.list_known_faces()

    elif args.mode == 'remove':
        if not args.name:
            print("Please provide person name with --name")
            return
        fr_system.remove_face(args.name)

def interactive_menu():
    """Interactive menu for the face recognition system."""
    fr_system = FaceRecognitionSystem()

    while True:
        print("\n" + "="*50)
        print("FACE RECOGNITION SYSTEM")
        print("="*50)
        print("1. Real-time face recognition")
        print("2. Recognize faces in image")
        print("3. Add face from image")
        print("4. Add face from webcam")
        print("5. List known faces")
        print("6. Remove face")
        print("7. Exit")
        print("-"*50)

        try:
            choice = input("Enter your choice (1-7): ").strip()
            if choice == '1':
                fr_system.real_time_recognition()
            elif choice == '2':
                image_path = input("Enter image path: ").strip()
                if os.path.exists(image_path):
                    results = fr_system.recognize_faces_in_image(image_path)
                    print(f"\nRecognition results:")
                    for i, result in enumerate(results, 1):
                        print(f"Face {i}: {result['name']} (confidence: {result['confidence']:.2f})")
                else:
                    print("Image file not found!")
            elif choice == '3':
                image_path = input("Enter image path: ").strip()
                person_name = input("Enter person name: ").strip()
                if os.path.exists(image_path) and person_name:
                    fr_system.add_face_from_image(image_path, person_name)
                else:
                    print("Invalid image path or name!")
            elif choice == '4':
                person_name = input("Enter person name: ").strip()
                if person_name:
                    fr_system.add_face_from_webcam(person_name)
                else:
                    print("Please enter a valid name!")
            elif choice == '5':
                fr_system.list_known_faces()
            elif choice == '6':
                fr_system.list_known_faces()
                person_name = input("Enter person name to remove: ").strip()
                if person_name:
                    fr_system.remove_face(person_name)
                else:
                    print("Please enter a valid name!")
            elif choice == '7':
                print("Goodbye!")
                break
            else:
                print("Invalid choice! Please enter a number between 1-7.")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

class FaceRecognitionGUI:
    def __init__(self, root):
        """Initialize the GUI."""
        self.root = root
        self.root.title("🎭 Face Recognition System - Maro")
        self.root.geometry("1200x800")
        self.root.resizable(True, True)
        
        # Set app icon if available
        try:
            self.root.iconbitmap('icon.ico')
        except:
            pass  # Icon file not found, continue without it
        
        # Set modern color scheme with gradient effects
        self.colors = {
            'primary': '#2E86AB',      # Ocean Blue
            'secondary': '#A23B72',    # Purple-Pink
            'success': '#F18F01',      # Vibrant Orange
            'warning': '#C73E1D',      # Deep Red
            'background': '#F5F7FA',   # Light Gray with blue tint
            'surface': '#FFFFFF',      # Pure White
            'text_primary': '#2C3E50', # Dark Blue-Gray
            'text_secondary': '#7F8C8D', # Medium Gray
            'accent': '#E74C3C',       # Bright Red
            'hover': '#3498DB',        # Light Blue for hover effects
            'card_shadow': '#E8EDF2'   # Light shadow color
        }
        
        # Configure root window with modern styling
        self.root.configure(bg=self.colors['background'])
        
        # Configure modern ttk style with animations
        self.setup_styles()
        
        # Initialize tooltip system
        self.tooltips = {}
        
        # Initialize the face recognition system
        self.fr_system = FaceRecognitionSystem()
        
        # Variables for real-time recognition
        self.recognition_running = False
        self.video_capture = None
        
        # Animation variables
        self.animation_frame = 0
        self.animate_status = True
        
        self.setup_ui()
        
        # Start status animation
        self.animate_status_indicators()
        
    def create_tooltip(self, widget, text):
        """Create a modern tooltip for a widget."""
        def on_enter(event):
            tooltip = tk.Toplevel()
            tooltip.wm_overrideredirect(True)
            tooltip.configure(bg='#2C3E50', relief='solid', bd=1)
            
            label = tk.Label(tooltip, text=text, 
                           bg='#2C3E50', fg='white',
                           font=('Arial', 9),
                           padx=8, pady=4)
            label.pack()
            
            # Position tooltip near cursor
            x = widget.winfo_rootx() + 25
            y = widget.winfo_rooty() + 25
            tooltip.geometry(f"+{x}+{y}")
            
            self.tooltips[widget] = tooltip
            
        def on_leave(event):
            if widget in self.tooltips:
                self.tooltips[widget].destroy()
                del self.tooltips[widget]
                
        widget.bind("<Enter>", on_enter)
        widget.bind("<Leave>", on_leave)
        
    def animate_status_indicators(self):
        """Animate status indicators for better visual feedback."""
        if self.animate_status:
            self.animation_frame = (self.animation_frame + 1) % 60
            
            # Animate recognition status dot
            if hasattr(self, 'recognition_status') and self.recognition_running:
                opacity = 0.5 + 0.5 * abs(np.sin(self.animation_frame * 0.2))
                # Create pulsing effect by changing the bullet character
                if self.animation_frame % 30 < 15:
                    self.recognition_status.config(text="● Running")
                else:
                    self.recognition_status.config(text="◉ Running")
            
            # Schedule next animation frame
            self.root.after(100, self.animate_status_indicators)
            
    def create_modern_button(self, parent, text, command, style='Primary.TButton', tooltip=None):
        """Create a modern button with hover effects and tooltip."""
        button = ttk.Button(parent, text=text, command=command, style=style)
        
        # Add tooltip if provided
        if tooltip:
            self.create_tooltip(button, tooltip)
            
        # Add hover animations
        def on_enter(event):
            button.configure(cursor='hand2')
            
        def on_leave(event):
            button.configure(cursor='')
            
        button.bind("<Enter>", on_enter)
        button.bind("<Leave>", on_leave)
        
        return button

    def setup_styles(self):
        """Set up modern ttk styles with enhanced visual effects."""
        style = ttk.Style()
        
        # Set theme to a modern one
        try:
            style.theme_use('clam')  # Modern base theme
        except:
            pass
        
        # Configure notebook style with modern tabs
        style.configure('Modern.TNotebook', 
                       background=self.colors['background'],
                       borderwidth=0)
        style.configure('Modern.TNotebook.Tab', 
                       padding=[20, 12], 
                       background=self.colors['surface'],
                       foreground=self.colors['text_primary'],
                       focuscolor='none',
                       borderwidth=1,
                       relief='solid')
        style.map('Modern.TNotebook.Tab',
                 background=[('selected', self.colors['primary']),
                           ('active', self.colors['hover']),
                           ('!active', self.colors['surface'])],
                 foreground=[('selected', 'white'),
                           ('active', 'white'),
                           ('!active', self.colors['text_primary'])],
                 borderwidth=[('selected', 2)])
        
        # Configure frame styles with shadows
        style.configure('Title.TFrame', background=self.colors['background'])
        style.configure('Modern.TLabelframe', 
                       background=self.colors['surface'],
                       borderwidth=2,
                       relief='solid',
                       bordercolor=self.colors['card_shadow'])
        style.configure('Modern.TLabelframe.Label',
                       background=self.colors['surface'],
                       foreground=self.colors['primary'],
                       font=('Arial', 11, 'bold'))
        
        # Configure enhanced button styles with hover effects
        style.configure('Primary.TButton',
                       background=self.colors['primary'],
                       foreground='white',
                       font=('Arial', 10, 'bold'),
                       padding=[15, 8],
                       borderwidth=0,
                       relief='flat')
        style.map('Primary.TButton',
                 background=[('active', self.colors['hover']),
                           ('pressed', '#1F5F8B'),
                           ('disabled', '#BDC3C7')])
        
        style.configure('Success.TButton',
                       background=self.colors['success'],
                       foreground='white',
                       font=('Arial', 10, 'bold'),
                       padding=[15, 8],
                       borderwidth=0,
                       relief='flat')
        style.map('Success.TButton',
                 background=[('active', '#E67E22'),
                           ('pressed', '#D35400'),
                           ('disabled', '#BDC3C7')])
        
        style.configure('Warning.TButton',
                       background=self.colors['warning'],
                       foreground='white',
                       font=('Arial', 10, 'bold'),
                       padding=[15, 8],
                       borderwidth=0,
                       relief='flat')
        style.map('Warning.TButton',
                 background=[('active', '#A93226'),
                           ('pressed', '#922B21'),
                           ('disabled', '#BDC3C7')])
        
        # Configure modern progressbar
        style.configure('Modern.Horizontal.TProgressbar',
                       background=self.colors['primary'],
                       troughcolor=self.colors['card_shadow'],
                       borderwidth=0,
                       lightcolor=self.colors['primary'],
                       darkcolor=self.colors['primary'])
        
        # Configure enhanced label styles
        style.configure('Title.TLabel',
                       background=self.colors['background'],
                       foreground=self.colors['primary'],
                       font=('Arial', 24, 'bold'))
        style.configure('Subtitle.TLabel',
                       background=self.colors['background'],
                       foreground=self.colors['text_secondary'],
                       font=('Arial', 14, 'italic'))
        style.configure('Status.TLabel',
                       background=self.colors['surface'],
                       foreground=self.colors['text_primary'],
                       font=('Arial', 11))
        style.configure('Modern.TLabel',
                       background=self.colors['surface'],
                       foreground=self.colors['text_primary'],
                       font=('Arial', 10))
        
        # Configure modern entry and spinbox styles
        style.configure('Modern.TEntry',
                       fieldbackground='white',
                       borderwidth=2,
                       relief='solid',
                       bordercolor=self.colors['card_shadow'],
                       insertcolor=self.colors['primary'],
                       padding=[8, 6])
        style.map('Modern.TEntry',
                 bordercolor=[('focus', self.colors['primary'])])
        
        style.configure('Modern.TSpinbox',
                       fieldbackground='white',
                       borderwidth=2,
                       relief='solid',
                       bordercolor=self.colors['card_shadow'],
                       arrowcolor=self.colors['primary'],
                       padding=[8, 6])
        style.map('Modern.TSpinbox',
                 bordercolor=[('focus', self.colors['primary'])])

    def setup_ui(self):
        """Set up the user interface."""
        # Create main container with gradient-like effect
        main_container = tk.Frame(self.root, bg=self.colors['background'])
        main_container.pack(fill=tk.BOTH, expand=True)
        
        # Header section with modern design
        self.create_header(main_container)
        
        # Status section with cards
        self.create_status_section(main_container)
        
        # Main content with modern tabs
        self.create_main_content(main_container)
        
        # Update status periodically
        self.update_status()
        
    def create_header(self, parent):
        """Create modern header section."""
        header_frame = tk.Frame(parent, bg=self.colors['primary'], height=100)
        header_frame.pack(fill=tk.X, padx=0, pady=0)
        header_frame.pack_propagate(False)
        
        # Add gradient effect with multiple frames
        gradient_frame = tk.Frame(header_frame, bg=self.colors['secondary'], height=5)
        gradient_frame.pack(fill=tk.X, side=tk.BOTTOM)
        
        # Title container
        title_container = tk.Frame(header_frame, bg=self.colors['primary'])
        title_container.pack(expand=True, fill=tk.BOTH, padx=30, pady=20)
        
        # App icon and title
        title_frame = tk.Frame(title_container, bg=self.colors['primary'])
        title_frame.pack(expand=True)
        
        # Icon (using emoji for modern look)
        icon_label = tk.Label(title_frame, text="🎭", font=('Arial', 32), 
                             bg=self.colors['primary'], fg='white')
        icon_label.pack(side=tk.LEFT, padx=(0, 15))
        
        # Title text
        title_text_frame = tk.Frame(title_frame, bg=self.colors['primary'])
        title_text_frame.pack(side=tk.LEFT, fill=tk.Y)
        
        title_label = tk.Label(title_text_frame, text="Face Recognition System", 
                              font=('Arial', 28, 'bold'), bg=self.colors['primary'], fg='white')
        title_label.pack(anchor='w')
        
        subtitle_label = tk.Label(title_text_frame, text="Powered by Maro • Advanced AI Recognition", 
                                 font=('Arial', 12), bg=self.colors['primary'], fg='#E8F4FD')
        subtitle_label.pack(anchor='w')
        
    def create_status_section(self, parent):
        """Create modern status cards section."""
        status_container = tk.Frame(parent, bg=self.colors['background'])
        status_container.pack(fill=tk.X, padx=30, pady=20)
        
        # Status cards frame
        cards_frame = tk.Frame(status_container, bg=self.colors['background'])
        cards_frame.pack(fill=tk.X)
        
        # Known faces card
        self.create_status_card(cards_frame, "👥", "Known Faces", 
                               str(len(self.fr_system.known_names)), 
                               self.colors['primary'], 0)
        
        # Training status card
        training_text = "✅ Trained" if self.fr_system.is_trained else "❌ Not Trained"
        self.create_status_card(cards_frame, "🧠", "AI Model", 
                               training_text, 
                               self.colors['success'] if self.fr_system.is_trained else self.colors['warning'], 1)
        
        # System status card
        self.create_status_card(cards_frame, "⚡", "System Status", 
                               "Ready", self.colors['secondary'], 2)
        
    def create_status_card(self, parent, icon, title, value, color, column):
        """Create a modern status card."""
        card_frame = tk.Frame(parent, bg='white', relief='solid', bd=1)
        card_frame.grid(row=0, column=column, padx=10, sticky='ew')
        parent.grid_columnconfigure(column, weight=1)
        
        # Card header with color accent
        header = tk.Frame(card_frame, bg=color, height=5)
        header.pack(fill=tk.X)
        
        # Card content
        content = tk.Frame(card_frame, bg='white', padx=20, pady=15)
        content.pack(fill=tk.BOTH, expand=True)
        
        # Icon and title row
        icon_title_frame = tk.Frame(content, bg='white')
        icon_title_frame.pack(fill=tk.X)
        
        icon_label = tk.Label(icon_title_frame, text=icon, font=('Arial', 20), bg='white')
        icon_label.pack(side=tk.LEFT)
        
        title_label = tk.Label(icon_title_frame, text=title, font=('Arial', 12, 'bold'), 
                              bg='white', fg=self.colors['text_primary'])
        title_label.pack(side=tk.LEFT, padx=(10, 0))
        
        # Value
        if column == 0:  # Known faces card - store reference for updates
            self.status_value_label = tk.Label(content, text=value, font=('Arial', 18, 'bold'), 
                                              bg='white', fg=color)
            self.status_value_label.pack(anchor='w', pady=(5, 0))
        elif column == 1:  # Training status card - store reference for updates
            self.training_value_label = tk.Label(content, text=value, font=('Arial', 14, 'bold'), 
                                                 bg='white', fg=color)
            self.training_value_label.pack(anchor='w', pady=(5, 0))
        else:
            value_label = tk.Label(content, text=value, font=('Arial', 16, 'bold'), 
                                  bg='white', fg=color)
            value_label.pack(anchor='w', pady=(5, 0))
        
    def create_main_content(self, parent):
        """Create main content area with modern tabs."""
        content_frame = tk.Frame(parent, bg=self.colors['background'])
        content_frame.pack(fill=tk.BOTH, expand=True, padx=30, pady=(0, 30))
        
        # Modern notebook
        self.notebook = ttk.Notebook(content_frame, style='Modern.TNotebook')
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # Add tabs with icons
        self.create_recognition_tab()
        self.create_management_tab()
        self.create_settings_tab()
        self.create_log_tab()
        
    def create_recognition_tab(self):
        """Create the face recognition tab."""
        # Tab frame with modern styling
        recognition_frame = tk.Frame(self.notebook, bg=self.colors['surface'])
        self.notebook.add(recognition_frame, text="🔍 Recognition")
        
        # Scrollable frame for content
        canvas = tk.Canvas(recognition_frame, bg=self.colors['surface'])
        scrollbar = ttk.Scrollbar(recognition_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg=self.colors['surface'])
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True, padx=20, pady=20)
        scrollbar.pack(side="right", fill="y")
        
        # Real-time recognition section with enhanced design
        realtime_frame = ttk.LabelFrame(scrollable_frame, text="🎥 Real-time Recognition", 
                                       style='Modern.TLabelframe')
        realtime_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Add description text
        desc_frame = tk.Frame(realtime_frame, bg=self.colors['surface'])
        desc_frame.pack(fill=tk.X, padx=20, pady=(15, 5))
        
        desc_label = tk.Label(desc_frame, 
                             text="🚀 Start real-time face recognition using your webcam. The system will identify known faces in real-time.",
                             bg=self.colors['surface'], 
                             fg=self.colors['text_secondary'],
                             font=('Arial', 10),
                             wraplength=600,
                             justify='left')
        desc_label.pack(anchor='w')
        
        # Modern button layout with enhanced styling
        button_container = tk.Frame(realtime_frame, bg=self.colors['surface'])
        button_container.pack(fill=tk.X, padx=20, pady=20)
        
        # Create buttons with tooltips
        self.start_button = self.create_modern_button(
            button_container, 
            text="▶️ Start Recognition", 
            command=self.start_realtime_recognition,
            style='Primary.TButton',
            tooltip="Start real-time face recognition using webcam"
        )
        self.start_button.pack(side=tk.LEFT, padx=(0, 15))
        
        self.stop_button = self.create_modern_button(
            button_container, 
            text="⏹️ Stop Recognition", 
            command=self.stop_realtime_recognition, 
            style='Warning.TButton',
            tooltip="Stop real-time face recognition"
        )
        self.stop_button.pack(side=tk.LEFT, padx=(0, 15))
        self.stop_button.config(state=tk.DISABLED)
        
        # Status indicator with animated effect
        status_frame = tk.Frame(button_container, bg=self.colors['surface'])
        status_frame.pack(side=tk.RIGHT)
        
        status_icon = tk.Label(status_frame, text="📊", font=('Arial', 12), 
                              bg=self.colors['surface'])
        status_icon.pack(side=tk.LEFT, padx=(0, 5))
        
        self.recognition_status = tk.Label(status_frame, text="● Stopped", 
                                          font=('Arial', 11, 'bold'),
                                          fg=self.colors['warning'], 
                                          bg=self.colors['surface'])
        self.recognition_status.pack(side=tk.LEFT)
        
        # Add progress bar for visual feedback
        self.progress_frame = tk.Frame(realtime_frame, bg=self.colors['surface'])
        self.progress_frame.pack(fill=tk.X, padx=20, pady=(0, 15))
        
        self.progress_bar = ttk.Progressbar(self.progress_frame, 
                                           style='Modern.Horizontal.TProgressbar',
                                           mode='indeterminate')
        self.progress_bar.pack(fill=tk.X)
        self.progress_frame.pack_forget()  # Hide initially

        # Image recognition section
        image_frame = ttk.LabelFrame(scrollable_frame, text="🖼️ Image Recognition", 
                                    style='Modern.TLabelframe')
        image_frame.pack(fill=tk.X, pady=(0, 20))
        
        image_button_frame = tk.Frame(image_frame, bg=self.colors['surface'])
        image_button_frame.pack(fill=tk.X, padx=20, pady=20)
        
        ttk.Button(image_button_frame, text="📁 Select Image to Recognize", 
                  command=self.recognize_image, style='Success.TButton').pack()
        
        # Results display with modern styling
        results_frame = ttk.LabelFrame(scrollable_frame, text="📊 Recognition Results", 
                                      style='Modern.TLabelframe')
        results_frame.pack(fill=tk.BOTH, expand=True)
        
        results_container = tk.Frame(results_frame, bg=self.colors['surface'])
        results_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        self.results_text = scrolledtext.ScrolledText(results_container, height=12,
                                                     bg='white', fg=self.colors['text_primary'],
                                                     font=('Consolas', 11),
                                                     relief='solid', bd=1)
        self.results_text.pack(fill=tk.BOTH, expand=True)
        
    def create_management_tab(self):
        """Create the face management tab."""
        management_frame = tk.Frame(self.notebook, bg=self.colors['surface'])
        self.notebook.add(management_frame, text="👥 Management")
        
        # Main container with padding
        main_container = tk.Frame(management_frame, bg=self.colors['surface'])
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Add face section with modern card design
        add_card = tk.Frame(main_container, bg='white', relief='solid', bd=2)
        add_card.pack(fill=tk.X, pady=(0, 20))
        
        # Card header
        add_header = tk.Frame(add_card, bg=self.colors['success'], height=40)
        add_header.pack(fill=tk.X)
        add_header.pack_propagate(False)
        
        add_title = tk.Label(add_header, text="➕ Add New Face", 
                            font=('Arial', 14, 'bold'), 
                            bg=self.colors['success'], fg='white')
        add_title.pack(expand=True)
        
        # Card content
        add_content = tk.Frame(add_card, bg='white', padx=25, pady=20)
        add_content.pack(fill=tk.X)
        
        # Name entry with modern styling
        name_label = tk.Label(add_content, text="👤 Person Name:", 
                             font=('Arial', 12, 'bold'), 
                             bg='white', fg=self.colors['text_primary'])
        name_label.pack(anchor='w', pady=(0, 5))
        
        self.name_entry = ttk.Entry(add_content, font=('Arial', 12), 
                                   style='Modern.TEntry')
        self.name_entry.pack(fill=tk.X, pady=(0, 15))
        
        # Modern button layout
        button_frame = tk.Frame(add_content, bg='white')
        button_frame.pack(fill=tk.X)
        
        ttk.Button(button_frame, text="📷 Add from Webcam", 
                  command=self.add_face_webcam, style='Primary.TButton').pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(button_frame, text="🖼️ Add from Image", 
                  command=self.add_face_image, style='Success.TButton').pack(side=tk.LEFT)
        
        # Known faces section with modern card design
        faces_card = tk.Frame(main_container, bg='white', relief='solid', bd=2)
        faces_card.pack(fill=tk.BOTH, expand=True)
        
        # Card header
        faces_header = tk.Frame(faces_card, bg=self.colors['primary'], height=40)
        faces_header.pack(fill=tk.X)
        faces_header.pack_propagate(False)
        
        faces_title_frame = tk.Frame(faces_header, bg=self.colors['primary'])
        faces_title_frame.pack(expand=True, fill=tk.BOTH)
        
        faces_title = tk.Label(faces_title_frame, text="📋 Known Faces", 
                              font=('Arial', 14, 'bold'), 
                              bg=self.colors['primary'], fg='white')
        faces_title.pack(side=tk.LEFT, expand=True, anchor='w', padx=20)
        
        # Face count badge
        self.face_count_badge = tk.Label(faces_title_frame, text="0", 
                                        font=('Arial', 12, 'bold'),
                                        bg='white', fg=self.colors['primary'],
                                        width=3, height=1)
        self.face_count_badge.pack(side=tk.RIGHT, padx=20)
        
        # Card content
        faces_content = tk.Frame(faces_card, bg='white', padx=25, pady=20)
        faces_content.pack(fill=tk.BOTH, expand=True)
        
        # Modern listbox with custom styling
        list_container = tk.Frame(faces_content, bg='white')
        list_container.pack(fill=tk.BOTH, expand=True, pady=(0, 15))
        
        self.faces_listbox = tk.Listbox(list_container,
                                       font=('Arial', 11),
                                       bg='#FAFAFA',
                                       fg=self.colors['text_primary'],
                                       selectbackground=self.colors['primary'],
                                       selectforeground='white',
                                       relief='solid',
                                       bd=1,
                                       highlightthickness=0)
        
        list_scrollbar = ttk.Scrollbar(list_container, orient=tk.VERTICAL, 
                                      command=self.faces_listbox.yview)
        self.faces_listbox.configure(yscrollcommand=list_scrollbar.set)
        
        self.faces_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        list_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Remove button
        ttk.Button(faces_content, text="🗑️ Remove Selected Face", 
                  command=self.remove_selected_face, style='Warning.TButton').pack()
        
        self.update_faces_list()
        
    def create_settings_tab(self):
        """Create the settings tab."""
        settings_frame = tk.Frame(self.notebook, bg=self.colors['surface'])
        self.notebook.add(settings_frame, text="⚙️ Settings")
        
        # Main container with padding
        main_container = tk.Frame(settings_frame, bg=self.colors['surface'])
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Detection settings card
        detection_card = tk.Frame(main_container, bg='white', relief='solid', bd=2)
        detection_card.pack(fill=tk.X, pady=(0, 20))
        
        # Card header
        detection_header = tk.Frame(detection_card, bg=self.colors['secondary'], height=40)
        detection_header.pack(fill=tk.X)
        detection_header.pack_propagate(False)
        
        detection_title = tk.Label(detection_header, text="🎯 Detection Settings", 
                                  font=('Arial', 14, 'bold'), 
                                  bg=self.colors['secondary'], fg='white')
        detection_title.pack(expand=True)
        
        # Card content
        detection_content = tk.Frame(detection_card, bg='white', padx=25, pady=20)
        detection_content.pack(fill=tk.X)
        
        # Scale factor setting
        scale_container = tk.Frame(detection_content, bg='white')
        scale_container.pack(fill=tk.X, pady=(0, 15))
        
        scale_label = tk.Label(scale_container, text="📏 Scale Factor:", 
                              font=('Arial', 11, 'bold'), 
                              bg='white', fg=self.colors['text_primary'])
        scale_label.pack(side=tk.LEFT)
        
        self.scale_var = tk.DoubleVar(value=self.fr_system.config['scale_factor'])
        scale_spinbox = ttk.Spinbox(scale_container, from_=1.05, to=2.0, increment=0.05, 
                                   textvariable=self.scale_var, width=10, 
                                   style='Modern.TSpinbox')
        scale_spinbox.pack(side=tk.RIGHT)
        
        # Min neighbors setting
        neighbors_container = tk.Frame(detection_content, bg='white')
        neighbors_container.pack(fill=tk.X, pady=(0, 15))
        
        neighbors_label = tk.Label(neighbors_container, text="👥 Min Neighbors:", 
                                  font=('Arial', 11, 'bold'), 
                                  bg='white', fg=self.colors['text_primary'])
        neighbors_label.pack(side=tk.LEFT)
        
        self.neighbors_var = tk.IntVar(value=self.fr_system.config['min_neighbors'])
        neighbors_spinbox = ttk.Spinbox(neighbors_container, from_=1, to=10, 
                                       textvariable=self.neighbors_var, width=10,
                                       style='Modern.TSpinbox')
        neighbors_spinbox.pack(side=tk.RIGHT)
        
        # Confidence threshold setting
        confidence_container = tk.Frame(detection_content, bg='white')
        confidence_container.pack(fill=tk.X, pady=(0, 20))
        
        confidence_label = tk.Label(confidence_container, text="🎯 Confidence Threshold:", 
                                   font=('Arial', 11, 'bold'), 
                                   bg='white', fg=self.colors['text_primary'])
        confidence_label.pack(side=tk.LEFT)
        
        self.confidence_var = tk.IntVar(value=self.fr_system.config['confidence_threshold'])
        confidence_spinbox = ttk.Spinbox(confidence_container, from_=50, to=150, 
                                        textvariable=self.confidence_var, width=10,
                                        style='Modern.TSpinbox')
        confidence_spinbox.pack(side=tk.RIGHT)
        
        # Save settings button
        ttk.Button(detection_content, text="💾 Save Settings", 
                  command=self.save_settings, style='Success.TButton').pack()
        
        # Data management card
        data_card = tk.Frame(main_container, bg='white', relief='solid', bd=2)
        data_card.pack(fill=tk.X)
        
        # Card header
        data_header = tk.Frame(data_card, bg=self.colors['warning'], height=40)
        data_header.pack(fill=tk.X)
        data_header.pack_propagate(False)
        
        data_title = tk.Label(data_header, text="💾 Data Management", 
                             font=('Arial', 14, 'bold'), 
                             bg=self.colors['warning'], fg='white')
        data_title.pack(expand=True)
        
        # Card content
        data_content = tk.Frame(data_card, bg='white', padx=25, pady=20)
        data_content.pack(fill=tk.X)
        
        # Data management buttons in a grid
        button_grid = tk.Frame(data_content, bg='white')
        button_grid.pack(fill=tk.X)
        
        ttk.Button(button_grid, text="📤 Export Face Data", 
                  command=self.export_data, style='Primary.TButton').pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(button_grid, text="📥 Import Face Data", 
                  command=self.import_data, style='Success.TButton').pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(button_grid, text="🗑️ Clear All Data", 
                  command=self.clear_all_data, style='Warning.TButton').pack(side=tk.LEFT)
        
    def create_log_tab(self):
        """Create the log/output tab."""
        log_frame = tk.Frame(self.notebook, bg=self.colors['surface'])
        self.notebook.add(log_frame, text="📝 Log")
        
        # Main container with padding
        main_container = tk.Frame(log_frame, bg=self.colors['surface'])
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Log card
        log_card = tk.Frame(main_container, bg='white', relief='solid', bd=2)
        log_card.pack(fill=tk.BOTH, expand=True)
        
        # Card header
        log_header = tk.Frame(log_card, bg=self.colors['accent'], height=40)
        log_header.pack(fill=tk.X)
        log_header.pack_propagate(False)
        
        log_header_content = tk.Frame(log_header, bg=self.colors['accent'])
        log_header_content.pack(expand=True, fill=tk.BOTH)
        
        log_title = tk.Label(log_header_content, text="📜 System Log Output", 
                            font=('Arial', 14, 'bold'), 
                            bg=self.colors['accent'], fg='white')
        log_title.pack(side=tk.LEFT, expand=True, anchor='w', padx=20)
        
        # Clear button in header
        clear_btn = tk.Button(log_header_content, text="🗑️ Clear", 
                             command=lambda: self.log_text.delete(1.0, tk.END),
                             bg='white', fg=self.colors['accent'],
                             font=('Arial', 10, 'bold'),
                             relief='flat', bd=0,
                             padx=15, pady=5)
        clear_btn.pack(side=tk.RIGHT, padx=20)
        
        # Card content
        log_content = tk.Frame(log_card, bg='white', padx=20, pady=20)
        log_content.pack(fill=tk.BOTH, expand=True)
        
        # Modern log text area
        self.log_text = scrolledtext.ScrolledText(log_content, 
                                                 bg='#1E1E1E', fg='#FFFFFF',
                                                 font=('Consolas', 10),
                                                 relief='flat', bd=0,
                                                 insertbackground='white')
        self.log_text.pack(fill=tk.BOTH, expand=True)
          # Add some initial log messages
        self.log_message("Face Recognition System initialized")
        self.log_message("GUI loaded successfully")
        
    def log_message(self, message):
        """Add a message to the log with color coding."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Color coding based on message content
        if "Error" in message or "Failed" in message:
            color_tag = "error"
        elif "Success" in message or "added" in message or "Recognized" in message:
            color_tag = "success"
        elif "Started" in message or "Stopped" in message:
            color_tag = "info"
        else:
            color_tag = "normal"
        
        # Configure tags for colored text
        self.log_text.tag_configure("error", foreground="#FF4444")
        self.log_text.tag_configure("success", foreground="#44FF44")
        self.log_text.tag_configure("info", foreground="#44AAFF")
        self.log_text.tag_configure("normal", foreground="#FFFFFF")
        self.log_text.tag_configure("timestamp", foreground="#AAAAAA")
          # Insert timestamp and message
        self.log_text.insert(tk.END, f"[{timestamp}] ", "timestamp")
        self.log_text.insert(tk.END, f"{message}\n", color_tag)
        self.log_text.see(tk.END)
        
    def start_realtime_recognition(self):
        """Start real-time face recognition with enhanced visual feedback."""
        if not self.recognition_running:
            self.recognition_running = True
            self.start_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.NORMAL)
            self.recognition_status.config(text="● Running", fg=self.colors['success'])
            
            # Show and start progress bar animation
            self.progress_frame.pack(fill=tk.X, padx=20, pady=(0, 15))
            self.progress_bar.start(10)
            
            # Start recognition in a separate thread
            threading.Thread(target=self._realtime_recognition_worker, daemon=True).start()
            self.log_message("🚀 Started real-time face recognition")
            
    def stop_realtime_recognition(self):
        """Stop real-time face recognition with enhanced visual feedback."""
        self.recognition_running = False
        if self.video_capture:
            self.video_capture.release()
        cv2.destroyAllWindows()
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.recognition_status.config(text="● Stopped", fg=self.colors['warning'])
        
        # Hide progress bar
        self.progress_bar.stop()
        self.progress_frame.pack_forget()
        
        self.log_message("⏹️ Stopped real-time face recognition")
        
    def _realtime_recognition_worker(self):
        """Worker function for real-time recognition with enhanced feedback."""
        self.video_capture = cv2.VideoCapture(0)
        
        if not self.video_capture.isOpened():
            self.log_message("Error: Could not open webcam")
            self.root.after(0, self.stop_realtime_recognition)
            return
            
        recognition_count = 0
        
        while self.recognition_running:
            ret, frame = self.video_capture.read()
            if not ret:
                break
                
            faces, gray = self.fr_system.detect_faces(frame)
            
            for (x, y, w, h) in faces:
                face_img = gray[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (100, 100))
                
                name = "Unknown"
                confidence = 0.0
                color = (0, 0, 255)
                
                if self.fr_system.is_trained:
                    label, conf = self.fr_system.face_recognizer.predict(face_img)
                    if conf < self.fr_system.config['confidence_threshold']:
                        name = self.fr_system.known_names[label]
                        confidence = (self.fr_system.config['confidence_threshold'] - conf) / self.fr_system.config['confidence_threshold']
                        color = (0, 255, 0)
                        
                        # Log high-confidence recognitions
                        if confidence > 0.8:
                            recognition_count += 1
                            if recognition_count % 30 == 0:  # Log every 30 recognitions to avoid spam
                                self.root.after(0, lambda n=name, c=confidence: 
                                               self.log_message(f"Recognized: {n} (confidence: {c:.2f})"))
                
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                label_text = f"{name} ({confidence:.2f})"
                cv2.putText(frame, label_text, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            
            # Enhanced frame overlay
            cv2.putText(frame, f"Known faces: {len(self.fr_system.known_names)}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "Press 'q' to quit, 's' to save frame", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Add system status
            status_text = f"AI Model: {'Active' if self.fr_system.is_trained else 'Inactive'}"
            cv2.putText(frame, status_text, (10, frame.shape[0] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if self.fr_system.is_trained else (0, 0, 255), 1)
            
            cv2.imshow('Real-time Face Recognition - Maro', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or not self.recognition_running:
                break
            elif key == ord('s'):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"capture_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                self.root.after(0, lambda f=filename: self.log_message(f"Frame saved as {f}"))
        
        self.video_capture.release()
        cv2.destroyAllWindows()
        self.root.after(0, self.stop_realtime_recognition)
        
    def recognize_image(self):
        """Recognize faces in a selected image with enhanced feedback."""
        file_path = filedialog.askopenfilename(
            title="Select Image for Face Recognition",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif *.tiff")]
        )
        
        if file_path:
            self.log_message(f"Processing image: {os.path.basename(file_path)}")
            results = self.fr_system.recognize_faces_in_image(file_path, show_image=True)
            
            # Clear and update results display
            self.results_text.delete(1.0, tk.END)
            
            # Add header with styling
            header = f"🔍 RECOGNITION RESULTS FOR: {os.path.basename(file_path)}\n"
            header += "=" * 60 + "\n\n"
            self.results_text.insert(tk.END, header)
            
            if results:
                for i, result in enumerate(results, 1):
                    confidence_bar = "█" * int(result['confidence'] * 10) + "░" * (10 - int(result['confidence'] * 10))
                    result_text = f"👤 Face {i}: {result['name']}\n"
                    result_text += f"   📊 Confidence: {result['confidence']:.2%} [{confidence_bar}]\n"
                    result_text += f"   📍 Location: {result['location']}\n\n"
                    self.results_text.insert(tk.END, result_text)
                    
                    self.log_message(f"Found face {i}: {result['name']} ({result['confidence']:.2%})")
            else:
                no_faces_text = "❌ No faces detected in the image.\n\n"
                no_faces_text += "💡 Tips:\n"
                no_faces_text += "   • Ensure the image has clear, front-facing faces\n"
                no_faces_text += "   • Check lighting conditions\n"
                no_faces_text += "   • Try adjusting detection settings"
                self.results_text.insert(tk.END, no_faces_text)
                self.log_message("No faces detected in selected image")
                
    def add_face_webcam(self):
        """Add a face using webcam with enhanced user experience."""
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showerror("❌ Input Error", "Please enter a person name.")
            return
            
        # Show progress dialog
        progress = messagebox.askokcancel("📷 Webcam Capture", 
                                        f"Ready to capture face for '{name}'.\n\n"
                                        "Instructions:\n"
                                        "• Position face clearly in camera\n"
                                        "• Press SPACE to capture\n"
                                        "• Press ESC to cancel\n\n"
                                        "Click OK to continue.")
        if not progress:
            return
            
        self.log_message(f"Starting webcam capture for {name}")
        success = self.fr_system.add_face_from_webcam(name)
        
        if success:
            self.log_message(f"Successfully added {name} to database")
            messagebox.showinfo("✅ Success", f"Successfully added '{name}' to the database!")
            self.name_entry.delete(0, tk.END)
            self.update_faces_list()
            self.update_status()
        else:
            self.log_message(f"Failed to add {name} to database")
            messagebox.showerror("❌ Error", f"Failed to add '{name}' to the database.")
            
    def add_face_image(self):
        """Add a face from an image file with enhanced feedback."""
        name = self.name_entry.get().strip()
        if not name:
            messagebox.showerror("❌ Input Error", "Please enter a person name.")
            return
            
        file_path = filedialog.askopenfilename(
            title="Select Image with Face",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif *.tiff")]
        )
        
        if file_path:
            self.log_message(f"Adding {name} from image: {os.path.basename(file_path)}")
            success = self.fr_system.add_face_from_image(file_path, name)
            
            if success:
                self.log_message(f"Successfully added {name} to database")
                messagebox.showinfo("✅ Success", f"Successfully added '{name}' to the database!")
                self.name_entry.delete(0, tk.END)
                self.update_faces_list()
                self.update_status()
            else:
                self.log_message(f"Failed to add {name} to database")
                messagebox.showerror("❌ Error", f"Failed to add '{name}' to the database.\n\n"
                                   "Possible reasons:\n"
                                   "• No face detected in image\n"
                                   "• Image quality too low\n"
                                   "• Multiple faces detected")
                
    def remove_selected_face(self):
        """Remove the selected face from the database with confirmation."""
        selection = self.faces_listbox.curselection()
        if not selection:
            messagebox.showwarning("⚠️ No Selection", "Please select a face to remove.")
            return
            
        name = self.faces_listbox.get(selection[0])
        
        result = messagebox.askyesno("🗑️ Confirm Deletion", 
                                   f"Are you sure you want to remove '{name}' from the database?\n\n"
                                   "This action cannot be undone.")
        if result:
            success = self.fr_system.remove_face(name)
            if success:
                self.log_message(f"Removed {name} from database")
                messagebox.showinfo("✅ Success", f"Successfully removed '{name}'.")
                self.update_faces_list()
                self.update_status()
            else:
                self.log_message(f"Failed to remove {name}")
                messagebox.showerror("❌ Error", f"Failed to remove '{name}'.")
                
    def update_faces_list(self):
        """Update the known faces list with visual enhancements."""
        self.faces_listbox.delete(0, tk.END)
        for i, name in enumerate(self.fr_system.known_names, 1):
            display_name = f"{i:02d}. {name}"
            self.faces_listbox.insert(tk.END, display_name)
        
        # Update face count badge
        if hasattr(self, 'face_count_badge'):
            self.face_count_badge.config(text=str(len(self.fr_system.known_names)))
            
    def update_status(self):
        """Update the status display with visual indicators."""
        face_count = len(self.fr_system.known_names)
        training_status = self.fr_system.is_trained
        
        # Update status cards
        if hasattr(self, 'status_value_label'):
            self.status_value_label.config(text=str(face_count))
        
        if hasattr(self, 'training_value_label'):
            status_text = "✅ Trained" if training_status else "❌ Not Trained"
            status_color = self.colors['success'] if training_status else self.colors['warning']
            self.training_value_label.config(text=status_text, fg=status_color)
        
        # Schedule next update
        self.root.after(5000, self.update_status)
        
    def save_settings(self):
        """Save the current settings."""
        self.fr_system.config['scale_factor'] = self.scale_var.get()
        self.fr_system.config['min_neighbors'] = self.neighbors_var.get()
        self.fr_system.config['confidence_threshold'] = self.confidence_var.get()
        
        self.fr_system.save_config()
        self.log_message("Settings saved successfully")
        messagebox.showinfo("Success", "Settings saved successfully!")
        
    def export_data(self):
        """Export face data to a file."""
        file_path = filedialog.asksaveasfilename(
            title="Export Face Data",
            defaultextension=".pkl",
            filetypes=[("Pickle files", "*.pkl")]
        )
        
        if file_path:
            try:
                import shutil
                shutil.copy(self.fr_system.encodings_file, file_path)
                self.log_message(f"Face data exported to {file_path}")
                messagebox.showinfo("Success", "Face data exported successfully!")
            except Exception as e:
                self.log_message(f"Export failed: {e}")
                messagebox.showerror("Error", f"Export failed: {e}")
                
    def import_data(self):
        """Import face data from a file."""
        file_path = filedialog.askopenfilename(
            title="Import Face Data",
            filetypes=[("Pickle files", "*.pkl")]
        )
        
        if file_path:
            result = messagebox.askyesno("Confirm", 
                "This will replace all current face data. Are you sure?")
            if result:
                try:
                    import shutil
                    shutil.copy(file_path, self.fr_system.encodings_file)
                    self.fr_system.load_face_data()
                    self.update_faces_list()
                    self.update_status()
                    self.log_message(f"Face data imported from {file_path}")
                    messagebox.showinfo("Success", "Face data imported successfully!")
                except Exception as e:
                    self.log_message(f"Import failed: {e}")
                    messagebox.showerror("Error", f"Import failed: {e}")
                    
    def clear_all_data(self):
        """Clear all face data."""
        result = messagebox.askyesno("Confirm", 
            "This will permanently delete all face data. Are you sure?")
        if result:
            self.fr_system.known_faces = []
            self.fr_system.known_names = []
            self.fr_system.is_trained = False
            self.fr_system.save_face_data()
            self.update_faces_list()
            self.update_status()
            self.log_message("All face data cleared")
            messagebox.showinfo("Success", "All face data cleared!")
            
    def on_closing(self):
        """Handle window closing."""
        if self.recognition_running:
            self.stop_realtime_recognition()
        self.root.destroy()

def run_gui():
    """Run the GUI application."""
    root = tk.Tk()
    app = FaceRecognitionGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()

if __name__ == "__main__":
    # Check if command line arguments are provided
    if len(sys.argv) > 1:
        if sys.argv[1] == '--gui':
            run_gui()
        else:
            main()
    else:
        # Ask user for interface preference
        choice = input("Choose interface: (1) GUI (2) Console Menu  ").strip()
        if choice == '1':
            run_gui()
        elif choice == '2':
            interactive_menu()
        else:
            main()