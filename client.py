#!/usr/bin/env python3
import tkinter as tk
import cv2
import urllib.request
import numpy as np
import threading
import time
import json
import requests
from PIL import Image, ImageTk

class PiCarClient:
    def __init__(self, root, pi_ip, pi_port=8000):
        self.root = root
        self.pi_ip = pi_ip
        self.pi_port = pi_port
        self.server_url = f"http://{pi_ip}:{pi_port}"
        self.stream_url = f"{self.server_url}/stream.mjpg"
        self.control_url = f"{self.server_url}/control"
        
        self.setup_ui()
        self.setup_controls()
        
        # Start video stream in a separate thread
        self.stop_event = threading.Event()
        self.video_thread = threading.Thread(target=self.stream_video)
        self.video_thread.daemon = True
        self.video_thread.start()
        
        # Initial state
        self.active_keys = set()
        self.is_connected = False
        self.check_connection()

    def setup_ui(self):
        self.root.title("Raspberry Pi Car Control")
        self.root.geometry("800x600")
        
        # Main frame
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title_label = tk.Label(main_frame, text="Raspberry Pi Car Control", font=("Arial", 18))
        title_label.pack(pady=10)
        
        # Video frame
        self.video_frame = tk.Label(main_frame)
        self.video_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Control buttons frame
        control_frame = tk.Frame(main_frame)
        control_frame.pack(pady=10)
        
        # Button layout
        # Empty space for top-left
        tk.Label(control_frame, width=10).grid(row=0, column=0)
        # Forward button
        self.forward_btn = tk.Button(control_frame, text="Forward (W)", width=10, height=2)
        self.forward_btn.grid(row=0, column=1, padx=5, pady=5)
        # Empty space for top-right
        tk.Label(control_frame, width=10).grid(row=0, column=2)
        
        # Left button
        self.left_btn = tk.Button(control_frame, text="Left (A)", width=10, height=2)
        self.left_btn.grid(row=1, column=0, padx=5, pady=5)
        # Stop button
        self.stop_btn = tk.Button(control_frame, text="Stop (Space)", width=10, height=2)
        self.stop_btn.grid(row=1, column=1, padx=5, pady=5)
        # Right button
        self.right_btn = tk.Button(control_frame, text="Right (D)", width=10, height=2)
        self.right_btn.grid(row=1, column=2, padx=5, pady=5)
        
        # Empty space for bottom-left
        tk.Label(control_frame, width=10).grid(row=2, column=0)
        # Backward button
        self.backward_btn = tk.Button(control_frame, text="Backward (S)", width=10, height=2)
        self.backward_btn.grid(row=2, column=1, padx=5, pady=5)
        # Empty space for bottom-right
        tk.Label(control_frame, width=10).grid(row=2, column=2)
        
        # Speed slider
        speed_frame = tk.Frame(main_frame)
        speed_frame.pack(pady=5)
        
        speed_label = tk.Label(speed_frame, text="Speed:")
        speed_label.pack(side=tk.LEFT, padx=5)
        
        self.speed_var = tk.IntVar(value=50)
        self.speed_slider = tk.Scale(speed_frame, from_=0, to=100, orient=tk.HORIZONTAL, 
                                     length=300, variable=self.speed_var)
        self.speed_slider.pack(side=tk.LEFT, padx=5)
        
        self.speed_value_label = tk.Label(speed_frame, text="50%", width=5)
        self.speed_value_label.pack(side=tk.LEFT, padx=5)
        
        # Status frame
        status_frame = tk.Frame(main_frame)
        status_frame.pack(fill=tk.X, pady=10)
        
        self.status_label = tk.Label(status_frame, text="Status: Connecting...", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(fill=tk.X)
        
        # Connection frame
        conn_frame = tk.Frame(main_frame)
        conn_frame.pack(pady=5)
        
        tk.Label(conn_frame, text="Pi IP:").pack(side=tk.LEFT, padx=5)
        self.ip_entry = tk.Entry(conn_frame, width=15)
        self.ip_entry.insert(0, self.pi_ip)
        self.ip_entry.pack(side=tk.LEFT, padx=5)
        
        tk.Label(conn_frame, text="Port:").pack(side=tk.LEFT, padx=5)
        self.port_entry = tk.Entry(conn_frame, width=5)
        self.port_entry.insert(0, str(self.pi_port))
        self.port_entry.pack(side=tk.LEFT, padx=5)
        
        self.connect_btn = tk.Button(conn_frame, text="Connect", command=self.reconnect)
        self.connect_btn.pack(side=tk.LEFT, padx=10)

    def setup_controls(self):
        # Button click handlers
        self.forward_btn.config(command=lambda: self.send_command("forward"))
        self.backward_btn.config(command=lambda: self.send_command("backward"))
        self.left_btn.config(command=lambda: self.send_command("left"))
        self.right_btn.config(command=lambda: self.send_command("right"))
        self.stop_btn.config(command=lambda: self.send_command("stop"))
        
        # Speed slider handler
        self.speed_slider.config(command=self.update_speed)
        
        # Keyboard handlers
        self.root.bind("<KeyPress>", self.key_press)
        self.root.bind("<KeyRelease>", self.key_release)

    def update_speed(self, event=None):
        value = self.speed_var.get()
        self.speed_value_label.config(text=f"{value}%")
        self.send_command(f"speed:{value/100}")

    def key_press(self, event):
        key = event.keysym.lower()
        
        # Check if key is already being processed
        if key in self.active_keys:
            return
            
        self.active_keys.add(key)
        
        if key == "w":
            self.forward_btn.config(relief=tk.SUNKEN)
            self.send_command("forward")
        elif key == "s":
            self.backward_btn.config(relief=tk.SUNKEN)
            self.send_command("backward")
        elif key == "d":
            self.left_btn.config(relief=tk.SUNKEN)
            self.send_command("left")
        elif key == "a":
            self.right_btn.config(relief=tk.SUNKEN)
            self.send_command("right")
        elif key == "space":
            self.stop_btn.config(relief=tk.SUNKEN)
            self.send_command("stop")

    def key_release(self, event):
        key = event.keysym.lower()
        
        if key in self.active_keys:
            self.active_keys.remove(key)
        
        if key == "w":
            self.forward_btn.config(relief=tk.RAISED)
            self.send_command("stop")
        elif key == "s":
            self.backward_btn.config(relief=tk.RAISED)
            self.send_command("stop")
        elif key == "d":
            self.left_btn.config(relief=tk.RAISED)
            self.send_command("stop")
        elif key == "a":
            self.right_btn.config(relief=tk.RAISED)
            self.send_command("stop")
        elif key == "space":
            self.stop_btn.config(relief=tk.RAISED)

    def send_command(self, command):
        if not self.is_connected:
            self.status_label.config(text="Status: Not connected to Pi")
            return
            
        try:
            response = requests.post(
                self.control_url,
                json={"command": command},
                timeout=1
            )
            if response.status_code == 200:
                self.status_label.config(text=f"Status: Command sent - {command}")
            else:
                self.status_label.config(text=f"Status: Error sending command - {response.status_code}")
        except Exception as e:
            self.status_label.config(text=f"Status: Connection error - {str(e)}")
            self.is_connected = False

    def check_connection(self):
        try:
            response = requests.get(f"{self.server_url}/index.html", timeout=2)
            if response.status_code == 200:
                self.is_connected = True
                self.status_label.config(text="Status: Connected to Pi")
            else:
                self.is_connected = False
                self.status_label.config(text=f"Status: Failed to connect - {response.status_code}")
        except Exception as e:
            self.is_connected = False
            self.status_label.config(text=f"Status: Connection error - {str(e)}")
        
        # Schedule next check
        self.root.after(5000, self.check_connection)

    def reconnect(self):
        # Update IP and port
        self.pi_ip = self.ip_entry.get()
        try:
            self.pi_port = int(self.port_entry.get())
        except ValueError:
            self.status_label.config(text="Status: Invalid port number")
            return
            
        # Update URLs
        self.server_url = f"http://{self.pi_ip}:{self.pi_port}"
        self.stream_url = f"{self.server_url}/stream.mjpg"
        self.control_url = f"{self.server_url}/control"
        
        # Reset video stream
        self.stop_event.set()
        if self.video_thread.is_alive():
            self.video_thread.join(1.0)
        
        self.stop_event.clear()
        self.video_thread = threading.Thread(target=self.stream_video)
        self.video_thread.daemon = True
        self.video_thread.start()
        
        self.status_label.config(text="Status: Connecting...")
        self.check_connection()

    def stream_video(self):
        bytes_data = b''
        
        # Display a placeholder image
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        placeholder[:] = (70, 70, 70)  # Dark gray
        cv2.putText(placeholder, "Connecting to camera...", (150, 240), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        self.update_video_frame(placeholder)
        
        while not self.stop_event.is_set():
            try:
                stream = urllib.request.urlopen(self.stream_url, timeout=5)
                while not self.stop_event.is_set():
                    bytes_data += stream.read(1024)
                    frame_start = bytes_data.find(b'--FRAME\r\n')
                    if frame_start != -1:
                        frame_end = bytes_data.find(b'--FRAME\r\n', frame_start + 1)
                        if frame_end != -1:
                            jpeg_start = bytes_data.find(b'\r\n\r\n', frame_start) + 4
                            frame_data = bytes_data[jpeg_start:frame_end]
                            bytes_data = bytes_data[frame_end:]
                            
                            # Convert to image
                            try:
                                img_array = np.frombuffer(frame_data, dtype=np.uint8)
                                frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                                if frame is not None:
                                    self.update_video_frame(frame)
                            except Exception as e:
                                print(f"Error decoding image: {e}")
            except Exception as e:
                self.status_label.config(text=f"Status: Video stream error - {str(e)}")
                # Wait before retry
                time.sleep(2)
                
                # Show disconnected message
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                placeholder[:] = (70, 30, 30)  # Dark red
                cv2.putText(placeholder, "Video stream disconnected", (120, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                self.update_video_frame(placeholder)

    def update_video_frame(self, frame):
        # Convert from OpenCV BGR to RGB format
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        
        # Calculate new size to preserve aspect ratio
        width, height = img.size
        max_width = 760
        max_height = 400
        
        # Resize if needed
        if width > max_width or height > max_height:
            scale = min(max_width / width, max_height / height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            img = img.resize((new_width, new_height))
            
        # Convert to Tkinter format
        imgtk = ImageTk.PhotoImage(image=img)
        
        # Update label
        self.video_frame.config(image=imgtk)
        self.video_frame.image = imgtk  # Keep a reference to prevent garbage collection
    
    '''def update_video_frame(self, img):
        try:
            imgtk = ImageTk.PhotoImage(image=img)
            self.root.after(0, self.video_frame.config, {"image": imgtk})
            self.video_frame.imgtk = imgtk  # Keep a reference to avoid garbage collection
        except RuntimeError:
            print("Error updating video frame. GUI might be closed.")'''


    def cleanup(self):
        self.stop_event.set()
        if self.video_thread.is_alive():
            self.video_thread.join(1.0)

if __name__ == "__main__":
    # Get Pi IP from user
    default_ip = "192.168.157.67"  # Change this to your Pi's IP address
    #pi_ip = input(f"Enter Rasapberry Pi IP address (default: {default_ip}): ") or default_ip
    
    root = tk.Tk()
    app = PiCarClient(root, default_ip)
    
    def on_closing():
        app.cleanup()
        root.destroy()
        
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()