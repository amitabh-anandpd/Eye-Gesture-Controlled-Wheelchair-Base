import cv2
from gaze_tracking import GazeTracking
import pyautogui as keyboard
import torch
from torchvision import transforms

#from client import PiCarClient
#root = tk.Toplevel()
#app = PiCarClient(root, "192.168.157.67")
model_path = "D:/AmritaProjects/DeepLearning/NewModel/trained_best_model.pth"
from  model2 import EyeGazeNet, trainedEyeGazeNet
model = trainedEyeGazeNet()
model.load_state_dict(torch.load(model_path))
transform = transforms.Compose([
    transforms.ToTensor(),  # Converts HWC ndarray in [0,255] to CHW tensor in [0.0,1.0]
    transforms.Resize((224, 224)),  # Resize to model input size if needed
    transforms.Normalize([0.5], [0.5])  # Optional: adjust based on how your model was trained
])

def press_key(new_key):
    keyboard.press(new_key)  # Release previous key
# Define actions
def on_blink():
    print("Blink action triggered")
    press_key("space")
def on_center():
    print("Centre action triggered")
    press_key("w")
def on_look_left():
    print("Looking left - action triggered")
    press_key("a")

def on_look_right():
    print("Looking right - action triggered")
    press_key("d")

gaze = GazeTracking()
webcam = cv2.VideoCapture(0)
classes = ["close", "center", "left", "right"]
while True:
    _, frame = webcam.read()
    gaze.refresh(frame)

    frame = gaze.annotated_frame()
    text = ""
    left = gaze.pupil_left_coords()
    if left:
        x_l = left[0]
        y_l = left[1]
    right = gaze.pupil_right_coords()
    if right:
        x_r = right[0]
        y_r = right[1]
    width = 30
    height = 20
    left_eye=None
    right_eye=None
    if left:
        cv2.rectangle(frame, (x_l - width, y_l - height), (x_l + width, y_l + height), (0, 255, 0), 2)
        left_eye = frame[(y_l - height):(y_l + height), (x_l - width):(x_l + width)]
    if right:
        cv2.rectangle(frame, (x_r - width, y_r - height), (x_r + width, y_r + height), (0, 255, 0), 2)
        right_eye = frame[(y_r - height):(y_r + height), (x_r - width):(x_r + width)]
    
    if left_eye is not None and right_eye is not None:
        try:
            left_eye_tensor = transform(left_eye).unsqueeze(0)  # Add batch dimension
            right_eye_tensor = transform(right_eye).unsqueeze(0)
            gaze_l = model(left_eye_tensor)
            gaze_r = model(right_eye_tensor)
            probs_l = torch.softmax(gaze_l, dim=1)
            probs_r = torch.softmax(gaze_r, dim=1)

        except Exception as e:
            print(e)
    print(f"Left eye probs: {probs_l.detach().numpy()}, Right eye probs: {probs_r.detach().numpy()}")
    # Blink detection
    if gaze.is_blinking():
        text = "Blinking"
        on_blink()

    # Gaze direction detection
    if gaze.is_right():
        text = "Looking right"
        on_look_right()
    elif gaze.is_left():
        text = "Looking left"
        on_look_left()
    elif gaze.is_center():
        on_center()
        text = "Looking center"

    # Display
    cv2.putText(frame, text, (90, 60), cv2.FONT_HERSHEY_DUPLEX, 1.6, (147, 58, 31), 2)
    cv2.putText(frame, "Left pupil:  " + str(gaze.pupil_left_coords()), (90, 130), cv2.FONT_HERSHEY_DUPLEX, 0.9, (147, 58, 31), 1)
    cv2.putText(frame, "Right pupil: " + str(gaze.pupil_right_coords()), (90, 165), cv2.FONT_HERSHEY_DUPLEX, 0.9, (147, 58, 31), 1)

    cv2.imshow("Demo", frame)

    if cv2.waitKey(1) == 27:
        break

webcam.release()
cv2.destroyAllWindows()
