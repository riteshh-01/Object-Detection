import cv2
from ultralytics import YOLO

# Load YOLOv8 Medium model (yolov8m.pt) for high accuracy
# Options: yolov8n.pt (fastest), yolov8s.pt (balanced), yolov8m.pt (high accuracy)
model = YOLO("yolov8m.pt") 

cap = cv2.VideoCapture(0)
# Set HD resolution for clearer input pixels
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # Run detection (conf=0.5 filters low-confidence predictions)
    results = model(frame, conf=0.5)[0]
    
    # Plot detections directly onto frame
    annotated_frame = results.plot()

    cv2.imshow("High Accuracy Detection (YOLOv8)", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()