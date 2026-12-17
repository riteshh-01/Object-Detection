import cv2

# Detection Thresholds
thres = 0.5       # Minimum confidence to detect (0.5 = 50%)
nms_thres = 0.4   # Non-Maximum Suppression threshold (removes duplicate boxes)

# Initialize Camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)   # Set 720p width
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)  # Set 720p height

# Load Class Names
className = []
classFile = "coco.names"
with open(classFile, 'rt') as f:
    className = f.read().rstrip("\n").split("\n")

# Load OpenCV DNN Model
configPath = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
weightPath = "frozen_inference_graph.pb"

net = cv2.dnn_DetectionModel(weightPath, configPath)
net.setInputSize(320, 320)
net.setInputScale(1.0 / 127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)

while True:
    success, img = cap.read()
    if not success:
        break

    # Added nmsThreshold parameter to remove duplicate boxes
    classIds, confs, bbox = net.detect(img, confThreshold=thres, nmsThreshold=nms_thres)

    if len(classIds) != 0:
        for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
            # Draw Bounding Box
            cv2.rectangle(img, box, color=(255, 182, 193), thickness=2)
            
            # Format Label with Confidence %
            label = f"{className[classId-1].upper()} {int(confidence * 100)}%"
            
            # Text background pill for readability
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img, (box[0], box[1] - 25), (box[0] + w, box[1]), (255, 182, 193), -1)
            
            # Put Text Label
            cv2.putText(img, label, (box[0], box[1] - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    cv2.imshow("Output - SSD MobileNet", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up resources
cap.release()
cv2.destroyAllWindows()