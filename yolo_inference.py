from ultralytics import YOLO

# Load a pretrained YOLOv8x model
model = YOLO("yolov8x")

# Run inference on the input video
results = model.predict("input_videos/08fd33_4.mp4", save=True)

# Display the annotated results
print(results[0])
print('#############################################')

for box in results[0].boxes:
    print(box)