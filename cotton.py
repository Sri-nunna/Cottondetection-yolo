from ultralytics import YOLO

# Load a model
model = YOLO("model_- 20 march 2025 10_29.pt")  # pretrained YOLO11n model

# Run batched inference on a list of images
results = model(["istockphoto-1436998199-612x612.jpg", "images (1).jpeg"])  # return a list of Results objects

# Process results list
for result in results:
    boxes = result.boxes  # Boxes object for bounding box outputs
    result.show()  # display to screen
    result.save(filename="result.jpg")  # save to disk
