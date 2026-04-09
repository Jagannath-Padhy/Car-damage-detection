import cv2
from ultralytics import YOLO

model = YOLO("runs/car_damage_seg/weights/best.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.72, verbose=False)[0]

    # built-in plotting (VERY IMPORTANT)
    annotated = results.plot()

    # OPTIONAL: add area %
    if results.masks is not None:
        for i, mask in enumerate(results.masks.data):
            cls = int(results.boxes.cls[i])
            label = model.names[cls]

            mask_np = mask.cpu().numpy()
            area = (mask_np > 0.5).sum() / mask_np.size

            print(f"{label}: {area*100:.1f}%")

    cv2.imshow("YOLOv8 Segmentation", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()