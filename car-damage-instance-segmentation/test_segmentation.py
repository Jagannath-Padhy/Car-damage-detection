import os
import cv2
from ultralytics import YOLO

# =========================
# CONFIG
# =========================
MODEL_PATH = "runs/car_damage_seg/weights/best.pt"
INPUT_DIR = "input_images"
OUTPUT_DIR = "output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# LOAD MODEL
# =========================
model = YOLO(MODEL_PATH)

# =========================
# PROCESS IMAGES
# =========================
for img_name in os.listdir(INPUT_DIR):
    img_path = os.path.join(INPUT_DIR, img_name)

    # skip non-images
    if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    frame = cv2.imread(img_path)
    if frame is None:
        continue

    # inference
    results = model(frame, conf=0.5, verbose=False)[0]

    # annotated output
    annotated = results.plot()

    # =========================
    # AREA CALCULATION
    # =========================
    if results.masks is not None:
        for i, mask in enumerate(results.masks.data):
            cls = int(results.boxes.cls[i])
            label = model.names[cls]

            mask_np = mask.cpu().numpy()
            area = (mask_np > 0.5).sum() / mask_np.size

            print(f"{img_name} | {label}: {area*100:.2f}%")

    # =========================
    # SAVE OUTPUT
    # =========================
    out_path = os.path.join(OUTPUT_DIR, img_name)
    cv2.imwrite(out_path, annotated)

print("Done.")