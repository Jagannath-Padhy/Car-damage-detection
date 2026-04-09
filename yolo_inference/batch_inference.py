import os
import cv2
from ultralytics import YOLO

# =========================
# CONFIG
# =========================
MODEL_PATH = "models/trained.pt"
INPUT_DIR = "input_images"
OUTPUT_DIR = "output"

CONF = 0.5

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# LOAD MODEL
# =========================
model = YOLO(MODEL_PATH)

# =========================
# PROCESS
# =========================
for img_name in os.listdir(INPUT_DIR):

    if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    img_path = os.path.join(INPUT_DIR, img_name)
    image = cv2.imread(img_path)

    if image is None:
        continue

    # --- inference ---
    results = model(image, conf=CONF, verbose=False)[0]

    # --- annotated image ---
    annotated = results.plot()

    # --- area calculation ---
    if results.masks is not None:
        for i, mask in enumerate(results.masks.data):
            cls = int(results.boxes.cls[i])
            label = model.names[cls]

            mask_np = mask.cpu().numpy()
            area = (mask_np > 0.5).sum() / mask_np.size

            print(f"{img_name} | {label}: {area*100:.2f}%")

    # --- save ---
    out_path = os.path.join(OUTPUT_DIR, img_name)
    cv2.imwrite(out_path, annotated)

print("Done.")