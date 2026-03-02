# Collage and YOLOv8 Dataset Generator
# Step-by-step script for creating collages and YOLOv8 annotations
# Requires: pip install rembg

import os
import random
import requests
import cv2
import pandas as pd
from io import BytesIO
from PIL import Image
import numpy as np
import shutil
from glob import glob
from sklearn.model_selection import train_test_split
from rembg import remove

# --- CONFIG ---
CSV_PATH = 'collage_dataset\image links brand mapping.csv'  # Adjust if needed
OUTPUT_DIR = 'collage_dataset/output'          # Collages and labels will be saved here
BRANDS = ['pedigree', 'henlo', 'chip chops', 'drools','royal canin','acana','kennel kitchen']
COLLAGE_SIZE = (375, 667)  # (width, height) - Mobile screenshot size
MIN_IMAGES = 10
MAX_IMAGES = 15

# Brand to class mapping (alphabetical)
ALL_BRANDS = []  # Will be filled after reading CSV
BRAND_TO_ID = {} # Will be filled after reading CSV

# Define main brands and mapping
MAIN_BRANDS = ['pedigree', 'henlo', 'chip chops', 'drools', 'doggos']
BRAND_TO_ID = {brand: i for i, brand in enumerate(MAIN_BRANDS)}

# --- 1. Read CSV and Prepare Image List ---
def read_csv(csv_path):
    df = pd.read_csv(csv_path, encoding='cp1252')
    df = df.dropna(subset=['Vendor', 'Image Src'])
    df['Vendor'] = df['Vendor'].str.strip().str.lower()
    return df

def get_brand_to_id(df):
    brands = sorted(df['Vendor'].unique())
    return {brand: i for i, brand in enumerate(brands)}

# --- 2. Download Images ---
def download_image(url):
    try:
        # print(f"Downloading image: {url}")
        response = requests.get(url, timeout=10)
        img = Image.open(BytesIO(response.content)).convert('RGB')
        return img
    except Exception as e:
        print(f'Failed to download {url}: {e}')
        return None

def download_all_images(df, download_dir):
    os.makedirs(download_dir, exist_ok=True)
    image_paths = []
    # Define main brands
    main_brands = ['pedigree', 'henlo', 'chip chops', 'drools', 'doggos']
    # Download exactly 20 images per main brand (or all available if less)
    for brand in main_brands:
        brand_df = df[df['Vendor'] == brand]
        if len(brand_df) > 0:
            sample_df = brand_df.sample(n=min(30, len(brand_df)), random_state=42)
            for idx, row in sample_df.iterrows():
                url = row['Image Src']
                img = download_image(url)
                if img is not None:
                    img_path = os.path.join(download_dir, f'{brand}_{idx}.jpg')
                    img.save(img_path)
                    image_paths.append({'path': img_path, 'brand': brand})
    # Download exactly 20 images from other brands for noise
    other_df = df[~df['Vendor'].isin(main_brands)]
    if len(other_df) > 0:
        noise_df = other_df.sample(n=min(100, len(other_df)), random_state=42)
        for idx, row in noise_df.iterrows():
            brand = row['Vendor']
            url = row['Image Src']
            img = download_image(url)
            if img is not None:
                img_path = os.path.join(download_dir, f'{brand}_{idx}.jpg')
                img.save(img_path)
                image_paths.append({'path': img_path, 'brand': brand})
    return image_paths

# --- 3. Generate Collages ---
def random_resize(img, min_size=100, max_size=400, collage_size=(375, 667)):
    w, h = img.size
    max_w, max_h = collage_size
    # Always clamp to collage size
    scale = min(max_w / w, max_h / h, 1.0)  # Never upscale, only downscale
    # Optionally, add some randomization but always fit
    scale = scale * random.uniform(0.7, 1.0)  # 70% to 100% of max possible
    new_w, new_h = max(int(w * scale), min_size), max(int(h * scale), min_size)
    new_w = min(new_w, max_w)
    new_h = min(new_h, max_h)
    return img.resize((new_w, new_h)), new_w, new_h

def place_image_on_collage(collage, img, used_boxes):
    if img.width > collage.shape[1] or img.height > collage.shape[0]:
        return None, None, None  # Image too big to fit
    max_attempts = 50
    for _ in range(max_attempts):
        x = random.randint(0, collage.shape[1] - img.width)
        y = random.randint(0, collage.shape[0] - img.height)
        new_box = (x, y, x + img.width, y + img.height)
        overlap = False
        for box in used_boxes:
            # Calculate intersection
            ix1 = max(new_box[0], box[0])
            iy1 = max(new_box[1], box[1])
            ix2 = min(new_box[2], box[2])
            iy2 = min(new_box[3], box[3])
            iw = max(0, ix2 - ix1)
            ih = max(0, iy2 - iy1)
            intersection = iw * ih
            allowed_overlap = 0.2 * (img.width * img.height)
            if intersection > allowed_overlap:
                overlap = True
                break
        if not overlap:
            return x, y, new_box
    return None, None, None

import cv2
import numpy as np
from PIL import Image

def remove_white_bg_outside_packshot(pil_img, threshold=240):
    # Convert PIL image to OpenCV format
    img = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    # Threshold: white pixels become 255, others 0
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return pil_img.convert("RGBA")
    # Find the largest contour (assume it's the product)
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    # Crop to bounding box
    cropped_img = img[y:y+h, x:x+w]
    # Create alpha channel: 255 inside the bounding box, 0 outside
    alpha = np.ones((h, w), dtype=np.uint8) * 255
    # Create a mask for the product only (inside the largest contour)
    mask_full = np.zeros_like(mask)
    cv2.drawContours(mask_full, [c], -1, 255, thickness=cv2.FILLED)
    alpha = mask_full[y:y+h, x:x+w]
    rgba = np.dstack([cropped_img, alpha])
    return Image.fromarray(rgba)

import random
from PIL import Image, ImageDraw
import numpy as np
import cv2
import os

def add_background_noise(collage, intensity=0.15, n_shapes=20):
    """Add random colored shapes and noise to the background."""
    h, w, _ = collage.shape
    for _ in range(n_shapes):
        shape_type = random.choice(['rect', 'circle'])
        color = tuple(np.random.randint(180, 255, size=3).tolist())
        alpha = random.uniform(0.05, intensity)
        overlay = np.zeros_like(collage, dtype=np.uint8)
        if shape_type == 'rect':
            x0 = random.randint(0, w-1)
            y0 = random.randint(0, h-1)
            x1 = random.randint(x0, min(w, x0+random.randint(20, w//2)))
            y1 = random.randint(y0, min(h, y0+random.randint(20, h//2)))
            cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
        else:
            cx = random.randint(0, w-1)
            cy = random.randint(0, h-1)
            r = random.randint(10, min(w, h)//4)
            cv2.circle(overlay, (cx, cy), r, color, -1)
        cv2.addWeighted(overlay, alpha, collage, 1, 0, dst=collage)
    # Add low-opacity Gaussian noise
    noise = np.random.normal(0, 10, collage.shape).astype(np.uint8)
    collage = cv2.addWeighted(collage, 1-intensity, noise, intensity, 0)
    return collage

VAL_BG_DIR = 'images for validation'
COLLAGE_SIZE = (375, 667)  # width, height

# Helper to get validation backgrounds
def get_validation_backgrounds():
    bgs = []
    for fname in os.listdir(VAL_BG_DIR):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            bgs.append(os.path.join(VAL_BG_DIR, fname))
    return bgs

# White background removal (preserves internal white)
def remove_white_bg_outside_packshot(pil_img, threshold=240):
    img = np.array(pil_img.convert("RGB"))
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return pil_img.convert("RGBA")
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    alpha = np.zeros(mask.shape, dtype=np.uint8)
    cv2.drawContours(alpha, [c], -1, 255, -1)
    rgba = np.dstack([img, alpha])
    cropped = rgba[y:y+h, x:x+w]
    return Image.fromarray(cropped)

# --- MODIFY COLLAGE GENERATION FUNCTION ONLY ---
def generate_collage(image_paths, brand_to_id, output_dir, idx, n_images=6):
    max_retries = 10
    base_w, base_h = COLLAGE_SIZE
    scale_factor = 1.0
    for attempt in range(max_retries):
        w = int(base_w * scale_factor)
        h = int(base_h * scale_factor)
        # Plain white background
        collage = np.ones((h, w, 3), dtype=np.uint8) * 255
        # Add noise to background
        collage = add_background_noise(collage, intensity=0.15, n_shapes=25)
        collage_mask = np.zeros((h, w), dtype=np.uint8)
        annots = []
        placed_boxes = []
        chosen = random.sample(image_paths, min(n_images, len(image_paths)))
        placed = 0
        # Only use random scatter layout
        for item in chosen:
            img_path = item['path'] if isinstance(item, dict) else item[0]
            brand = item['brand'] if isinstance(item, dict) else item[1]
            img = Image.open(img_path)
            img = remove_white_bg_outside_packshot(img)
            scale = random.uniform(0.5, 1.0)
            max_img_w = int(w * 0.5)
            max_img_h = int(h * 0.5)
            scale = min(scale, max_img_w / img.width, max_img_h / img.height)
            new_w = int(img.width * scale)
            new_h = int(img.height * scale)
            img = img.resize((new_w, new_h), Image.LANCZOS)
            img_arr = np.array(img)
            alpha = img_arr[..., 3] if img_arr.shape[-1] == 4 else np.ones((new_h, new_w), dtype=np.uint8) * 255
            for _ in range(50):
                x = random.randint(0, w - new_w)
                y = random.randint(0, h - new_h)
                region = collage_mask[y:y+new_h, x:x+new_w]
                overlap = np.sum((region > 0) & (alpha > 0)) / np.sum(alpha > 0)
                if overlap <= 0.2:
                    mask = (alpha > 0) & (region == 0)
                    for c in range(3):
                        collage[y:y+new_h, x:x+new_w, c][mask] = img_arr[..., c][mask]
                    collage_mask[y:y+new_h, x:x+new_w][alpha > 0] = 255
                    ys, xs = np.where(mask)
                    if len(xs) > 0 and len(ys) > 0:
                        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
                        bbox = [x + x0, y + y0, x + x1, y + y1]
                        annots.append((brand, bbox))
                        placed_boxes.append((x, y, new_w, new_h))
                        placed += 1
                    break
        if placed >= 6:
            break
        else:
            scale_factor *= 1.2
    collage_img = Image.fromarray(collage.astype(np.uint8))
    collage_path = os.path.join(output_dir, f'collage_{idx:03d}.jpg')
    collage_img.save(collage_path)
    # Also copy the image to the images/ directory for YOLO splitting
    images_dir = os.path.join(output_dir, 'images')
    os.makedirs(images_dir, exist_ok=True)
    shutil.copy(collage_path, os.path.join(images_dir, f'collage_{idx:03d}.jpg'))
    # Save YOLO annotation file (always create, even if empty)
    labels_dir = os.path.join(output_dir, 'labels')
    os.makedirs(labels_dir, exist_ok=True)
    label_path = os.path.join(labels_dir, f'collage_{idx:03d}.txt')
    with open(label_path, 'w') as f:
        for brand, bbox in annots:
            if brand not in brand_to_id:
                continue  # skip unknown brands
            class_id = brand_to_id[brand]
            x0, y0, x1, y1 = bbox
            # Convert to YOLO format (normalized)
            x_center = ((x0 + x1) / 2) / collage.shape[1]
            y_center = ((y0 + y1) / 2) / collage.shape[0]
            w_box = (x1 - x0) / collage.shape[1]
            h_box = (y1 - y0) / collage.shape[0]
            f.write(f'{class_id} {x_center:.6f} {y_center:.6f} {w_box:.6f} {h_box:.6f}\n')
    if os.path.getsize(label_path) == 0:
        print(f"WARNING: Label file {label_path} is empty! This should not happen.")
    return annots

# --- 4. Split Collages into Train/Val and Prepare YOLOv8 Structure ---
def prepare_yolov8_dataset(output_dir, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1):
    images_dir = os.path.join(output_dir, 'images')
    labels_dir = os.path.join(output_dir, 'labels')
    yolov8_images_train = os.path.join(output_dir, 'images', 'train')
    yolov8_images_val = os.path.join(output_dir, 'images', 'val')
    yolov8_images_test = os.path.join(output_dir, 'images', 'test')
    yolov8_labels_train = os.path.join(output_dir, 'labels', 'train')
    yolov8_labels_val = os.path.join(output_dir, 'labels', 'val')
    yolov8_labels_test = os.path.join(output_dir, 'labels', 'test')
    os.makedirs(yolov8_images_train, exist_ok=True)
    os.makedirs(yolov8_images_val, exist_ok=True)
    os.makedirs(yolov8_images_test, exist_ok=True)
    os.makedirs(yolov8_labels_train, exist_ok=True)
    os.makedirs(yolov8_labels_val, exist_ok=True)
    os.makedirs(yolov8_labels_test, exist_ok=True)
    # Match images and label files by index to ensure alignment
    image_files = sorted(glob(os.path.join(images_dir, 'collage_*.jpg')))
    label_files = [os.path.join(labels_dir, f'collage_{os.path.splitext(os.path.basename(img))[0].split("_")[1]}.txt') for img in image_files]
    # Now image_files and label_files are guaranteed to be the same length and order
    # Split into train, val, test
    train_imgs, temp_imgs, train_lbls, temp_lbls = train_test_split(
        image_files, label_files, train_size=train_ratio, random_state=42)
    val_size = val_ratio / (val_ratio + test_ratio)
    val_imgs, test_imgs, val_lbls, test_lbls = train_test_split(
        temp_imgs, temp_lbls, train_size=val_size, random_state=42)
    # Move/copy files
    for img, lbl in zip(train_imgs, train_lbls):
        shutil.copy(img, yolov8_images_train)
        shutil.copy(lbl, yolov8_labels_train)
    for img, lbl in zip(val_imgs, val_lbls):
        shutil.copy(img, yolov8_images_val)
        shutil.copy(lbl, yolov8_labels_val)
    for img, lbl in zip(test_imgs, test_lbls):
        shutil.copy(img, yolov8_images_test)
        shutil.copy(lbl, yolov8_labels_test)
    print(f"Train images: {len(train_imgs)}, Val images: {len(val_imgs)}, Test images: {len(test_imgs)}")

# --- 5. Generate data.yaml for YOLOv8 ---
def generate_data_yaml(output_dir, brand_to_id):
    yaml_path = os.path.join(output_dir, 'data.yaml')
    with open(yaml_path, 'w') as f:
        f.write(f"train: {os.path.abspath(os.path.join(output_dir, 'images', 'train'))}\n")
        f.write(f"val: {os.path.abspath(os.path.join(output_dir, 'images', 'val'))}\n")
        f.write(f"nc: {len(brand_to_id)}\n")
        f.write(f"names: {list(brand_to_id.keys())}\n")
    print(f"data.yaml generated at {yaml_path}")

# --- 6. Train YOLOv8 Model ---
def train_yolov8(output_dir):
    from ultralytics import YOLO
    yaml_path = os.path.join(output_dir, 'data.yaml')
    model = YOLO('yolov8s.pt')
    model.train(data=yaml_path, epochs=20, imgsz=640)
    model.save(os.path.join(output_dir, 'yolov8s_trained.pt'))
    print("Training complete. Model saved.")

# --- 7. Validate on Custom Images ---
def validate_on_images(model_path, validation_dir, output_dir):
    from ultralytics import YOLO
    import cv2
    import os
    model = YOLO(model_path)
    val_images_dir = validation_dir
    print("Validation images directory:", val_images_dir)
    print("Looking for images at:", os.path.abspath(val_images_dir))
    val_images = glob(os.path.join(val_images_dir, '*'))
    print("Found validation images:", val_images)
    results_dir = os.path.join(output_dir, 'validation_results')
    os.makedirs(results_dir, exist_ok=True)
    for img_path in val_images:
        print("Processing:", img_path)
        results = model(img_path)
        res_plotted = results[0].plot()
        out_path = os.path.join(results_dir, os.path.basename(img_path))
        print("Saving result to:", out_path)
        cv2.imwrite(out_path, res_plotted)
    print(f"Validation results saved to {results_dir}")

def evaluate_val_predictions(model, val_images_dir, val_labels_dir, brand_to_id):
    from ultralytics import YOLO
    import cv2
    import os
    import numpy as np
    model = YOLO(model)
    val_images = sorted(glob(os.path.join(val_images_dir, '*')))
    correct = 0
    total = 0
    for img_path in val_images:
        img_name = os.path.basename(img_path)
        label_path = os.path.join(val_labels_dir, img_name.replace('.jpg', '.txt'))
        if not os.path.exists(label_path):
            continue
        # Read ground truth classes
        with open(label_path) as f:
            gt_classes = set(int(line.split()[0]) for line in f if line.strip())
        results = model(img_path)
        pred_classes = set(int(box.cls[0]) for box in results[0].boxes)
        if gt_classes & pred_classes:
            correct += 1
        total += 1
    print(f"Validation set: {correct}/{total} images had at least one correct prediction.")

# --- MAIN ---
def main():
    df = read_csv(CSV_PATH)
    global ALL_BRANDS, BRAND_TO_ID
    ALL_BRANDS = sorted(df['Vendor'].unique())
    BRAND_TO_ID = get_brand_to_id(df)
    print('Brand to class mapping:', BRAND_TO_ID)
    image_paths = download_all_images(df, os.path.join(OUTPUT_DIR, 'downloaded'))
    print(f'Downloaded {len(image_paths)} images.')
    generate_collage(image_paths, BRAND_TO_ID, OUTPUT_DIR, n_collages=200)
    print('Collages and labels generated.')

if __name__ == '__main__':
    df = read_csv(CSV_PATH)
    image_paths = download_all_images(df, os.path.join(OUTPUT_DIR, 'downloaded'))
    print(f'Downloaded {len(image_paths)} images.')
    n_collages = 200
    for idx in range(n_collages):
        print(f'Generating collage {idx+1}/{n_collages}...')
        generate_collage(image_paths, BRAND_TO_ID, OUTPUT_DIR, idx)
    print('Collages and labels generated.')
    prepare_yolov8_dataset(OUTPUT_DIR, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1)
    generate_data_yaml(OUTPUT_DIR, BRAND_TO_ID)
    train_yolov8(OUTPUT_DIR)
    # Evaluate on val set
    val_images_dir = os.path.join(OUTPUT_DIR, 'images', 'val')
    val_labels_dir = os.path.join(OUTPUT_DIR, 'labels', 'val')
    evaluate_val_predictions(
        model=os.path.join(OUTPUT_DIR, 'yolov8s_trained.pt'),
        val_images_dir=val_images_dir,
        val_labels_dir=val_labels_dir,
        brand_to_id=BRAND_TO_ID
    )
    # Run on images for validation
    validate_on_images(
        model_path=os.path.join(OUTPUT_DIR, 'yolov8s_trained.pt'),
        validation_dir=r"C:\Users\nandi\Desktop\Supertails\Projects\Brand Identifier\images for validation",
        output_dir=OUTPUT_DIR
    )
