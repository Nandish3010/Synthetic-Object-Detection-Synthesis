# Brand Classification Pipeline with Parallel Processing
# Handles 160 brands with 10 brands per parallel process
# Uses CSV file for brand mapping instead of filename extraction

import pandas as pd
import requests
import os
import shutil
import random
import numpy as np
from PIL import Image
import cv2
from ultralytics import YOLO
import yaml
from sklearn.model_selection import train_test_split
import glob
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import json
import time
from io import BytesIO

# Configuration
BRANDS_PER_PROCESS = 10
TOTAL_BRANDS = 160
COLLAGE_SIZE = (375, 667)  # (width, height) - Mobile screenshot size
MIN_IMAGES = 6

# CSV file path
CSV_PATH = 'collage_dataset/image links brand mapping.csv'

def read_csv(csv_path):
    """Read the CSV file with brand mapping and image links."""
    try:
        df = pd.read_csv(csv_path, encoding='cp1252')
        df = df.dropna(subset=['Vendor', 'Image Src'])
        df['Vendor'] = df['Vendor'].str.strip().str.lower()
        print(f"Loaded {len(df)} rows from CSV")
        print(f"Unique brands found: {df['Vendor'].nunique()}")
        print(f"Brands: {sorted(df['Vendor'].unique())}")
        return df
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return None

def download_image(url):
    """Download an image from URL."""
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            img = Image.open(BytesIO(response.content)).convert('RGB')
            return img
        else:
            print(f'Failed to download {url}: HTTP {response.status_code}')
            return None
    except Exception as e:
        print(f'Failed to download {url}: {e}')
        return None

def download_images_from_csv(df, download_dir):
    """Download images from CSV links and organize by brand."""
    print("Downloading images from CSV links...")
    os.makedirs(download_dir, exist_ok=True)
    
    downloaded_images = []
    total_rows = len(df)
    
    for idx, row in df.iterrows():
        if idx % 10 == 0:  # Progress indicator
            print(f"Processing {idx+1}/{total_rows} images...")
        
        vendor = row['Vendor']
        image_src = row['Image Src']
        
        # Create brand subfolder
        brand_dir = os.path.join(download_dir, vendor)
        os.makedirs(brand_dir, exist_ok=True)
        
        # Download image
        img = download_image(image_src)
        if img is not None:
            # Generate unique filename
            filename = f"{vendor}_{idx:06d}.jpg"
            file_path = os.path.join(brand_dir, filename)
            img.save(file_path)
            
            downloaded_images.append({
                'path': file_path,
                'brand': vendor,
                'filename': filename,
                'original_url': image_src
            })
    
    print(f"Downloaded {len(downloaded_images)} images from CSV links")
    return downloaded_images

def remove_white_bg_outside_packshot(pil_img, threshold=240):
    """Remove white background outside the main product contour."""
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

def add_background_noise(collage, intensity=0.15, n_shapes=25):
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

def generate_collage_for_process(process_brands, process_id, output_dir, idx, brand_to_id, all_images):
    """Generate a collage for a process using images from the 10 assigned brands."""
    # Determine collage size (5-15 images)
    n_images = random.randint(5, 15)
    
    # Calculate brand distribution: 80% from target brands, 20% noise
    target_brands_count = int(n_images * 0.8)
    noise_count = n_images - target_brands_count
    
    # Randomly select which target brand this collage will be assigned to for training
    assigned_brand = random.choice(process_brands)
    
    # Get all images from the 10 target brands
    target_brand_images = []
    for brand in process_brands:
        brand_images = [img for img in all_images if img['brand'] == brand]
        target_brand_images.extend(brand_images)
    
    # Select images from target brands (randomly distributed among the 10 brands)
    if len(target_brand_images) >= target_brands_count:
        selected_target_images = random.sample(target_brand_images, target_brands_count)
    else:
        selected_target_images = target_brand_images
        print(f"Warning: Only {len(target_brand_images)} images available from target brands, using all")
    
    # Select noise images from non-target brands
    noise_images = []
    if noise_count > 0:
        non_target_images = [img for img in all_images if img['brand'] not in process_brands]
        if non_target_images:
            noise_images = random.sample(non_target_images, min(noise_count, len(non_target_images)))
    
    # Combine all images for this collage
    collage_images = selected_target_images + noise_images
    random.shuffle(collage_images)  # Randomize order
    
    print(f"Process {process_id} - Collage {idx} assigned to {assigned_brand}: {len(selected_target_images)} target + {len(noise_images)} noise = {len(collage_images)} total")
    
    # Generate collage with random scatter layout
    max_retries = 10
    base_w, base_h = COLLAGE_SIZE
    scale_factor = 1.0
    
    for attempt in range(max_retries):
        w = int(base_w * scale_factor)
        h = int(base_h * scale_factor)
        
        # Plain white background with noise
        collage = np.ones((h, w, 3), dtype=np.uint8) * 255
        collage = add_background_noise(collage, intensity=0.15, n_shapes=25)
        collage_mask = np.zeros((h, w), dtype=np.uint8)
        annots = []
        placed_boxes = []
        placed = 0
        
        # Random scatter layout for all images
        for item in collage_images:
            img_path = item['path']
            item_brand = item['brand']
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
                
                if overlap <= 0.2:  # Allow up to 20% overlap
                    mask = (alpha > 0) & (region == 0)
                    for c in range(3):
                        collage[y:y+new_h, x:x+new_w, c][mask] = img_arr[..., c][mask]
                    collage_mask[y:y+new_h, x:x+new_w][alpha > 0] = 255
                    
                    ys, xs = np.where(mask)
                    if len(xs) > 0 and len(ys) > 0:
                        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
                        bbox = [x + x0, y + y0, x + x1, y + y1]
                        annots.append((item_brand, bbox))
                        placed_boxes.append((x, y, new_w, new_h))
                        placed += 1
                    break
            
            if placed >= n_images:
                break
        
        if placed >= n_images:
            break
        else:
            scale_factor *= 1.2
    
    # Save final collage (NO annotations visible)
    collage_img = Image.fromarray(collage.astype(np.uint8))
    collage_path = os.path.join(output_dir, f'collage_{idx:03d}.jpg')
    collage_img.save(collage_path)
    
    # Save to assigned brand folder (this is the brand we're training for)
    brand_dir = os.path.join(output_dir, assigned_brand)
    collage_path_brand = os.path.join(brand_dir, 'images', f'collage_{idx:03d}.jpg')
    label_path_brand = os.path.join(brand_dir, 'labels', f'collage_{idx:03d}.txt')
    
    # Copy files to brand folder
    shutil.copy(collage_path, collage_path_brand)
    
    # Save YOLO annotation file for ALL brands in the collage
    with open(label_path_brand, 'w') as f:
        for brand_name, bbox in annots:
            if brand_name in brand_to_id:
                class_id = brand_to_id[brand_name]
                x0, y0, x1, y1 = bbox
                x_center = ((x0 + x1) / 2) / collage.shape[1]
                y_center = ((y0 + y1) / 2) / collage.shape[0]
                w_box = (x1 - x0) / collage.shape[1]
                h_box = (y1 - y0) / collage.shape[0]
                f.write(f'{class_id} {x_center:.6f} {y_center:.6f} {w_box:.6f} {h_box:.6f}\n')
    
    print(f"Process {process_id} - Collage {idx} for {assigned_brand}: {len(annots)} annotations saved")
    return annots

def process_brand_batch(brand_batch, process_id, base_output_dir, all_images, brand_to_id):
    """Process a batch of 10 brands in parallel, generating 250+ collages."""
    print(f"Process {process_id}: Starting processing for brands: {brand_batch}")
    
    # Create process-specific output directory
    process_output_dir = os.path.join(base_output_dir, f'process_{process_id}')
    os.makedirs(process_output_dir, exist_ok=True)
    
    # Create brand-specific subfolders for the 10 brands in this process
    for brand in brand_batch:
        brand_dir = os.path.join(process_output_dir, brand)
        os.makedirs(brand_dir, exist_ok=True)
        os.makedirs(os.path.join(brand_dir, 'images'), exist_ok=True)
        os.makedirs(os.path.join(brand_dir, 'labels'), exist_ok=True)
    
    # Count total available images from the 10 brands in this process
    total_available_images = 0
    for brand in brand_batch:
        brand_images = [img for img in all_images if img['brand'] == brand]
        total_available_images += len(brand_images)
        print(f"Process {process_id}: Brand {brand} has {len(brand_images)} images")
    
    print(f"Process {process_id}: Total images available from {len(brand_batch)} brands: {total_available_images}")
    
    # Generate 250+ collages using images from the 10 brands
    n_collages = max(250, total_available_images // 2)  # At least 250 collages
    print(f"Process {process_id}: Generating {n_collages} collages...")
    
    for idx in range(n_collages):
        if idx % 50 == 0:  # Progress indicator
            print(f"Process {process_id}: Generated {idx}/{n_collages} collages...")
        
        generate_collage_for_process(brand_batch, process_id, process_output_dir, idx, brand_to_id, all_images)
    
    print(f"Process {process_id}: Completed processing for brands: {brand_batch}")
    return process_output_dir

def main():
    """Main function to orchestrate the entire pipeline."""
    print("Starting Brand Classification Pipeline...")
    
    # Read CSV file
    print("Reading CSV file...")
    df = read_csv(CSV_PATH)
    if df is None:
        print("Failed to read CSV file. Exiting.")
        return
    
    # Create brand to ID mapping
    unique_brands = sorted(df['Vendor'].unique())
    brand_to_id = {brand: i for i, brand in enumerate(unique_brands)}
    print(f"Created brand mapping for {len(unique_brands)} brands")
    
    # Create local output directory
    OUTPUT_DIR = 'collage_dataset/output'
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Download images from CSV links
    print("Downloading images from CSV links...")
    downloaded_images = download_images_from_csv(df, os.path.join(OUTPUT_DIR, 'downloaded'))
    
    if not downloaded_images:
        print("No images downloaded. Exiting.")
        return
    
    # Split brands into batches for parallel processing
    brand_batches = []
    for i in range(0, len(unique_brands), BRANDS_PER_PROCESS):
        batch = unique_brands[i:i + BRANDS_PER_PROCESS]
        brand_batches.append(batch)
    
    print(f"Split {len(unique_brands)} brands into {len(brand_batches)} batches")
    
    # Process brands in parallel
    print("Starting parallel processing...")
    with ProcessPoolExecutor(max_workers=min(len(brand_batches), multiprocessing.cpu_count())) as executor:
        # Submit all batch processing tasks
        future_to_batch = {
            executor.submit(process_brand_batch, batch, i, OUTPUT_DIR, downloaded_images, brand_to_id): i 
            for i, batch in enumerate(brand_batches)
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_batch):
            batch_id = future_to_batch[future]
            try:
                result = future.result()
                print(f"Batch {batch_id} completed successfully: {result}")
            except Exception as e:
                print(f"Batch {batch_id} failed: {e}")
    
    print("Pipeline completed successfully!")

if __name__ == '__main__':
    main()
