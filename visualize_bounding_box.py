import os
import cv2
import numpy as np

# Paths
images_dir = 'collage_dataset/output/images/train'
labels_dir = 'collage_dataset/output/labels/train'
output_dir = 'collage_dataset/output/visualized_train_boxes'
os.makedirs(output_dir, exist_ok=True)

# Brand mapping (update if needed)
brand_names = ['pedigree', 'henlo', 'chip chops', 'drools', 'doggos']

for img_name in os.listdir(images_dir):
    if not img_name.endswith('.jpg'):
        continue
    img_path = os.path.join(images_dir, img_name)
    label_path = os.path.join(labels_dir, img_name.replace('.jpg', '.txt'))
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    if os.path.exists(label_path):
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                class_id, x_c, y_c, bw, bh = map(float, parts)
                x_c, y_c, bw, bh = x_c * w, y_c * h, bw * w, bh * h
                x1 = int(x_c - bw / 2)
                y1 = int(y_c - bh / 2)
                x2 = int(x_c + bw / 2)
                y2 = int(y_c + bh / 2)
                color = (0, 255, 0)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                label = brand_names[int(class_id)] if int(class_id) < len(brand_names) else str(int(class_id))
                cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imwrite(os.path.join(output_dir, img_name), img)

print(f"Visualized images saved to {output_dir}")
