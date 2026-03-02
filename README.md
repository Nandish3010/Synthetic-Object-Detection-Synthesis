# Brand Classification and Object Detection Pipeline

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![YOLOv8](https://img.shields.io/badge/YOLO-v8-yellow.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

An automated, end-to-end computer vision pipeline that generates synthetic object detection datasets (collages) from plain product image URLs and trains a YOLOv8 model for brand/product recognition.

## 🎯 Project Overview

Training robust object detection models requires massive amounts of annotated data—which usually involves hours of tedious manual bounding-box labeling. 

This repository solves that bottleneck by:
1. **Scraping** product images directly from a provided CSV link list.
2. **Preprocessing** images to strip white backgrounds (`rembg` / OpenCV contour extraction).
3. **Synthesizing** complex mobile-screenshot-sized "collages" with randomized background noise, scale, and placement.
4. **Auto-annotating** the synthesized images in YOLO format, eliminating manual labeling.
5. **Training & Validating** a YOLOv8 model out-of-the-box.

By generating synthetic, highly parallelized datasets, you can rapidly prototype and train models for specific brands with zero manual labeling overhead.

## ✨ Features

* **Zero-Touch Annotation**: Automatically calculates and generates YOLO bounding box labels as collages are composed.
* **Parallel Processing**: Uses Python's `ProcessPoolExecutor` to drastically cut down dataset generation time across hundreds of brands.
* **Realistic Synthesis**: Intelligently handles overlapping intersections (up to a 20% configured threshold) and injects background Gaussian noise/geometric shapes to prevent the model from overfitting on clean white backgrounds.
* **End-to-End Predictor Loop**: Integrated training execution leveraging Ultralytics YOLOv8.

---

## 🚀 Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/brand-classification-pipeline.git
   cd brand-classification-pipeline
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## 📁 Repository Structure

* `config.py`: Core configuration file for tweaking collage size, parallel workers, noise ratios, and train/val splits.
* `generate_collages.py`: The robust synthetic data generation pipeline leveraging multiprocessing.
* `predictor.py`: The training and validation script interacting directly with YOLOv8.
* `sample_data/`: Mappings and examples to understand the expected input format.
* `yolov8s.pt` / `yolov8n.pt`: Base Pretrained YOLOv8 models.
* `results/`: Training metrics, confusion matrices, and validation batches.

---

## 🛠 Usage

### 1. Prepare Input Data
The pipeline expects a CSV file mapping a brand (`Vendor`) to an image URL (`Image Src`). 
Place your CSV inside the `collage_dataset/` directory.

*See `sample_data/sample_mapping.csv` for the expected format.*

### 2. Configure Parameters
Open `config.py` to assert your processing ratios. By default, it allocates:
- 10 Brands per parallel process.
- 250 minimum collages per process.
- 80% target brand density, 20% noise.

### 3. Generate the Dataset
Execute the generation script. It will read the CSV, download necessary product images, slice backgrounds, generate collages, compute exact bounding boxes, auto-split them into `train/val/test` folders, and build the required YOLO `data.yaml` file.

```bash
python generate_collages.py
```
*Outputs will be housed locally inside `collage_dataset/output/`.*

### 4. Train the Model
Once the dataset configuration `data.yaml` is fully built, use the predictor script to trigger the YOLOv8 finetuning loop.

```bash
python predictor.py
```
This will output comprehensive prediction bounds in a `validation_results` directory for your visual QA.

---

## 📊 Results & Metrics

This model was trained for brand classification and achieved the following metrics.

### Training Overview
![Training Results](results/results.png)

*The `results.png` depicts the training and validation loss curves, as well as precision, recall, and mAP metrics over 20 epochs.*

### Confusion Matrix
![Confusion Matrix](results/confusion_matrix.png)

*The confusion matrix shows the classification performance across the 10 target brands, highlighting strong model accuracy in distinguishing unique brand packshots.*

---

## 📄 License
This project is licensed under the MIT License - see the `LICENSE` file for details.