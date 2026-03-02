# Configuration file for Brand Classification Pipeline

# Input Configuration
CSV_PATH = 'collage_dataset/image links brand mapping.csv'  # CSV file with brand mapping and image links

# Processing Configuration
BRANDS_PER_PROCESS = 10  # Number of brands to process in each parallel process
TOTAL_BRANDS = 160  # Total number of brands to process
COLLAGES_PER_PROCESS = 250  # Minimum number of collages to generate per process
COLLAGE_SIZE = (375, 667)  # (width, height) - Mobile screenshot size

# Collage Generation Settings
MIN_IMAGES_PER_COLLAGE = 5   # Minimum number of images per collage
MAX_IMAGES_PER_COLLAGE = 15  # Maximum number of images per collage
TARGET_BRANDS_RATIO = 0.8    # 80% of images should be from the 10 target brands in the process
NOISE_RATIO = 0.2            # 20% of images should be from non-target brands (noise)
COLLAGE_OVERLAP_THRESHOLD = 0.2  # Maximum allowed overlap between objects (20%)
BACKGROUND_NOISE_INTENSITY = 0.15  # Intensity of background noise (0.0 to 1.0)
BACKGROUND_NOISE_SHAPES = 25  # Number of random shapes to add to background

# Background Removal Settings
WHITE_BACKGROUND_THRESHOLD = 240  # Threshold for white background detection (0-255)

# Dataset Split Ratios
TRAIN_RATIO = 0.7  # 70% for training
VAL_RATIO = 0.2    # 20% for validation
TEST_RATIO = 0.1   # 10% for testing

# Model Training Settings
MODEL_TYPE = 'yolov8s.pt'  # YOLOv8 model to use for training
TRAINING_EPOCHS = 20
TRAINING_IMAGE_SIZE = 640

# File Paths
# CSV Column Names (Expected)
VENDOR_COLUMN = 'Vendor'  # Column containing brand names
IMAGE_SRC_COLUMN = 'Image Src'  # Column containing image URLs

# Training Data Characteristics
# Each process handles 10 brands and generates 250+ collages
# Each collage contains:
# - 5-15 images (random)
# - 80% from the 10 target brands (randomly distributed among them)
# - 20% from non-target brands (noise)
# - Each collage is randomly assigned to one of the 10 target brands for training
# - All brands in collage are annotated for training
# - Final images have NO visible annotations (clean for training)
# 
# Example: Process 0 handles brands [pedigree, henlo, chip chops, drools, doggos, royal canin, acana, kennel kitchen, brand9, brand10]
# - Generates 250+ collages
# - Each collage uses images from these 10 brands + noise
# - Each collage is assigned to one of these 10 brands for training
# - Total: 250+ training samples per process, 16 processes = 4,000+ total collages
