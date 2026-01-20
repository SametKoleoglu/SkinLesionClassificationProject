import os

# Temel Yollar (Base Paths)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
CSV_PATH = os.path.join(DATA_DIR, "GroundTruth.csv")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "saved_models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")  # Sonuçlar ve grafikler için

# Model Parametreleri
IMG_HEIGHT = 224
IMG_WIDTH = 224
IMG_SIZE = (IMG_HEIGHT, IMG_WIDTH)
BATCH_SIZE = 32
EPOCHS = 10  # Daha iyi genelleme için artırıldı
LEARNING_RATE = 0.001
NUM_CLASSES = 7

# Sınıf İsimleri
CLASS_NAMES = ['MEL', 'NV', 'BCC', 'AKIEC', 'BKL', 'DF', 'VASC']

# Rastgelelik Tohumu (Random Seed)
SEED = 42
