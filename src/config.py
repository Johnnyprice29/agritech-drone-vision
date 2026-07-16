import os

# Impostazioni di base del progetto
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(BASE_DIR, 'datasets')
RUNS_DIR = os.path.join(BASE_DIR, 'runs')

# Parametri Modello YOLO
YOLO_MODEL_NAME = 'yolov8n.pt' # 'n' sta per nano, ottimale per droni e real-time
IMG_SIZE = 640
EPOCHS_DEFAULT = 30
BATCH_SIZE = 16
