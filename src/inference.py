from ultralytics import YOLO
import cv2
import glob

def run_prediction(image_path: str, weights_path: str = 'yolov8n.pt'):
    """
    Esegue l'inferenza su un'immagine e mostra i risultati.
    """
    model = YOLO(weights_path)
    results = model.predict(source=image_path, save=True, conf=0.25)
    
    # Ritorna il percorso dell'immagine salvata con i bounding box
    latest_run = sorted(glob.glob('runs/detect/predict*/'))[-1]
    saved_img_path = glob.glob(f"{latest_run}/*.jpg")[0]
    return saved_img_path
