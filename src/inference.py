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

def predict_image_array(image_array, weights_path: str = 'yolov8n.pt'):
    """
    Esegue l'inferenza su un'immagine in formato array (numpy) e restituisce l'immagine annotata.
    Utile per simulazioni e UI interattive (es. Gradio).
    """
    model = YOLO(weights_path)
    # L'inferenza restituisce una lista di oggetti Results
    results = model.predict(source=image_array, conf=0.25)
    
    # Prende il primo risultato e ottiene l'immagine annotata in formato BGR (default ultralytics)
    annotated_frame = results[0].plot()
    
    # Gradio e Matplotlib lavorano meglio con RGB
    annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    
    return annotated_frame_rgb
