from ultralytics import YOLO
from src.config import YOLO_MODEL_NAME, IMG_SIZE, EPOCHS_DEFAULT

def train_model(data_yaml_path: str, epochs: int = EPOCHS_DEFAULT, device=0):
    """
    Effettua il fine-tuning del modello YOLOv8.
    """
    print(f"Inizializzazione addestramento con il modello {YOLO_MODEL_NAME}")
    model = YOLO(YOLO_MODEL_NAME)
    
    # Esegue l'addestramento
    results = model.train(
        data=data_yaml_path,
        epochs=epochs,
        imgsz=IMG_SIZE,
        device=device
    )
    
    print("Addestramento completato!")
    return results
