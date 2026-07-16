import os
from roboflow import Roboflow
from src.config import DATASETS_DIR

def download_dataset_from_roboflow(api_key: str, workspace: str, project_name: str, version: int = 1):
    """
    Scarica un dataset da Roboflow nel formato YOLOv8.
    """
    if not api_key:
        raise ValueError("L'API Key di Roboflow è obbligatoria.")
        
    print(f"Scaricamento del dataset {project_name} da Roboflow...")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_name)
    
    # Salva il dataset nella cartella dedicata
    os.makedirs(DATASETS_DIR, exist_ok=True)
    os.chdir(DATASETS_DIR)
    
    dataset = project.version(version).download("yolov8")
    print(f"Dataset scaricato con successo in: {dataset.location}")
    return dataset.location
