import gradio as gr
from src.inference import predict_image_array

def process_image(image):
    """
    Funzione wrapper per l'interfaccia Gradio che usa il modello YOLO di base.
    """
    if image is None:
        return None
    # Usa il modello nano di base (yolov8n.pt) che verra scaricato automaticamente se non presente
    annotated_image = predict_image_array(image, weights_path='yolov8n.pt')
    return annotated_image

def launch_simulation_demo(share=False):
    """
    Lancia l'interfaccia Gradio per la simulazione del modello.
    Utile per testare il modello pre-addestrato in un Notebook.
    """
    interface = gr.Interface(
        fn=process_image,
        inputs=gr.Image(type="numpy", label="Carica Immagine (Drone/Campo)"),
        outputs=gr.Image(type="numpy", label="Risultato Simulazione (YOLOv8 Base)"),
        title="Simulazione Agritech Drone Vision",
        description="Carica un'immagine aerea per testare le capacita di rilevamento del modello YOLOv8 di base, prima del fine-tuning sul tuo dataset.",
        allow_flagging="never"
    )
    
    # launch inline nel notebook
    interface.launch(share=share, inline=True)
