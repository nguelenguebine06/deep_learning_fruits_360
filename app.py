import cv2
import gradio as gr
import numpy as np
from tensorflow import keras
from tensorflow.keras.applications.resnet50 import preprocess_input

MODEL_PATH = "best_fruits360_model.keras"
CLASSES = ["Apple", "Banana", "Orange", "Tomato", "Strawberry", "Pear"]  # même ordre qu'à l'entraînement
IMG_SIZE = 100

# safe_mode=False : nécessaire pour la couche Lambda. Ne charger que votre propre modèle.
model = keras.models.load_model(MODEL_PATH, safe_mode=False,
                                custom_objects={"preprocess_input": preprocess_input})

def predict(img):
    if img is None:
        return None
    side = min(img.shape[:2])
    top, left = (img.shape[0] - side) // 2, (img.shape[1] - side) // 2
    img = img[top:top + side, left:left + side]
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    probs = model.predict(img[None].astype(np.float32), verbose=0)[0]
    return {name: float(p) for name, p in zip(CLASSES, probs)}

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", image_mode="RGB", label="Image"),
    outputs=gr.Label(num_top_classes=3, label="Prédiction"),
    title="Classification de fruits",
    description="Classes reconnues : " + ", ".join(CLASSES),
    flagging_mode="never",
)

import socket
import qrcode

if __name__ == "__main__":
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.connect(("8.8.8.8", 80))
    url = f"http://{s.getsockname()[0]}:7860"   # IP locale du PC
    s.close()
    qrcode.make(url).save("qr_code.png")
    print("QR code ->", url)
    demo.launch(server_name="0.0.0.0", server_port=7860,
                theme=gr.themes.Monochrome(radius_size=gr.themes.sizes.radius_none))