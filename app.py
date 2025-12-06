import gradio as gr
import cv2
import pickle
import numpy as np
from deepface import DeepFace
from datetime import datetime
import os
import subprocess

# Entrenamiento automático si no existe modelo
if not (os.path.exists("modelo_svm_v3.pkl") and os.path.exists("labels_v3.pkl")):
    print("Modelos no encontrados. Entrenando automáticamente...")
    subprocess.run(["python", "train_svm.py"])

# Cargar modelos
with open("modelo_svm_v3.pkl", "rb") as f:
    svm = pickle.load(f)

with open("labels_v3.pkl", "rb") as f:
    labels = pickle.load(f)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

asistencia_registrada = []

def registrar_asistencia(nombre):
    """Registra la asistencia solo si no existe hoy en el CSV."""
    ahora = datetime.now()
    fecha = ahora.strftime("%Y-%m-%d")
    hora = ahora.strftime("%H:%M:%S")

    # Leer el CSV si existe
    registros_hoy = []
    if os.path.exists("Asistencia.csv"):
        with open("Asistencia.csv", "r") as f:
            for linea in f:
                nom, fec, _ = linea.strip().split(",")
                if fec == fecha:
                    registros_hoy.append(nom)

    # Registrar solo si no está hoy
    if nombre not in registros_hoy:
        with open("Asistencia.csv", "a") as f:
            f.write(f"{nombre},{fecha},{hora}\n")
        asistencia_registrada.append(nombre)

def detectar(frame):
    """Procesa cada frame del componente de cámara."""
    if frame is None:
        return None, "No se recibió imagen"

    img = frame[:, :, ::-1].copy()  # BGR

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    mensaje = "Sin rostro detectado"

    if len(faces) > 0:
        x, y, w, h = faces[0]
        rostro = img[y : y + h, x : x + w]

        try:
            rep = DeepFace.represent(rostro, model_name="Facenet", enforce_detection=False)
            emb = rep[0]["embedding"]
            pred = svm.predict([emb])[0]

            # registrar asistencia
            if pred not in asistencia_registrada:
                registrar_asistencia(pred)
                asistencia_registrada.append(pred)

            mensaje = f"Detectado: {pred}"

            # dibujar caja
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(img, pred, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        except Exception as e:
            mensaje = f"Error: {str(e)}"

    return img[:, :, ::-1], mensaje  # RGB para Gradio


def mostrar_asistencia():
    if not os.path.exists("Asistencia.csv"):
        return "Sin datos aún"
    with open("Asistencia.csv", "r") as f:
        return f.read()


with gr.Blocks() as interfaz:

    gr.Markdown("#Sistema de Asistencia con Reconocimiento Facial")

    camara = gr.Image(sources=["webcam"], streaming=True)
    salida_imagen = gr.Image()
    salida_texto = gr.Textbox(label="Estado del reconocimiento")
    asistencia_box = gr.Textbox(label="Asistencia Registrada")

    camara.stream(detectar, camara, [salida_imagen, salida_texto])

    boton_asistencia = gr.Button("Actualizar Asistencia")
    boton_asistencia.click(mostrar_asistencia, None, asistencia_box)

interfaz.launch()
