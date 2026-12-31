import cv2
from ultralytics import YOLO
import pandas as pd
from pathlib import Path

N = 135
# 1. Charger le modèle YOLOv8 (télécharge automatiquement les poids s'ils ne sont pas présents)
model = YOLO("yolov8n.pt")
folder_to_get = Path(Path.cwd() / "Data/A_images" )
def export_centers(export_name:str):
    compteur = 0
    COORDINATES = pd.DataFrame(columns=["Centre X", "Centre Y"])
    for i in range(1, N):
        name_image = f"{folder_to_get}/image_{i:04d}.png"

        # 2. Exécuter la détection sur l'image
        image_path = name_image  # Remplacez par le chemin de votre image
        results = model(image_path)
        compteur += 1
        print(f"Progression : {compteur / N * 100 :.2f} %")
        # 3. Parcourir les résultats détectés
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Récupérer l'ID de la classe détectée
                class_id = int(box.cls[0])
                # Récupérer le nom de la classe
                class_name = model.names[class_id]

                # COCO ID 1 correspond à 'bicycle' (vélo)
                if class_name == "bicycle":
                    # Récupérer les coordonnées du rectangle englobant [xmin, ymin, xmax, ymax]
                    # .xyxy[0] renvoie les coordonnées en pixels (float)
                    xyxy = box.xyxy[0].tolist()
                    x_min, y_min, x_max, y_max = xyxy

                    # Calculer les coordonnées du centre du rectangle englobant
                    center_x = int((x_min + x_max) / 2)
                    center_y = int((y_min + y_max) / 2)
                    COORDINATES.loc[len(COORDINATES)] = [center_x, center_y]
                    # Récupérer l'indice de confiance (score)
                    confidence = float(box.conf[0])

                    print(f"Vélo détecté (Confiance: {confidence:.2f})")
                    print(f" -> Centre de la boîte en pixels : X = {center_x}, Y = {center_y}")
                    print(f" -> Boîte englobante : [{int(x_min)}, {int(y_min)}, {int(x_max)}, {int(y_max)}]\n")

    COORDINATES.to_csv(f"{export_name}.csv")
    return None

if __name__ == "__main__":
    export_centers("A_data_exported")