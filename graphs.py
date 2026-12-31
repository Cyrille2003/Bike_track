from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd
from numpy import arange, tan, array, ndarray
from scipy.signal import savgol_filter
from ultralytics import YOLO

DT = 1/30       # en secondes
WINDOW_LENGTH = 13
POLY_ORDER = 3

def lissage(donnees:ndarray) -> ndarray:
    return savgol_filter(donnees, window_length=WINDOW_LENGTH, polyorder=POLY_ORDER)


def afficher_video_avec_velos(lettre: str) -> None:
    dossier = Path(__file__).resolve().parent
    chemin_video = dossier / "Data" / f"{lettre}_images" / f"{lettre}_cropped.mp4"
    chemin_modele = dossier / "yolov8n.pt"
    if not chemin_video.is_file():
        raise FileNotFoundError(f"Vidéo introuvable : {chemin_video}")

    video = cv2.VideoCapture(str(chemin_video))
    if not video.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la vidéo : {chemin_video}")

    try:
        modele = YOLO(str(chemin_modele))
        fps = video.get(cv2.CAP_PROP_FPS)
        delai = max(1, int(1000 / fps)) if fps > 0 else 1
        nom_fenetre = f"Détection de vélos - {lettre}"

        i = 0
        while True:
            succes, image = video.read()
            if not succes:
                break

            resultat = modele.predict(image, classes=[1], verbose=False)[0]
            image_annotee = resultat.plot()
            i += 1
            if i%2 != 0:
                continue

            cv2.imshow(nom_fenetre, image_annotee)
            if cv2.waitKey(delai) & 0xFF in (ord("q"), 27):
                break
    finally:
        video.release()
        cv2.destroyAllWindows()


figure, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True)
for v in ("A", "B", "C"):
    DATA = pd.read_csv(f"{v}_data_exported.csv")
    n_frames = arange(len(DATA["Centre X"]))
    time = n_frames * DT
    x_values = DATA["Centre X"]
    mon_max = max(x_values)
    mon_min = min(x_values)
    angles_values = x_values / (mon_max - mon_min) * 0.4309
    distances = 8.7 * tan ( angles_values )
    speeds = (array(distances[1:]) - array(distances[:-1])) / DT
    accelerations = (speeds[1:] - speeds[:-1]) / DT

    distances, speeds, accelerations = lissage(distances), lissage(speeds), lissage(accelerations)
    ax1.plot(time, distances, label=v, linewidth=0.5)
    ax2.plot(time[1:], -1 * speeds *3.6, label=v, linewidth=0.5)
    ax3.plot(time[2:], -1 * accelerations, label=v, linewidth=0.5)
    

ax1.set_xlabel("Temps $[s]$")
ax1.set_ylabel("Position $[m]$")
ax2.set_xlabel("Temps $[s]$")
ax2.set_ylabel("Vitesse $[km/h]$")
ax3.set_xlabel("Temps $[s]$")
ax3.set_ylabel("Accélération $[m/s^2]$")
ax3.set_ylim([-20, 20])
for ax in (ax1, ax2, ax3):
    ax.grid()
    ax.legend()
plt.tight_layout()
plt.savefig("Graphique_Résultats.png")
afficher_video_avec_velos("A")
plt.show()