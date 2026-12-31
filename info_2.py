from pathlib import Path
import subprocess

data_folder = Path.cwd() / "Data"

INFOS = {
    "A": (17, 20),
    "B": (22, 25),
    "C": (18, 21),
}

def decoupage_video(lettre: str, rapide: bool = True):
    debut, fin = INFOS[lettre]
    source = data_folder / f"{lettre}.mp4"
    sortie = f"{lettre}_output.mp4"

    cmd = ["ffmpeg", "-y", "-ss", str(debut), "-i", str(source),
       "-t", str(fin - debut),
       "-map", "0:v:0", "-map", "0:a?",
       "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20",
       "-pix_fmt", "yuv420p",
       "-c:a", "aac",
       "-movflags", "+faststart",
       str(sortie)]
    if rapide:
        cmd += ["-c", "copy"]  # aucune réencodage
    else:
        cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-c:a", "copy"]  # découpe précise à l'image
    cmd.append(str(sortie))

    subprocess.run(cmd, check=False)
    print(f"{sortie} écrit")

for lettre in INFOS:
    decoupage_video(lettre)