# import ultralytics as ul
from pathlib import Path
import cv2
from datetime import datetime


current_folder = Path.cwd()
print(current_folder)

data_folder = Path(current_folder / "Data")
print(data_folder)

chemin_A = Path(data_folder / "A.mp4")
chemin_B = Path(data_folder / "B.mp4")
chemin_C = Path(data_folder / "C.mp4")

CHEMINS = (chemin_A, chemin_B, chemin_C)
LETTRES = ("A", "B", "C")

INFOS = {"A": [chemin_A, [17, 20]], "B": [chemin_B, [22, 25]], "C": [chemin_C, [18, 21]]}

for c, l in zip(CHEMINS, LETTRES):
    video = cv2.VideoCapture(str(c))
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = video.get(cv2.CAP_PROP_FPS)
    print(fps)
    INFOS[l].append(total_frames)
    INFOS[l].append(fps)

def decoupage_video(video_letter:str, fps=INFOS["A"][-1]):
    video = cv2.VideoCapture(INFOS[video_letter][0])
    a, b = INFOS[video_letter][1]
    start_time = datetime.strptime(f"00:00:{a}", "%H:%M:%S")
    end_time = datetime.strptime(f"00:00:{b}", "%H:%M:%S")
    start_frame = int(a * fps)
    end_frame = int(b * fps)
    width, height = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  
    out1 = cv2.VideoWriter(f"{video_letter}_output.mp4", fourcc, fps, (width,height))
    counter = 1 #set counter
    while(video.isOpened()):           #while the cap is open

        ret, frame = video.read()       #read frame
        if frame is None:             #if frame is None
            break  
        
        frame=cv2.resize(frame, (width,height))  #resize the frame
        if counter>= start_frame and counter<=end_frame:  #check for range of output
            out1.write(frame)  #output 
        key = cv2.waitKey(1) & 0xFF

        counter+=1  #increase counter
    out1.release()
    cv2.destroyAllWindows()

for vid in INFOS.keys():
    decoupage_video(vid)

print(INFOS["A"][-1])


