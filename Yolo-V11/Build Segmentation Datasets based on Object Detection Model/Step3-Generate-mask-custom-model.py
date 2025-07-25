# Dataset : https://universe.roboflow.com/university-of-bristol-htbdh/front-view-3/dataset/1

from ultralytics.data.annotator import auto_annotate
import os 

model_path = os.path.join("d:/temp/models/teeth2", "My-Teeth-Model","weights", 'best.pt')

auto_annotate(data="D:/Data-Sets-Object-Detection/Front-View-3/train/images",
              det_model=model_path,
              sam_model="sam2_b.pt",
              imgsz=640,
              output_dir= "D:/temp/dataset/Front-View-3/train/labels_teeth3",
              classes=[0, 1, 2, 3, 4, 5, 6, 7, 8])

