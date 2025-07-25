# Dataset : 
# https://www.kaggle.com/datasets/biancaferreira/african-wildlife


from ultralytics.data.annotator import auto_annotate 

auto_annotate( data ="D:/Data-Sets-Object-Detection/african-wildlife/train/images" ,
               det_model="yolo11x.pt",
               sam_model="sam2_b.pt",
               imgsz=640,
               output_dir="d:/temp/dataset/african-wildlife-masks/train/labels")


                