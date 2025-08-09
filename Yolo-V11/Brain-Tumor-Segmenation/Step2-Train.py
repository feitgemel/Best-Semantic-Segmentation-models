from ultralytics import YOLO

def main():

    model = YOLO('yolo11l-seg.pt') # Load a pretrained model
    project = "d:/temp/brain-tumor-segmentation"
    expriment ="My-Model-L"
    batch_size = 16 
    data_yaml = "Best-Semantic-Segmentation-models/Yolo-V11/Brain-Tumor-Segmenation/config.yaml"

    result = model.train(data=data_yaml,
                         epochs=50,
                         project=project,
                         name=expriment,
                         batch=batch_size,
                         device=0,
                         imgsz=640,
                         patience=5,
                         verbose=True,
                         val=True)
    

if __name__ == "__main__":
    main()





