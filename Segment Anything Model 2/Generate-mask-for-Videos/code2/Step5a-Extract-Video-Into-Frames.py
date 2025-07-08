import cv2 
import os 

def extract_frames(video_path, output_folder):

    # Create the output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # open Video file
    cap = cv2.VideoCapture(video_path)
    frame_list = []
    frame_index = 0

    while cap.isOpened():
        ret , frame = cap.read()
        if not ret:
            break # Stop if no frame is returned

        frame_filename = os.path.join(output_folder, f"{frame_index}.jpg")
        cv2.imwrite(frame_filename, frame) # save as Jpeg image
        frame_list.append(frame_filename)

        frame_index += 1
        print(f"Extracted frame {frame_index} to {frame_filename}")

    cap.release() # Release the video capture object
    return frame_list

video_path = "code2/dog-and-person.mp4" 
output_folder = "frames"
frames = extract_frames(video_path, output_folder)
print(f"Extracted {len(frames)} frames from the video. Output saved in '{output_folder}' folder.")

