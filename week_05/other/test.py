import cv2
import mediapipe as mp
import numpy as np

face_detector = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5, running_mode=mp.tasks.vision.RunningMode.VIDEO)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if ret is False:
        break
    
    frame_height, frame_width, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_detector.process(rgb_frame)

    if results.detections:
        face = results.detections[0]
        
        face_react = np.multiply([face.location_data.relative_bounding_box.xmin,
                                  face.location_data.relative_bounding_box.ymin,
                                  face.location_data.relative_bounding_box.width,
                                  face.location_data.relative_bounding_box.height],
                                 [frame_width, frame_height, frame_width, frame_height]).astype(int)
        
        cv2.rectangle(frame, face_react, color=(0, 0, 255), thickness=2)
    
    cv2.imshow("frame", frame)

    key = cv2.waitKey(1)
    if key == ord("q"):
        cap.release()
        cv2.destroyAllWindows() 
        break