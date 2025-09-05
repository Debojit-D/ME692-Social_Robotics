import cv2
from deepface import DeepFace

face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
if face_detector.empty():
    raise Exception("Failed to load cascade classifier.")

camera_feed = cv2.VideoCapture(0)
if not camera_feed.isOpened():
    raise Exception("Cannot open camera feed.")

while camera_feed.isOpened():
    # Aquire image from the camera feed
    frame_retrieved, frame = camera_feed.read()

    if frame_retrieved:
        # Convert the frame to grayscale as it is needed for the face detector
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the grayscale image
        faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, 
                                               minNeighbors=5, minSize=(10, 10))
        
        # If at least one face has been detected
        if len(faces) >= 1:
            # We only consider the first detected face
            (c, r, bounding_box_width, bounding_box_height) = faces[0]

            # Draw the corresponding bounding box on the original frame
            top_left_corner = (c, r)
            bottom_right_corner = (c+bounding_box_width, r+bounding_box_height)
            RED = (0, 0, 255)
            THICKNESS = 2
            cv2.rectangle(frame, top_left_corner, bottom_right_corner, RED, THICKNESS)

            # Emotion detection
            try:
                emotion_analysis = DeepFace.analyze(frame, actions=['emotion'])
                dominant_emotion = emotion_analysis[0]['dominant_emotion']
                cv2.putText(frame, dominant_emotion, top_left_corner, cv2.FONT_HERSHEY_SIMPLEX, 1, RED, THICKNESS)
            except:
                cv2.putText(frame, "No emotion detected", top_left_corner, cv2.FONT_HERSHEY_SIMPLEX, 1, RED, THICKNESS)

        # Show the image
        cv2.imshow('Emotion detection', frame)

    # Press q to stop the program
    if cv2.waitKey(1) &0xFF == ord('q'):
        # Release the camera feed and destroy the OpenCV window.
        camera_feed.release()
        cv2.destroyAllWindows()
        break
            