# Referential of an OpenCV image
# 0/0---column (c)--->
#  |
#  |
# row (r)
#  |
#  |
#  v

# Import the required libraries
import cv2
import numpy as np


class CV_estimators:

    # DEFINES: General purpose
    RED = (0, 0, 255)
    THICKNESS = 2
    FONT_SCALE = 0.75

    # DEFINES: Proxemics estimator
    FACES_DETECTED = 1
    CLOSENESS_INTIMATE_SPACE = 0.1   # [-]
    CLOSENESS_PRIVATE_SPACE = 0.02   # [-]
    CLOSENESS_SOCIAL_SPACE = 0.0025  # [-]
    
    def __init__(self):
        """
        Class constructor, called when creating a CV_estimators object. 
        Initialize a face detector, open the camera feed and get the 
        dimensions of the images captured by the camera.
        """

        self.face_detector = self.face_detector_init()
        self.camera_feed = self.camera_feed_init(video_name="right.avi")
        self.image_height, self.image_width, self.image_area = self.get_image_dimensions()

    def face_detector_init(self):
        """
        Initialize a face detector by loading a pre-trained Haar classifier.

        :return face_detector: An object of type cv2.CascadeClassifier.
        """

        face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 
                                            'haarcascade_frontalface_default.xml')
        if face_detector.empty():
            raise Exception("Failed to load cascade classifier.")
        
        return face_detector
    
    def camera_feed_init(self, video_name=None):
        """
        Initialize the camera feed. By default, open a feed coming from the 
        laptop webcam. If a video name is specified, open the video feed.

        :param video_name: String of the video name, None by default.
        :return camera_feed: An object of type cv2.VideoCapture.
        """

        if video_name:
            camera_feed = cv2.VideoCapture(video_name)
        else:
            camera_feed = cv2.VideoCapture(0)

        return camera_feed

    def get_image_dimensions(self):
        """
        Read an image from the camera feed and get its dimensions.

        :return image_height: Height of the images read from camera_feed [px]
        :return image_width: Width of the images read from camera_feed [px]
        :return image_area: Area of the images read from camera_feed [px²]
        """

        if self.camera_feed.isOpened():
            frame_retrieved, frame = self.camera_feed.read()

            if frame_retrieved:
                image_height = frame.shape[0]
                image_width = frame.shape[1]
                image_area = image_height*image_width

                return image_height, image_width, image_area
            else:
                raise Exception("Failed to get the dimension of the image.")
            
    def compute_closeness(self, frame, display_face_bounding_box):
        """
        Compute the closeness of the human in front of the camera.

        :param frame: An OpenCV image that has been read from the camera feed.
        :param display_face_bounding_box: Boolean to display the face 
                                          bounding box on the image.
        :return closeness: The closeness (closeness ⊂ [0, 1]), if a face 
                           has been detected in the image, None otherwise.
        """

        # Convert the frame to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the grayscale image
        faces = self.face_detector.detectMultiScale(gray, scaleFactor=1.1, 
                                                    minNeighbors=5, minSize=(10, 10))

        # If at least one face has been detected
        if len(faces) >= self.FACES_DETECTED:
            # We only consider the first detected face
            (c, r, w, h) = faces[0]

            # Compute the closeness (closeness ⊂ [0, 1])
            bounding_box_area = w*h
            closeness = bounding_box_area/self.image_area

            if display_face_bounding_box:  
                # Draw the corresponding bounding box on the original frame
                # Note: when specifying a corner of the face bounding box,
                # the cv2.rectangle method asks for the column (c) axis first 
                # and then for the row (r) axis
                top_left_corner = (c, r)
                bottom_right_corner = (c+w, r+h)
                cv2.rectangle(frame, top_left_corner, bottom_right_corner, 
                              self.RED, self.THICKNESS)

            return closeness
        else:
            return None

    def closeness_to_proxemics_space(self, closeness):
        """
        Given a closeness value, compute a potential corresponding proxemics space.
        Note: As we don't have exact distances, the following proxemics space
        estimation is hand-tunned and does not correspond to the exact definition.

        :param closeness: closeness of the human in front of the camera
                          (closeness ⊂ [0, 1]).
        :return proxemics_space: A string indicating the proxemics space 
                                 corresponding to the given closeness.
        """

        if closeness >= self.CLOSENESS_INTIMATE_SPACE:
            proxemics_space = "Intimate space"
        elif self.CLOSENESS_PRIVATE_SPACE <= closeness < self.CLOSENESS_INTIMATE_SPACE:
            proxemics_space = "Personal space"
        elif self.CLOSENESS_SOCIAL_SPACE <= closeness < self.CLOSENESS_PRIVATE_SPACE:
            proxemics_space = "Social space"
        else:
            proxemics_space = "Public space"

        return proxemics_space
            
    def __del__(self):
        """
        Class destructor, called when deleting a CV_estimators object. 
        Release the camera feed and destroy the OpenCV windows.
        """

        self.camera_feed.release()
        cv2.destroyAllWindows()


def main():
    """
    Main loop of the program. For each frame of the camera feed, compute 
    the closeness of the human in front of the camera, the corresponding
    proxemics space, and display them.
    """

    cv_estimators = CV_estimators()

    # # Define the codec and create VideoWriter object
    # fourcc = cv2.VideoWriter_fourcc(*'XVID')
    # out = cv2.VideoWriter('exercise_4_1_result_example.avi', fourcc, 30.0, (cv_estimators.image_width, cv_estimators.image_height))
    
    while cv_estimators.camera_feed.isOpened():
        # Aquire image from camera
        frame_retrieved, frame = cv_estimators.camera_feed.read()

        if frame_retrieved:
            closeness = cv_estimators.compute_closeness(frame, display_face_bounding_box=True)

            # if a face has been detected in the image, and thus if a 
            # closeness could be computed
            if closeness:
                proxemics_space = cv_estimators.closeness_to_proxemics_space(closeness)

                # Display the closeness and the corresponding proxemics space
                bottom_left_corner_closeness = (0, 20)
                cv2.putText(frame, 
                            "Closeness: " + str(
                            np.format_float_positional(closeness, precision=4)), 
                            bottom_left_corner_closeness, cv2.FONT_HERSHEY_SIMPLEX, 
                            cv_estimators.FONT_SCALE, cv_estimators.RED, cv_estimators.THICKNESS)

                bottom_left_corner_proxemics = (0, 40)
                cv2.putText(frame, "Proxemics space: " + proxemics_space, 
                            bottom_left_corner_proxemics, cv2.FONT_HERSHEY_SIMPLEX, 
                            cv_estimators.FONT_SCALE, cv_estimators.RED, cv_estimators.THICKNESS)  
            
            # Show the image
            cv2.imshow('Proxemics estimator', frame)

            # # write the flipped frame
            # out.write(frame)
            
        # Press q to stop the program
        if cv2.waitKey(1) &0xFF == ord('q'):
            # out.release()
            break


if __name__ == "__main__":
    main()
