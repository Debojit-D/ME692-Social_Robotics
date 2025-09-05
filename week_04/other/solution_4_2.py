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
    CAMERAS_BASELINE = 0.075            # [m]
    CAMERAS_FOCAL_LENGTH = 433.33       # [pixels]
    DISTANCE_INTIMATE_SPACE = 0.45      # [m]
    DISTANCE_PRIVATE_SPACE = 1.2        # [m]
    DISTANCE_SOCIAL_SPACE = 3.7         # [m]
    MAX_DISPARITY_VALUE = 95.0          # [pixels]
    MAX_PIXEL_VALUE = 255               # [-]
    
    def __init__(self):
        """
        Class constructor, called when creating a CV_estimators object. 
        Initialize a face detector, open the right camera view and the
        disparity view.
        """

        self.face_detector = self.face_detector_init()
        self.right_view_feed, self.disparity_view_feed = self.camera_feed_init()

    def face_detector_init(self):
        """
        Initilize a face detector by loading a pre-trained Haar classifier.

        :return face_detector: An object of type cv2.CascadeClassifier.
        """

        face_detector = cv2.CascadeClassifier(cv2.data.haarcascades + 
                                            'haarcascade_frontalface_default.xml')
        if face_detector.empty():
            raise Exception("Failed to load cascade classifier.")
        
        return face_detector
    
    def camera_feed_init(self):
        """
        Open the right camera view and the disparity view.

        :return right_view_feed: An object of type cv2.VideoCapture
                                 corresponding to the right view.
        :return disparity_view_feed: An object of type cv2.VideoCapture
                                     corresponding to the disparity view.
        """

        right_view_feed = cv2.VideoCapture("right.avi")
        disparity_view_feed = cv2.VideoCapture("disparity.avi")

        return right_view_feed, disparity_view_feed
            
    def compute_distance(self, right_frame, disparity_frame, disparity_color_mapped, display_face_bounding_box):
        """
        Compute the distance between the human and the camera.

        :param right_frame: An OpenCV image that has been read from the right camera feed.
        :param disparity_frame: An OpenCV image that has been read from the disparity feed.
        :param disparity_color_mapped: An OpenCV image corresponding to the color mapped
                                       version of disparity_frame.
        :param display_face_bounding_box: Boolean to display the face 
                                          bounding box on the images.
        :return face_depth: The distance between the human and the camera, 
                            if a face has been detected in the image, 
                            None otherwise.
        """

        # Convert the frames to grayscale
        right_gray = cv2.cvtColor(right_frame, cv2.COLOR_BGR2GRAY)
        disparity_gray = cv2.cvtColor(disparity_frame, cv2.COLOR_BGR2GRAY)

        # Detect faces in the grayscale right view
        faces = self.face_detector.detectMultiScale(right_gray, scaleFactor=1.1,
                                                    minNeighbors=5, minSize=(10, 10))

        # If at least one face has been detected
        if len(faces) >= self.FACES_DETECTED:
            # We only consider the first detected face
            (c, r, w, h) = faces[0]

            # Compute the depth of the pixel at the center of the bounding box
            # Note: to access a pixel in an OpenCV image, the first index should
            # be the row (r) and the second index should be the column (c)
            face_disparity = disparity_gray[r+h//2][c+w//2]
            face_depth = (self.CAMERAS_BASELINE*self.CAMERAS_FOCAL_LENGTH)/face_disparity

            if display_face_bounding_box:
                # Draw the corresponding bounding box on the right frame and
                # on the disparity_color_mapped frame
                # Note: when specifying a corner of the face bounding box,
                # the cv2.rectangle method asks for the column (c) axis first 
                # and then for the row (r) axis
                top_left_corner = (c, r)
                bottom_right_corner = (c+w, r+h)
                cv2.rectangle(right_frame, top_left_corner, bottom_right_corner, 
                              self.RED, self.THICKNESS)
                cv2.rectangle(disparity_color_mapped, top_left_corner, bottom_right_corner, 
                              self.RED, self.THICKNESS)

            return face_depth
        else:
            return None

    def distance_to_proxemics_space(self, distance):
        """
        Given a distance value, compute the corresponding proxemics space.
        Note: This time we have exact distances, we can thus simply follow the
        definition of the different proxemics spaces.

        :param distance: distance between the human and the camera.
        :return proxemics_space: A string indicating the proxemics space 
                                 corresponding to the given distance.
        """

        if distance <= self.DISTANCE_INTIMATE_SPACE:
            proxemics_space = "Intimate space"
        elif self.DISTANCE_INTIMATE_SPACE < distance <= self.DISTANCE_PRIVATE_SPACE:
            proxemics_space = "Personal space"
        elif self.DISTANCE_PRIVATE_SPACE < distance <= self.DISTANCE_SOCIAL_SPACE:
            proxemics_space = "Social space"
        else:
            proxemics_space = "Public space"

        return proxemics_space
            
    def __del__(self):
        """
        Class destructor, called when deleting a CV_estimators object. 
        Release the right view feed and the disparity feed, 
        and destroy the OpenCV windows.
        """

        self.right_view_feed.release()
        self.disparity_view_feed.release()
        cv2.destroyAllWindows()


def main():
    """
    Main loop of the program. For each frame of the camera feed, compute 
    the distance between the human and the camera, the corresponding
    proxemics space, and display them.
    """

    cv_estimators = CV_estimators()

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter('exercise_4_2_result_example.avi', fourcc, 30.0, (2*640, 400))

    while cv_estimators.right_view_feed.isOpened() and cv_estimators.disparity_view_feed.isOpened():
        # Aquire images
        right_frame_retrieved, right_frame = cv_estimators.right_view_feed.read()
        disparity_frame_retrieved, disparity_frame = cv_estimators.disparity_view_feed.read()

        if right_frame_retrieved and disparity_frame_retrieved:
            # Apply a color mapping to better vizualize the disparity
            disparity_multiplier = cv_estimators.MAX_PIXEL_VALUE / cv_estimators.MAX_DISPARITY_VALUE
            disparity_normalized = (disparity_frame * disparity_multiplier).astype(np.uint8)
            disparity_color_mapped = cv2.applyColorMap(disparity_normalized, cv2.COLORMAP_JET)

            distance = cv_estimators.compute_distance(right_frame, disparity_frame, 
                                                      disparity_color_mapped, 
                                                      display_face_bounding_box=True)

            # if a face has been detected in the image, and thus if a 
            # distance could be computed
            if distance:
                proxemics_space = cv_estimators.distance_to_proxemics_space(distance)

                # Display the distance and the corresponding proxemics space
                bottom_left_corner_distance = (0, 20)
                cv2.putText(right_frame, 
                            "Distance: " + str(
                            np.format_float_positional(distance, precision=4)), 
                            bottom_left_corner_distance, cv2.FONT_HERSHEY_SIMPLEX, 
                            cv_estimators.FONT_SCALE, cv_estimators.RED, cv_estimators.THICKNESS)

                bottom_left_corner_proxemics = (0, 40)
                cv2.putText(right_frame, "Proxemics space: " + proxemics_space, 
                            bottom_left_corner_proxemics, cv2.FONT_HERSHEY_SIMPLEX, 
                            cv_estimators.FONT_SCALE, cv_estimators.RED, cv_estimators.THICKNESS)
            
            # Show the right image and the corresponding color mapped disparity 
            # using a side by side view
            output_image = np.hstack((right_frame, disparity_color_mapped))
            cv2.imshow('Proxemics estimator', output_image)

            # write the flipped frame
            out.write(output_image)
            
        # Press q to stop the program
        if cv2.waitKey(1) &0xFF == ord('q'):
            out.release()
            break


if __name__ == "__main__":
    main()
