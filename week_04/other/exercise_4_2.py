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
    MAX_DISPARITY_VALUE = 95.0          # [pixels]
    MAX_PIXEL_VALUE = 255               # [-]
    # TODO: Write your defines here
    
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

        face_detector = TODO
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

        right_view_feed = TODO
        disparity_view_feed = TODO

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
        right_gray = TODO
        disparity_gray = TODO

        # Detect faces in the grayscale right view
        faces = TODO

        # If at least one face has been detected
        if len(faces) >= self.FACES_DETECTED:
            # We only consider the first detected face
            (c, r, w, h) = faces[0]

            # Compute the depth of the pixel at the center of the bounding box
            # Note: to access a pixel in an OpenCV image, the first index should
            # be the row (r) and the second index should be the column (c)
            face_disparity = disparity_gray[TODO][TODO]
            face_depth = TODO

            if display_face_bounding_box:
                # Draw the corresponding bounding box on the right frame and
                # on the disparity_color_mapped frame
                # Note: when specifying a corner of the face bounding box,
                # the cv2.rectangle method asks for the column (c) axis first 
                # and then for the row (r) axis
                top_left_corner = TODO
                bottom_right_corner = TODO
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

        proxemics_space = TODO # This might require several if startements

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

    while cv_estimators.right_view_feed.isOpened() and cv_estimators.disparity_view_feed.isOpened():
        # Aquire images
        right_frame_retrieved, right_frame = TODO
        disparity_frame_retrieved, disparity_frame = TODO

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
            output_image = np.hstack((TODO))
            cv2.imshow(TODO)
            
        # Press q to stop the program
        if cv2.waitKey(1) &0xFF == ord('q'):
            break


if __name__ == "__main__":
    main()
