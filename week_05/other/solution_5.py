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
import mediapipe as mp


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

    # DEFINES: Gaze estimator
    # Generic 3D model of a human face
    MODEL_POINTS = np.array([(0.0, 0.0, 0.0),           # Nose tip
                             (225.0, 170.0, -135.0),    # Right eye right corner
                             (150.0, -150.0, -125.0),   # Right mouth corner
                             (0.0, -330.0, -65.0),      # Chin
                             (-225.0, 170.0, -135.0),   # Left eye left corner
                             (-150.0, -150.0, -125.0)]) # Left Mouth corner

    # Indices of the MediaPipe landmarks that we use in our 3D model
    NOSE_LANDMARK_IDX = 1
    RIGHT_EYE_RIGHT_CORNER_LANDMARK_IDX = 33
    RIGHT_MOUTH_CORNER_LANDMARK_IDX = 61
    CHIN_LANDMARK_IDX = 152
    LEFT_EYE_LEFT_CORNER_LANDMARK_IDX = 263
    LEFT_MOUTH_CORNER_LANDMARK_IDX = 291

    MODEL_LANDMARKS_IDX = [NOSE_LANDMARK_IDX, RIGHT_EYE_RIGHT_CORNER_LANDMARK_IDX,
                           RIGHT_MOUTH_CORNER_LANDMARK_IDX, CHIN_LANDMARK_IDX,
                           LEFT_EYE_LEFT_CORNER_LANDMARK_IDX, LEFT_MOUTH_CORNER_LANDMARK_IDX]
    
    def __init__(self):
        """
        Class constructor, called when creating a CV_estimators object. 
        Initialize a face detector and a face landmarker. Open the camera 
        feed, get the dimensions of the images captured by the camera and
        approximate the intrinsics parameters of the camera.
        """

        self.face_detector = self.face_detector_init()
        self.face_landmarker = self.face_landmarker_init()

        self.camera_feed = self.camera_feed_init()
        self.image_height, self.image_width, self.image_area = self.get_image_dimensions()
        self.distortion_coeffs, self.camera_matrix = self.get_camera_intrinsics()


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
    
    def face_landmarker_init(self):
        """
        Initialize the face landmarker.

        :return face_landmarker: An object of type mediapipe.solutions.face_mesh.FaceMesh.
        """

        face_landmarker = mp.solutions.face_mesh.FaceMesh(min_detection_confidence=0.5,
                                                          min_tracking_confidence=0.5)
        
        return face_landmarker
    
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
            
    def get_camera_intrinsics(self):
        """
        Approximate the intrinsics parameters and distortion coefficients
        of the camera.

        :return distortion_coeffs: The distortion coefficients of the camera.
        :return camera_matrix: The matrix containing the intrinsics parameters
                               of the camera.
        """
        
        # We Assume no lens distortion
        distortion_coeffs = np.zeros((4, 1))

        # We approximate the optical center by the center of the image
        # and the focal lenght by the width of the image
        c_x = self.image_width/2
        c_y = self.image_height/2
        f = self.image_width
        camera_matrix = np.array([[f, 0, c_x],
                                  [0, f, c_y],
                                  [0, 0, 1]], 
                                  dtype = "double")
        
        return distortion_coeffs, camera_matrix
            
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

        :param closeness: Closeness of the human in front of the camera
                          (closeness ⊂ [0, 1]).
        :return proxemics_space: String indicating the proxemics space 
                                 corresponding to the given closeness.
        :return closeness_attention_score: Attention score corresponding 
                                           to the proxemics space 
                                           (closeness_attention_score ⊂ [0, 1]).
        """

        if closeness >= self.CLOSENESS_INTIMATE_SPACE:
            proxemics_space = "Intimate space"
            closeness_attention_score = 1.0
        elif self.CLOSENESS_PRIVATE_SPACE <= closeness < self.CLOSENESS_INTIMATE_SPACE:
            proxemics_space = "Private space"
            closeness_attention_score = 2/3
        elif self.CLOSENESS_SOCIAL_SPACE <= closeness < self.CLOSENESS_PRIVATE_SPACE:
            proxemics_space = "Social space"
            closeness_attention_score = 1/3
        else:
            proxemics_space = "Public space"
            closeness_attention_score = 0.0

        return proxemics_space, closeness_attention_score
    
    def compute_gaze_orientation(self, frame, display_gaze_orientation):
        """
        Compute the gaze orientation of the human with respect to the camera.

        :param frame: An OpenCV image that has been read from the camera feed.
        :param display_gaze_orientation: Boolean to display the gaze 
                                         orientation on the image.
        :return gaze_orientation: Tuple containing the tilt, pan and roll 
                                  angles of the human face with respect to 
                                  the camera, if a face has been detected
                                  in the image, None otherwise.
        """

        # Convert the frame to RGB for MediaPipe (OpenCV uses the BGR format)
        RGB_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Compute the face landmarks for all faces detected in the image
        face_landmarker_results = self.face_landmarker.process(RGB_image)

        # If at least one face has been detected
        if face_landmarker_results.multi_face_landmarks:
            # we only consider the first detected head
            face_landmarks = face_landmarker_results.multi_face_landmarks[0]

            # Array to store the landmarks of interest (the ones corresponding to our 3d model)
            image_points = np.zeros((len(self.MODEL_LANDMARKS_IDX), 2))

            # Loop through all the landmarks generated by MediaPipe to find
            # the landmarks of interest (the ones corresponding to our 3d model)
            model_landmark_counter = 0
            for idx, lm in enumerate(face_landmarks.landmark):
                if idx in self.MODEL_LANDMARKS_IDX:
                    # Get the 2D Coordinates of the landmarks of interest in the image referential
                    # Note: By default, MediaPipe normalizes the landmarks with
                    # respect to the image dimension, so we need to convert them back
                    scaled_image_point = (lm.x * self.image_width, lm.y * self.image_height)
                    image_points[model_landmark_counter] = scaled_image_point
                    model_landmark_counter += 1

            # Solve the pose estimation optimization problem
            # Essentially, solvePnP tries to find the rotation and translation vectors
            # allowing to project the 3D points of our model into the corresponding
            # 2D points (landmarks) found using MediaPipe
            (success, rotation_vector, translation_vector) = cv2.solvePnP(self.MODEL_POINTS, image_points, self.camera_matrix, self.distortion_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)

            # Get the rotation matrix from the rotation vector
            rotation_matrix, jac = cv2.Rodrigues(rotation_vector)

            # Get the Euler angles corresponding to our rotation matrix
            gaze_orientation, mtxR, mtxQ, Qx, Qy, Qz = cv2.RQDecomp3x3(rotation_matrix)

            # Convert the Euler angles from radian to degrees
            gaze_orientation *= 360

            if display_gaze_orientation:
                # Project a 3D point (0, 0, 1000.0) onto the image plane.
                # We use this to draw a line sticking out of the nose.
                nose_end_point_3D = np.array([(0.0, 0.0, 1000.0)])
                (nose_end_point_2D, jacobian) = cv2.projectPoints(nose_end_point_3D, rotation_vector, translation_vector, self.camera_matrix, self.distortion_coeffs)

                nose_landmark = (int(image_points[0][0]), int(image_points[0][1]))
                nose_end_point_2D_xy = (int(nose_end_point_2D[0][0][0]), int(nose_end_point_2D[0][0][1]))

                cv2.line(frame, nose_landmark, nose_end_point_2D_xy, self.RED, self.THICKNESS)

                # Draw the landmarks of interest
                for landmark in image_points:
                    cv2.circle(frame, (int(landmark[0]), int(landmark[1])), 3, self.RED, -1)

            return gaze_orientation
        else:
            return None
        
    def compute_gaze_orientation_attention_score(self, gaze_orientation):
        """
        Compute an attention score corresponding to the alignment of the 
        human head with respect to the camera.

        :param gaze_orientation: Tuple containing the tilt, pan and roll 
                                 angles of the human face with respect to 
                                 the camera.
        :return gaze_orientation_attention_score: A score between 0 and 1.
                                                  A score of 1 corresponds to a 
                                                  human face perfectly aligned 
                                                  with respect to the camera.
                                                  The more the misalignment increases,
                                                  the closer the score should get to 0.
        """

        tilt_angle, pan_angle = gaze_orientation[0], gaze_orientation[1]
        max_tilt_angle, max_pan_angle = 90.0, 90.0
        
        normalization_factor = np.linalg.norm([max_tilt_angle, max_pan_angle])
        gaze_orientation_attention_score = 1. - (np.linalg.norm([tilt_angle, pan_angle]) / normalization_factor)
        
        return gaze_orientation_attention_score

    def compute_attention_estimation(self, closeness_attention_score, gaze_orientation_attention_score, alpha):
        """
        Compute an attention score based on both the closeness and the gaze orientation.

        :param closeness_attention_score: Attention score corresponding 
                                          to the proxemics space 
                                          (closeness_attention_score ⊂ [0, 1]).
        :param gaze_orientation_attention_score: Attention score corresponding
                                                 to the human gaze orientation
                                                 (gaze_orientation_attention_score ⊂ [0, 1]).
        :param alpha: Weight representing the relative importance of the gaze orientation
                      score over the closeness attention score in the computation 
                      of the final attention score (alpha ⊂ [0, 1]).
        :return attention_score: Final attention score based on both the 
                                 closeness and the gaze orientation.
        """

        attention_score = alpha*gaze_orientation_attention_score + (1-alpha)*closeness_attention_score

        return attention_score
            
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
    the closeness and the gaze orientation of the human in front of the camera 
    and use those to compute the human attention score.
    """

    cv_estimators = CV_estimators()
    
    while cv_estimators.camera_feed.isOpened():
        # Aquire image from camera
        frame_retrieved, frame = cv_estimators.camera_feed.read()

        if frame_retrieved:
            closeness = cv_estimators.compute_closeness(frame, display_face_bounding_box=True)
            gaze_orientation = cv_estimators.compute_gaze_orientation(frame, display_gaze_orientation=True)

            # if a face has been detected in the image, and thus if a 
            # closeness and a gaze orientation could be computed
            if closeness and gaze_orientation:
                proxemics_space, closeness_attention_score = cv_estimators.closeness_to_proxemics_space(closeness)
                gaze_orientation_attention_score = cv_estimators.compute_gaze_orientation_attention_score(gaze_orientation)
                attention_score = cv_estimators.compute_attention_estimation(closeness_attention_score, gaze_orientation_attention_score, alpha=0.7)

                # Display the closeness, gaze orientation and attention scores
                bottom_left_corner_closeness = (0, 20)
                cv2.putText(frame, 
                            "Closeness score: " + str(
                            np.format_float_positional(closeness_attention_score, precision=2)), 
                            bottom_left_corner_closeness, cv2.FONT_HERSHEY_SIMPLEX, 
                            cv_estimators.FONT_SCALE, cv_estimators.RED, cv_estimators.THICKNESS)
                
                bottom_left_corner_gaze = (0, 40)
                cv2.putText(frame, "Gaze orientation score: " + str(
                            np.format_float_positional(gaze_orientation_attention_score, precision=2)),
                            bottom_left_corner_gaze, cv2.FONT_HERSHEY_SIMPLEX, 
                            cv_estimators.FONT_SCALE, cv_estimators.RED, cv_estimators.THICKNESS) 
                
                bottom_left_corner_attention = (0, 60)
                cv2.putText(frame, 
                            "Attention score: " + str(
                            np.format_float_positional(attention_score, precision=2)), 
                            bottom_left_corner_attention, cv2.FONT_HERSHEY_SIMPLEX, 
                            cv_estimators.FONT_SCALE, cv_estimators.RED, cv_estimators.THICKNESS)
            
            # Show the image
            cv2.imshow('Attention estimator', frame)
            
        # Press q to stop the program
        if cv2.waitKey(1) &0xFF == ord('q'):
            break


if __name__ == "__main__":
    main()
