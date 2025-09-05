import pygame
from pygame.locals import *

import time
import numpy as np

pygame.init()

FPS = 60
HAPPINESS = 3
ANIMATION_INTERVAL = 3
WIDTH, HEIGHT = 800, 400
RIGHT_EYE_CENTER_X = 0.25*WIDTH
LEFT_EYE_CENTER_X = 0.75*WIDTH
EYES_CENTER_Y = 0.5*HEIGHT
RIGHT_EYE_CENTER = (RIGHT_EYE_CENTER_X, EYES_CENTER_Y)
LEFT_EYE_CENTER = (LEFT_EYE_CENTER_X, EYES_CENTER_Y)
EYE_RADIUS = 0.75*HEIGHT


# Blinking animation
BLINKING_ANIMATION_EYES_HEIGHT = np.concatenate((np.linspace(EYE_RADIUS, 0, num=10),
                                                 np.linspace(0, EYE_RADIUS, num=10)))

def blinking(window, counter_animation_frame):
    """
    Blinking animation.

    :param window: The Pygame window to draw on.
    :param counter_animation_frame: Counter keeping track of the animation frame.
    """

    right_eye = pygame.Rect(0, 0, 0, 0)
    left_eye = pygame.Rect(0, 0, 0, 0)

    right_eye.size = EYE_RADIUS, BLINKING_ANIMATION_EYES_HEIGHT[counter_animation_frame]
    left_eye.size = EYE_RADIUS, BLINKING_ANIMATION_EYES_HEIGHT[counter_animation_frame]

    right_eye.center = RIGHT_EYE_CENTER
    left_eye.center = LEFT_EYE_CENTER

    pygame.draw.ellipse(window, "black", right_eye)
    pygame.draw.ellipse(window, "black", left_eye)


# Surprised animation, speed and anticipation
SURPRISED_ANIMATION_EYES_RADIUS = np.concatenate((np.linspace(EYE_RADIUS, 0.45*HEIGHT, num=10),
                                                  np.linspace(0.45*HEIGHT, 0.95*HEIGHT, num=10),
                                                  np.full(150, 0.95*HEIGHT),
                                                  np.linspace(0.95*HEIGHT, EYE_RADIUS, num=30)))

def surprised(window, counter_animation_frame):
    """
    Surprised animation.

    :param window: The Pygame window to draw on.
    :param counter_animation_frame: Counter keeping track of the animation frame.
    """

    right_eye = pygame.Rect(0, 0, 0, 0)
    left_eye = pygame.Rect(0, 0, 0, 0)

    right_eye.size = SURPRISED_ANIMATION_EYES_RADIUS[counter_animation_frame], SURPRISED_ANIMATION_EYES_RADIUS[counter_animation_frame]
    left_eye.size = SURPRISED_ANIMATION_EYES_RADIUS[counter_animation_frame], SURPRISED_ANIMATION_EYES_RADIUS[counter_animation_frame]

    right_eye.center = RIGHT_EYE_CENTER
    left_eye.center = LEFT_EYE_CENTER

    pygame.draw.ellipse(window, "black", right_eye)
    pygame.draw.ellipse(window, "black", left_eye)


# happy sad same but reverse, rond noir bouge pas, rond blanc qui slide vertically
SLIDING_ELLIPSE_POSITION = np.concatenate((np.linspace(-0.1*HEIGHT, 0.3*HEIGHT, num=30),
                                           np.full(150, 0.3*HEIGHT),
                                           np.linspace(0.3*HEIGHT, -0.1*HEIGHT, num=30)))

def happy_sad(window, counter_animation_frame, sadness=True):
    """
    Happiness/Sadness animation.

    :param window: The Pygame window to draw on.
    :param counter_animation_frame: Counter keeping track of the animation frame.
    :param sadness: Boolean to choose between the sadness or happiness emotion.
    """

    # Draw round eyes
    right_eye = pygame.Rect(0, 0, 0, 0)
    left_eye = pygame.Rect(0, 0, 0, 0)

    right_eye.size = (EYE_RADIUS, EYE_RADIUS)
    left_eye.size = (EYE_RADIUS, EYE_RADIUS)

    right_eye.center = RIGHT_EYE_CENTER
    left_eye.center = LEFT_EYE_CENTER

    pygame.draw.ellipse(window, "black", right_eye)
    pygame.draw.ellipse(window, "black", left_eye)

    # Draw the sliding white ellipse over the round eyes
    right_ellipse = pygame.Rect(0, 0, 0, 0)
    left_ellipse = pygame.Rect(0, 0, 0, 0)

    right_ellipse.size = (0.85*HEIGHT, 0.35*HEIGHT)
    left_ellipse.size = (0.85*HEIGHT, 0.35*HEIGHT)
    
    if sadness:
        right_ellipse.center = (RIGHT_EYE_CENTER_X, SLIDING_ELLIPSE_POSITION[counter_animation_frame])
        left_ellipse.center = (LEFT_EYE_CENTER_X, SLIDING_ELLIPSE_POSITION[counter_animation_frame])
    else:
        right_ellipse.center = (RIGHT_EYE_CENTER_X, HEIGHT - SLIDING_ELLIPSE_POSITION[counter_animation_frame])
        left_ellipse.center = (LEFT_EYE_CENTER_X, HEIGHT - SLIDING_ELLIPSE_POSITION[counter_animation_frame])

    pygame.draw.ellipse(window, "white", right_ellipse)
    pygame.draw.ellipse(window, "white", left_ellipse)


# angry, rond noir bouge pas, rect qui slide, render into surface and rotate surface
SLIDING_RECT_POSITION = np.concatenate((np.linspace(-0.2*HEIGHT, 0.2*HEIGHT, num=20),
                                        np.full(150, 0.2*HEIGHT),
                                        np.linspace(0.2*HEIGHT, -0.2*HEIGHT, num=30)))

def anger(window, counter_animation_frame):
    """
    Anger animation.

    :param window: The Pygame window to draw on.
    :param counter_animation_frame: Counter keeping track of the animation frame.
    """

    # Draw round eyes
    right_eye = pygame.Rect(0, 0, 0, 0)
    left_eye = pygame.Rect(0, 0, 0, 0)

    right_eye.size = (EYE_RADIUS, EYE_RADIUS)
    left_eye.size = (EYE_RADIUS, EYE_RADIUS)

    right_eye.center = RIGHT_EYE_CENTER
    left_eye.center = LEFT_EYE_CENTER

    pygame.draw.ellipse(window, "black", right_eye)
    pygame.draw.ellipse(window, "black", left_eye)

    # Draw the sliding rotated white rectangle
    # Define a rectangular surface, its transparent colorkey and its color
    rect_surface = pygame.Surface((HEIGHT, 0.4*HEIGHT))  
    rect_surface.set_colorkey("black")  
    rect_surface.fill("white")   

    # Rotate the rectangular surface
    rotation_angle = 20.0
    right_eye_rectangular_surface = pygame.transform.rotate(rect_surface, -rotation_angle)
    left_eye_rectangular_surface = pygame.transform.rotate(rect_surface, rotation_angle)

    # Define the center of the sliding rotated rectangular surfaces
    right_eye_rect = right_eye_rectangular_surface.get_rect()
    left_eye_rect = left_eye_rectangular_surface.get_rect()
 
    right_eye_rect.center = RIGHT_EYE_CENTER_X, SLIDING_RECT_POSITION[counter_animation_frame]
    left_eye_rect.center = LEFT_EYE_CENTER_X, SLIDING_RECT_POSITION[counter_animation_frame]

    # Draw the sliding rotated rectangular surfaces over the round eyes
    window.blit(right_eye_rectangular_surface, right_eye_rect)
    window.blit(left_eye_rectangular_surface, left_eye_rect)   



animation_running = False
counter_animation_order = 0
counter_animation_frame = 0
start_time_animation = time.time()
animation_functions_and_lengths = [(blinking, len(BLINKING_ANIMATION_EYES_HEIGHT)), 
                                   (surprised, len(SURPRISED_ANIMATION_EYES_RADIUS)), 
                                   (happy_sad, len(SLIDING_ELLIPSE_POSITION)),
                                   (happy_sad, len(SLIDING_ELLIPSE_POSITION)), 
                                   (anger, len(SLIDING_RECT_POSITION))]

clock = pygame.time.Clock()
window = pygame.display.set_mode((WIDTH, HEIGHT))

# Draw the very first image (white background with round eyes)
window.fill("white")

right_eye = pygame.Rect(0, 0, 0, 0)
left_eye = pygame.Rect(0, 0, 0, 0)

right_eye.size = (EYE_RADIUS, EYE_RADIUS)
left_eye.size = (EYE_RADIUS, EYE_RADIUS)

right_eye.center = RIGHT_EYE_CENTER
left_eye.center = LEFT_EYE_CENTER

pygame.draw.ellipse(window, "black", right_eye)
pygame.draw.ellipse(window, "black", left_eye)


run = True
while run:

    # Event catching
    for event in pygame.event.get():
        if event.type == KEYDOWN and event.key == K_ESCAPE:
            run = False 

    # Delay between each emotion animation
    if time.time() - start_time_animation > ANIMATION_INTERVAL:
        animation_running = True

    # Animation drawing
    if animation_running:
        # Fill the window with a white background
        window.fill("white")

        # Draw the eyes with the desired emotion
        animation_function, animation_lenght = animation_functions_and_lengths[counter_animation_order]
        if counter_animation_order == HAPPINESS:
            animation_function(window, counter_animation_frame, sadness=False)
        else:
            animation_function(window, counter_animation_frame)

        # Update the frame counter and check for end of animation
        counter_animation_frame += 1
        if counter_animation_frame == animation_lenght:
            counter_animation_frame = 0
            animation_running = False
            start_time_animation = time.time()

            # Update the animation counter
            counter_animation_order += 1
            if counter_animation_order == len(animation_functions_and_lengths):
                counter_animation_order = 0

    # Update the full display Surface to the screen
    pygame.display.flip()

    # Update the clock
    clock.tick(FPS)

pygame.quit()
