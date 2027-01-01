import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import time
import numpy as np
import pygame

options = vision.HandLandmarkerOptions(base_options = python.BaseOptions(model_asset_path= "hand_landmarker.task"),
                                       running_mode = vision.RunningMode.VIDEO,
                                       num_hands = 2)

detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

was_bent = {
    "Left" : [False, False, False, False],
    "Right" : [False, False, False, False]
    }

sample_rate = 44100
pygame.mixer.init(sample_rate, size=-16, channels=1, allowedchanges=0)

def make_note(freq):
    t = np.linspace(0, 1, sample_rate)
    wave = np.sin(2 * np.pi * freq * t)*np.exp(-3 * t)

    scaled_wave = wave*10000
    scaled_wave = scaled_wave.astype(np.int16)
    wave_sound = pygame.sndarray.make_sound(scaled_wave)
    return wave_sound

#C, D, E, F 
#G, A, B, highC
note = {
    "Right": [make_note(349.23), make_note(329.63), make_note(293.66), make_note(261.63)],
    "Left": [make_note(392.00), make_note(440.00), make_note(493.88), make_note(523.25)]
    }

lower_note = {
    "Right": [make_note(349.23/2), make_note(329.63/2), make_note(293.66/2), make_note(261.63/2)],
    "Left": [make_note(392.00/2), make_note(440.00/2), make_note(493.88/2), make_note(523.25/2)]    
}

higher_note = {
    "Right": [make_note(349.23*2), make_note(329.63*2), make_note(293.66*2), make_note(261.63*2)],
    "Left": [make_note(392.00*2), make_note(440.00*2), make_note(493.88*2), make_note(523.25*2)] 
}

sharp_note = {
    "Right": [make_note(369.99), make_note(659.25), make_note(311.13), make_note(277.18)],
    "Left": [make_note(415.30), make_note(466.16), make_note(587.33), make_note(554.37)] 
}

note_name = {
    "Right": ["F", "E", "D", "C"],
    "Left": ["G", "A", "B", "high C"]
}

lower_note_name = {
    "Right": ["low F", "low E", "low D", "low C"],
    "Left" : ["low G", "low A", "low B", "C"]
}

higher_note_name = {
    "Right": ["high F", "high E", "high D", "high C"],
    "Left" : ["high G", "high A", "high B", "high high C"]   
}

sharp_note_name = {
    "Right": ["F#", "High E", "D#", "C#"],
    "Left": ["G#", "A#", "High D", "high C#"]
}

tip = [8, 12, 16, 20]
current_note = ""
margin = 0.01

def tune(sounds, names, ind, lab):
    sounds[lab][ind].play()
    was_bent[lab][ind] = True
    return names[lab][ind]

while True:
    x, photo = cap.read()
    if not x:
        break
    capflip = cv2.flip(photo, 1)
    capflip_convert = cv2.cvtColor(capflip, cv2.COLOR_BGR2RGB)

    mediapipe_photo = mp.Image(image_format=mp.ImageFormat.SRGB, data=capflip_convert)
    timestamp = time.monotonic_ns()//(10**6)
    detected_image = detector.detect_for_video(mediapipe_photo, timestamp)

    right_thumb_bent = False
    left_thumb_bent = False

    for h, hand in enumerate(detected_image.hand_landmarks):
        label = detected_image.handedness[h][0].category_name
        if label == "Right" and hand[4].x < hand[3].x:
            left_thumb_bent = True
        if label == "Left" and hand[4].x > hand[3].x:
            right_thumb_bent = True

    for h, hand in enumerate(detected_image.hand_landmarks):
        height, width, channels = capflip.shape
        label = detected_image.handedness[h][0].category_name
        for i in range(0, 4):
            if hand[tip[i]].y - hand[tip[i] - 2].y > margin and not was_bent[label][i]:
                if left_thumb_bent and right_thumb_bent:
                    current_note = tune(sharp_note, sharp_note_name, i, label)

                elif right_thumb_bent:
                    current_note = tune(higher_note, higher_note_name, i, label)                  
                
                elif left_thumb_bent:
                    current_note = tune(lower_note, lower_note_name, i, label)               

                else:                    
                    current_note = tune(note, note_name, i, label)
            
            if hand[tip[i]].y - hand[tip[i] - 2].y < - margin and was_bent[label][i]:
                was_bent[label][i] = False

        for point in hand:
            pixel_x = int(width*(point.x))
            pixel_y = int(height*(point.y))

            cv2.circle(capflip, (pixel_x, pixel_y), 5, (0, 255, 0), -1)

    cv2.putText(capflip, current_note, (280, 400), cv2.FONT_HERSHEY_SIMPLEX, 2, (187, 255, 68), 3)    
    cv2.imshow("Camera", capflip)
    k = cv2.waitKey(1)
    if k == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()