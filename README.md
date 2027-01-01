## What it does
- It reads the landmarks on your hands and each time you press a finger in the air, it plays a note of the piano.

## How it works
- OpenCV taps into the webcam
- Mediapipe pre-trained model detects and finds the landmarks in the image
- Program detects the press by relative positioning of the tip and the joints of each finger
- Sound is generated. Different sound is generated on bending different fingers

## How to run it

You need Python 3.9 to 3.14 and a webcam. The steps below are for Windows.

1. Download this repository and open a terminal in its folder.
2. Create and activate a virtual environment
3. Install the libraries:
   ```
   python -m pip install -r requirements.txt
   ```
4. Start the piano

Hold your hands upright with your palms facing the camera. Press `q` in the camera window to quit.

## Controls
- Left hand:
  - Index - F
  - Middle - E
  - Ring - D
  - Pinkie - C

- Right hand:
  - Index - G
  - Middle - A
  - Ring - B
  - Pinkie - High C

- Folding left thumb - One octave lower scale
- Folding right thumb - One octave higher scale
- Folding both thumbs simultaneously - sharp keys (with High E on left hand middle finger and High D on right hand ring finger):
- Left Hand:
  - Index - F#
  - Middle - High E
  - Ring - D#
  - Pinkie - C#

- Right Hand:
  - Index - G#
  - Middle - A#
  - Ring - High D
  - Pinkie - High C#

- 'q' to close the webcam