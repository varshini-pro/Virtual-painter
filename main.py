"""
virtual_painter.py
Air-drawing / Virtual Painter using MediaPipe + OpenCV.

Controls:
 - Draw: index finger up (tip id 8). Move to draw.
 - Color selection: put index+middle fingers up and touch a palette rectangle near top of the frame.
 - Clear canvas: press 'c'
 - Save image: press 's' (saves to snapshot_TIMESTAMP.png)
 - Quit: press 'q'
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import math
from datetime import datetime

# ----- Configuration -----
CAM_WIDTH = 1280
CAM_HEIGHT = 720

# Colors for palette (BGR)
PALETTE = [
    (0, 0, 0),         # Black (eraser default color but we'll treat specially)
    (0, 0, 255),       # Red
    (0, 255, 0),       # Green
    (255, 0, 0),       # Blue
    (0, 255, 255),     # Yellow
    (255, 0, 255),     # Magenta
    (255, 255, 255),   # White
]

PALETTE_NAMES = ["Eraser", "Red", "Green", "Blue", "Yellow", "Magenta", "White"]

# Palette rectangle size and position
PALETTE_Y = 10
PALETTE_H = 70
PALETTE_ITEM_W = 120
PALETTE_MARGIN = 10

# Drawing thickness
DRAW_THICKNESS = 12
ERASER_THICKNESS = 60

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Utility functions
def distance(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

def finger_status(hand_landmarks, image_shape):
    """
    Returns which fingers are up based on simple y-coordinate comparison:
    - thumb : uses x coordinate comparison (not very robust but sufficient)
    - index, middle, ring, pinky : compare tip y vs pip y
    """
    h, w = image_shape
    lm = hand_landmarks.landmark

    # Landmark indices
    tips = [4, 8, 12, 16, 20]
    pip = [2, 6, 10, 14, 18]  # using MCP/PIP mix given orientation variations

    fingers = []
    # Thumb: compare x for left/right hand; we assume right-hand input in front camera typical
    if lm[tips[0]].x < lm[pip[0]].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other 4 fingers: tip y < pip y => finger up (coordinate system: y increases downward)
    for i in range(1, 5):
        if lm[tips[i]].y < lm[pip[i]].y:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers  # list of 5 ints 0/1

# Main
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)

    canvas = np.zeros((CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8)  # drawing canvas

    current_color = PALETTE[1]  # default Red
    color_idx = 1
    prev_x, prev_y = None, None
    drawing = False

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5
    ) as hands:

        last_time = time.time()
        fps = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)  # mirror
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            # Draw palette UI at top
            frame = draw_palette(frame, color_idx)

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                h, w, _ = frame.shape
                # convert normalized to pixel coords
                lm = hand_landmarks.landmark
                index_fingertip = (int(lm[8].x * w), int(lm[8].y * h))
                middle_fingertip = (int(lm[12].x * w), int(lm[12].y * h))

                fingers = finger_status(hand_landmarks, (h, w))

                # Gesture detection:
                # - If index up and middle down => draw
                # - If index up and middle up => selection mode (choose color)
                if fingers[1] == 1 and fingers[2] == 0:
                    # Drawing mode
                    drawing = True
                    x, y = index_fingertip

                    # initialize prev
                    if prev_x is None:
                        prev_x, prev_y = x, y

                    # draw line on canvas
                    thickness = ERASER_THICKNESS if color_idx == 0 else DRAW_THICKNESS
                    cv2.line(canvas, (prev_x, prev_y), (x, y), current_color, thickness)
                    prev_x, prev_y = x, y

                    # show current drawing point on frame
                    cv2.circle(frame, (x, y), 8, current_color, cv2.FILLED)

                elif fingers[1] == 1 and fingers[2] == 1:
                    # Selection mode: use index finger position to pick palette item
                    prev_x, prev_y = None, None
                    drawing = False
                    ix, iy = index_fingertip
                    # check if near top palette area
                    if PALETTE_Y <= iy <= PALETTE_Y + PALETTE_H:
                        # compute which item: left side margin then items
                        # item x positions:
                        for i in range(len(PALETTE)):
                            x0 = PALETTE_MARGIN + i * (PALETTE_ITEM_W + PALETTE_MARGIN)
                            x1 = x0 + PALETTE_ITEM_W
                            if x0 <= ix <= x1:
                                color_idx = i
                                current_color = PALETTE[i]
                                # small feedback: draw thicker border around selected
                                cv2.rectangle(frame, (x0, PALETTE_Y),
                                              (x1, PALETTE_Y + PALETTE_H),
                                              (255, 255, 255), 4)
                                break

                    # show small circle for pointer
                    cv2.circle(frame, (ix, iy), 10, current_color, 2)

                else:
                    # No drawing or selection — reset
                    prev_x, prev_y = None, None
                    drawing = False

            else:
                prev_x, prev_y = None, None
                drawing = False

            # Merge canvas onto frame (preserve the frame content)
            # using weighted addition to keep canvas opaque: overlay non-black
            mask = canvas.astype(bool)
            frame[mask] = cv2.addWeighted(frame, 0.0, canvas, 1.0, 0)[mask]

            # FPS counter
            now = time.time()
            fps = 0.9*fps + 0.1*(1/(now-last_time)) if (now-last_time)>0 else fps
            last_time = now
            cv2.putText(frame, f'FPS: {int(fps)}', (10, CAM_HEIGHT-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

            cv2.imshow('Virtual Painter', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                canvas = np.zeros_like(canvas)
            elif key == ord('s'):
                # save snapshot (frame with drawing)
                snapshot = frame.copy()
                # overlay canvas fully (in case small differences)
                mask = canvas.astype(bool)
                snapshot[mask] = canvas[mask]
                filename = f'snapshot_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
                cv2.imwrite(filename, snapshot)
                print(f'Saved {filename}')

    cap.release()
    cv2.destroyAllWindows()

def draw_palette(frame, selected_idx):
    """Draws the color palette UI at top of the frame and returns frame."""
    h, w, _ = frame.shape
    x = PALETTE_MARGIN
    for i, color in enumerate(PALETTE):
        x0 = x + i * (PALETTE_ITEM_W + PALETTE_MARGIN)
        y0 = PALETTE_Y
        x1 = x0 + PALETTE_ITEM_W
        y1 = y0 + PALETTE_H

        # rectangle background
        cv2.rectangle(frame, (x0, y0), (x1, y1), (50,50,50), -1)  # dark bg for contrast

        # color swatch circle in center
        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2
        r = min(PALETTE_ITEM_W, PALETTE_H) // 4

        # if eraser (index 0), draw eraser icon (a white rectangle)
        if i == 0:
            # draw an 'eraser' box
            cv2.rectangle(frame, (cx-25, cy-15), (cx+25, cy+15), (200,200,200), -1)
            cv2.putText(frame, 'E', (cx-12, cy+8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
        else:
            cv2.circle(frame, (cx, cy), r, color, -1)

        # label
        label = PALETTE_NAMES[i]
        cv2.putText(frame, label, (x0+8, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230,230,230), 1)

        # highlight border if selected
        if i == selected_idx:
            cv2.rectangle(frame, (x0, y0), (x1, y1), (255,255,255), 4)

    # tiny instruction text
    cv2.putText(frame, 'Index finger = draw | Index+middle = select color', (10, PALETTE_Y+PALETTE_H+25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220,220,220), 1)
    return frame

if __name__ == '__main__':
    main()
