"""Local webcam demo. Install mediapipe, numpy and opencv-contrib-python.
Space cycles dots / wireframe / depth / lasers. C shows camera. M toggles mesh view. D toggles puppy. B toggles beams. Q quits.
"""
from pathlib import Path
from time import monotonic
from urllib.request import urlopen

import cv2 as cv
import mediapipe as mp
import numpy as np

vision = mp.tasks.vision
URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def tracker():
    path = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
    if not path.exists():
        print("Downloading Google's face tracking model once...")
        path.parent.mkdir(exist_ok=True)
        with urlopen(URL, timeout=45) as response:
            data = response.read()
        path.with_suffix(".tmp").write_bytes(data)
        path.with_suffix(".tmp").replace(path)
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
        output_facial_transformation_matrixes=True,
        running_mode=vision.RunningMode.VIDEO, num_faces=1)
    return vision.FaceLandmarker.create_from_options(options)


def locate(model, frame, timestamp):
    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = model.detect_for_video(image, timestamp)
    if not result.face_landmarks or not result.facial_transformation_matrixes:
        return None, None
    h, w = frame.shape[:2]
    points = np.array([(p.x*w, p.y*h, p.z*w) for p in result.face_landmarks[0]], dtype=np.float32)
    # The third column points out of the face. Screen Y increases downward.
    forward = result.facial_transformation_matrixes[0][:3, 2]
    return points, np.array([forward[0], -forward[1]])


connections = vision.FaceLandmarksConnections
MESH = np.array(sorted({tuple(sorted((edge.start, edge.end)))
                        for edge in connections.FACE_LANDMARKS_TESSELATION}))
CONTOURS = np.array([(edge.start, edge.end) for edge in connections.FACE_LANDMARKS_CONTOURS])


DOTS, WIRE, DEPTH, LASERS, CAMERA = range(5)


def show_depth(frame, points):
    # MediaPipe Z is relative, in the same scale as X. Rotate 25 degrees
    # around the vertical axis to reveal the profile in orthographic view.
    h, w = frame.shape[:2]
    angle = np.deg2rad(25)
    c, s = np.cos(angle), np.sin(angle)
    xyz = points @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    xy = xyz[:, :2]
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    scale = min(np.array([w*.9, h*.78]) / np.maximum(np.ptp(xy, axis=0), 1))
    pixels = np.rint((xy-center)*scale + [w/2, h*.54]).astype(np.int32)
    z = xyz[:, 2]
    near = (z.max()-z) / max(float(np.ptp(z)), 1.)
    levels = np.rint(near[MESH].mean(axis=1)*15).astype(int)
    for level in range(16):
        edges = MESH[levels == level]
        if len(edges):
            color = (65+12*level, 29+14*level, 12+6*level)
            cv.polylines(frame, pixels[edges], False, color, 1, cv.LINE_AA)
    for index in np.argsort(near):
        value = float(near[index])
        cv.circle(frame, tuple(pixels[index]), 1, (95+160*value, 55+200*value, 40+180*value), -1, cv.LINE_AA)


def show_tracking(frame, points, direction, mode):
    cyan, pink, yellow = (255, 240, 75), (160, 70, 255), (35, 225, 255)
    if mode == DEPTH:
        frame.fill(0)
    if points is None:
        labels = [("Looking for a face", cyan)]
    elif mode == DEPTH:
        show_depth(frame, points)
        labels = [("3D mesh / estimated depth", cyan), ("Brighter = closer", (230, 230, 230))]
    elif mode == DOTS:
        for point in np.rint(points[:, :2]).astype(np.int32):
            cv.circle(frame, tuple(point), 3, (30, 30, 30), -1, cv.LINE_AA)
            cv.circle(frame, tuple(point), 2, cyan, -1, cv.LINE_AA)
        labels = [(f"{len(points)} landmark dots", cyan)]
    else:
        pixels = np.rint(points[:, :2]).astype(np.int32)
        overlay = frame.copy()
        cv.polylines(overlay, pixels[MESH], False, cyan, 1, cv.LINE_AA)
        cv.addWeighted(overlay, .38, frame, .62, 0, dst=frame)
        cv.polylines(frame, pixels[CONTOURS], False, cyan, 1, cv.LINE_AA)
        for point in pixels:
            cv.circle(frame, tuple(point), 1, (225, 255, 240), -1, cv.LINE_AA)
        for eye in pixels[[468, 473]]:
            cv.circle(frame, tuple(eye), 8, pink, 2, cv.LINE_AA)
            cv.circle(frame, tuple(eye), 2, pink, -1, cv.LINE_AA)
        nose = pixels[1]
        tip = nose + np.rint(direction * min(frame.shape[:2]) * .7).astype(np.int32)
        cv.circle(frame, tuple(nose), 4, yellow, -1, cv.LINE_AA)
        if np.linalg.norm(tip - nose) > 5:
            cv.arrowedLine(frame, tuple(nose), tuple(tip), yellow, 3, cv.LINE_AA, tipLength=.18)
        labels = [(f"{len(points)} landmarks", cyan), ("Iris centers", pink),
                  ("Head direction", yellow)]
    width = max(cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, .53, 1)[0][0] for label, _ in labels)
    cv.rectangle(frame, (12, 12), (width+56, 24 + len(labels)*25), (25, 21, 18), -1)
    for index, (label, color) in enumerate(labels):
        y = 35 + index*25
        cv.circle(frame, (28, y-5), 4, color, -1, cv.LINE_AA)
        cv.putText(frame, label, (42, y), cv.FONT_HERSHEY_SIMPLEX, .53, color, 1, cv.LINE_AA)


def render(frame, points, direction, mode, beams):
    if mode in (DOTS, WIRE, DEPTH):
        show_tracking(frame, points, direction, mode)
        return
    if points is None or mode == CAMERA:
        return
    eyes = points[[468, 473], :2]  # MediaPipe iris centers

    # Scale the light with the apparent size of the face.
    span = max(1., float(np.linalg.norm(eyes[1]-eyes[0])))
    r = max(2, round(.085*span))
    h, w = frame.shape[:2]
    light = np.zeros_like(frame)
    # Foreshorten near straight ahead so small movements don't flip full-length beams.
    offset = direction * (3 * max(w, h))
    width = 4 * r
    for eye in eyes:
        pos = tuple(eye.astype(int))
        if beams:
            end = tuple((eye+offset).astype(int))
            cv.line(light, pos, end, (0, 0, 255), width, cv.LINE_AA)
            cv.line(light, pos, end, (40, 58, 255), width//4, cv.LINE_AA)
        cv.circle(light, pos, r, (0, 12, 255), -1, cv.LINE_AA)
        cv.circle(light, pos, max(1,round(.65*r)), (85,105,255), -1, cv.LINE_AA)
    # Blur only the red channel at reduced resolution for inexpensive bloom.
    small = cv.resize(light[:,:,2], (max(1,w//4), max(1,h//4)), interpolation=cv.INTER_AREA)
    red = frame[:,:,2].copy()
    for sigma, gain in [(r*.18,1.5), (r*.52,2.6)]:
        glow = cv.resize(cv.GaussianBlur(small,(0,0),sigma),(w,h))
        cv.addWeighted(red,1,glow,gain,0,dst=red)
    frame[:,:,2] = red
    # Remove competing colors inside the beam, even against a bright background.
    for channel in (0, 1):
        frame[:, :, channel] = cv.subtract(frame[:, :, channel], light[:, :, 2])
    cv.add(frame, light, dst=frame)


def puppy(frame, points):
    """Draw in face-local coordinates, with 100 units between outer eye corners."""
    if points is None:
        return
    xy = points[:, :2]
    dx, dy = (xy[263] - xy[33]) / 100
    scale = np.hypot(dx, dy)
    if scale < .15:
        return
    axes = np.array([[dx, dy], [-dy, dx]])
    cocoa = (28, 41, 77)
    caramel = (61, 125, 202)
    cream = (164, 210, 247)

    def shape(anchor, vertices, color, side=1):
        # Round each corner twice for smooth flaps and a soft muzzle.
        v = np.array(vertices, dtype=float)
        for _ in range(2):
            edge = (np.roll(v, -1, axis=0) - v) * .25
            v = np.stack((v + edge, v + 3*edge), axis=1).reshape(-1, 2)
        pixels = np.rint(anchor + (v * [side, 1]) @ axes).astype(np.int32)
        cv.fillPoly(frame, [pixels], color, cv.LINE_AA)

    def oval(anchor, x, y, rx, ry, color):
        center = tuple(np.rint(anchor + [x, y] @ axes).astype(np.int32))
        radii = (max(1, round(rx*scale)), max(1, round(ry*scale)))
        cv.ellipse(frame, center, radii, float(np.degrees(np.arctan2(dy, dx))),
                   0, 360, color, -1, cv.LINE_AA)

    for side, index in [(-1, 54), (1, 284)]:
        root = xy[index]
        shape(root, [(-18,8),(-14,-21),(15,-35),(47,-17),(63,28),
                     (57,64),(33,74),(16,54),(8,13)], cocoa, side)
        shape(root, [(-15,4),(-10,-19),(14,-31),(44,-15),(59,28),
                     (54,60),(34,70),(19,52),(13,8)], caramel, side)
        shape(root, [(13,-12),(40,-8),(56,33),(48,65),(26,64),(17,37)],
              (40, 80, 146), side)
        shape(root, [(21,4),(40,11),(49,40),(39,58),(27,46)],
              (91, 134, 211), side)
        shape(root, [(-12,-6),(3,-28),(26,-24),(42,-9),(14,-14)],
              (105, 171, 238), side)

    mouth = (xy[13] + xy[14]) / 2
    opening = np.linalg.norm(xy[14] - xy[13]) / scale
    if opening > 5:
        length = min(73., 12 + (opening-5)*3)
        for inset, color in [(0, (54, 35, 145)), (2, (112, 94, 248))]:
            r = 15 - inset
            bottom = length - inset
            shape(mouth, [(-r,-2),(r,-2),(r+4,bottom-14),(r,bottom),
                          (-r,bottom),(-r-3,bottom-14)], color)
        shape(mouth, [(-2,0),(2,0),(1,length*.76)], (76, 53, 199))
        oval(mouth, 8, length*.6, 2, 4, (176, 173, 255))

    nose = xy[1]
    for side in (-1, 1):
        oval(nose, 10*side, 7, 15, 11, (82, 150, 216))
        oval(nose, 10*side, 6, 14, 10, cream)
        for x,y in [(10,7),(17,6),(14,11)]:
            oval(nose, x*side, y, 1, 1, cocoa)
    shape(nose, [(-19,-12),(19,-12),(16,0),(0,11),(-16,0)], (24, 26, 40))
    oval(nose, -4, -7, 7, 2, (123, 134, 154))
    for side in (-1, 1):
        oval(nose, side*9, -1, 4, 2, (7, 8, 14))


def main():
    title = "Laser eyes"
    mode, beams, last = LASERS, True, -1
    dog = False
    with tracker() as model:
        camera = cv.VideoCapture(0)
        try:
            print("Space: dots / wireframe / 3D / lasers | D: puppy | C: camera | M: mesh / lasers | B: toggle beams | Q: quit")
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise SystemExit("Camera unavailable. Allow camera access for your terminal and close other camera apps.")
                frame = cv.flip(frame,1)
                if frame.shape[1] > 1280:
                    scale = 1280/frame.shape[1]
                    frame = cv.resize(frame,None,fx=scale,fy=scale)
                last = max(last+1,int(monotonic()*1000))
                points, direction = locate(model,frame,last)
                if dog:
                    puppy(frame, points)
                else:
                    render(frame,points,direction,mode,beams)
                cv.imshow(title,frame)
                key = cv.waitKey(1) & 255
                if key in (27,ord('q'),ord('Q')) or cv.getWindowProperty(title,cv.WND_PROP_VISIBLE)<1:
                    break
                if key in (ord("d"), ord("D")):
                    dog = not dog
                if key in (32, ord("c"), ord("C"), ord("m"), ord("M")):
                    dog = False
                if key == 32:
                    mode = DOTS if mode == CAMERA else (mode+1)%4
                if key in (ord("c"), ord("C")):
                    mode = CAMERA
                if key in (ord('m'),ord('M')):
                    mode = LASERS if mode == WIRE else WIRE
                if key in (ord('b'),ord('B')):
                    beams = not beams
        finally:
            camera.release()
            cv.destroyAllWindows()


if __name__ == "__main__":
    main()
