# Laser Eyes

Build a live face filter with Python, OpenCV, MediaPipe and NumPy. Aim red lasers by turning your head, open your mouth to make a puppy stick out its tongue, or inspect the 478 landmarks behind the effects.

## Try it on a Mac

Designed for Apple silicon Macs. macOS 15 or newer is recommended. You need a webcam and internet access for the first launch.

1. Install [Python 3 for macOS](https://www.python.org/downloads/macos/) if needed. Run `Install Certificates.command` in the Python folder under Applications if your installer includes it.
2. On this page, click **Code → Download ZIP**. Unzip it and keep the files together.
3. Open Terminal. Type `bash` followed by a space, drag `Run.command` into Terminal, then press Return.
4. Allow camera access when prompted. Click the camera window and press **Space** to reveal the dots.

The launcher uses uv to set up Python 3.12 and the dependencies inside the project folder. The first run downloads Google's [Face Landmarker model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task). Repeat step 3 to launch again.

If the camera won't open, quit other camera apps and check Terminal's camera permission under System Settings → Privacy & Security → Camera.

## Controls

| Key | Action |
| --- | --- |
| Space | Cycle through dots, wireframe, 3D mesh and lasers |
| D | Toggle the puppy filter and return to the previous view |
| B | Toggle the beams in laser mode |
| M | Switch between wireframe and lasers |
| C | Show the plain camera feed |
| Q or Escape | Quit |

## Follow one frame through the code

Open [laser_eyes.py](laser_eyes.py) and follow these seven steps.

1. **Capture.** In `main()`, OpenCV reads a webcam frame and flips it like a mirror.
2. **Detect.** `tracker()` loads MediaPipe once. Each call to `locate()` passes a frame to the model.
3. **Locate.** The model estimates 478 points. We convert x and y to pixels and scale relative depth by the image width.
4. **Visualize.** `show_tracking()` draws dots and edges. `show_depth()` rotates the points by 25 degrees. Brighter points are closer in that view.
5. **Aim.** The third column of the face transformation matrix gives the forward direction. We flip its vertical component because screen coordinates increase downward.
6. **Draw.** `render()` starts each beam at an iris center (468 and 473). `puppy()` uses the gap between lip landmarks 13 and 14 to extend the tongue.
7. **Repeat.** OpenCV displays the result, checks for a key press and reads the next frame.

Try changing `width = 4 * r` to `width = 2 * r` in `render()` and restarting to see how beam thickness changes.

The app processes frames locally. It does not identify people, record video or upload camera frames.
