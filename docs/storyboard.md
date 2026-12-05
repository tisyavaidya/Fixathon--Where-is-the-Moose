# Video, storyboard and slides (track C)

**Target:** 2:45, 1080p MP4, screen recording plus voice-over.
**When:** record at H8 and edit by H10.5. Make a backup take at H6.

Every number in the video must be real. Bracketed numbers like `[X m]` are filled in from the app at H8.
No stand-in numbers: if the yellow STAND-IN banner is showing, the shot is not ready.

## Shot list

| Time | On screen (app state) | Voice-over (who) | Ready when |
|---|---|---|---|
| 0:00–0:15 | Field camera `000068`, clip **11-03 13:03 · 7 deer tracks** (`2ac6d215`), press **Play**. Frame only: zoom the browser so the photo fills the screen. | "Flox's camera sees six deer, but not where they are." (C) | now |
| 0:15–0:40 | Fisheye frame next to its undistorted version: trunks and the tree line straighten. Exported by geometry. | "First we teach the computer how this lens bends the world." (geometry) | G1, H2.5 |
| 0:40–1:05 | Deer boxes shrinking with distance, then the fitted height and tilt. Figure from geometry. | "Then the deer calibrate the camera: an animal's size tells us how far away it is." (geometry) | H7.5 |
| 1:05–1:40 | App, same field clip: slider from frame 0 to 59. Dots move on the map, the coloured paths grow, and the 90 % regions are on. Hover one dot for its distance. Then show the table below the map. | "Every box becomes a point on the map, with an honest error: small up close, large far away." (tracks) | real `geo.py` + `ellipses.geojson` |
| 1:40–2:05 | Viewshed on: the yellow fan is what the camera watches, darkest within 10 m. Roads on. If a real road alert fires, show the red banner and the dashed line. If none fires, say so honestly (see note). | "Deer [X] m from the road, approaching at [Y] m/s: exactly when a deterrent should act." (C) | H7.5 |
| 2:05–2:25 | Open "Accuracy: how much to trust the dots": geometry numbers, plus regions by distance band. | "Two cameras 36 m apart put the same tree within [X] m. Near the camera we are within [Y] m." (geometry) | `results/accuracy.json` |
| 2:25–2:45 | Density vision slide, then the credits frame. | "Distance, speed and watched area are what ecologists need to count animals per square kilometre. Every Flox camera can now provide them." (C) | H10 |

**Road alert note:** an alert needs a deer within 50 m of a road **and** moving towards it (at least 0.2 m/s).
The field deer graze about 50 m from Sättravägen, so it may or may not fire with the real geometry.
Never fake it. If no clip triggers it, show a deer's "road (m)" and "towards road (m/s)" columns, and say
"this deer is [X] m from the road and not approaching, so the deterrent stays off".

**Good clips (busiest first in each camera's list):**

| Camera | Clip | Why it works |
|---|---|---|
| Field `000068` | `2ac6d215` | Six deer at once (7 tracks) |
| Forest `000013` | `1b9933d6` | Day, 3 tracks, deer close to the camera: the most precise examples |
| Forest `000067` | `2d2962bb` | Day, 3 tracks, deer close to the camera |

## Recording

1. `python app/app.py`. After every push, turn on **Developer details** (bottom of Explore) and press **↻ Reload**.
2. Hide the browser's bookmarks bar, set zoom to 125 % and put the app in full screen.
3. Record with QuickTime: File → New Screen Recording. Record one take per shot.
4. Record the voice separately in a quiet corner (phone or headset), then lay it under the screen capture.
5. **Backup take at H6**, whatever state the app is in, in case it breaks later.
6. Export 1080p. Start the upload by H11 at the latest, using an unlisted YouTube link from a hotspot if needed. Test the link on a phone that is not logged in.

**Credits frame (last 3 s):**
> Clips, camera positions and boxes: Flox, Sättra Gård · Aerial imagery: Esri World Imagery
> (or Lantmäteriet, if we use their CC0 historical orthophoto) · Roads: © OpenStreetMap contributors (ODbL)

Before H8, confirm with Flox that the clips may be shown, and how to credit them.

## Slides (3–5)

1. **The problem.** A Flox camera sees deer but not where they are: a field frame with six boxes.
2. **How.** Fisheye lens model → camera pose from landmarks → every foot point on the map.
   Show one diagram: pixel → ray → ground.
3. **Result.** An app screenshot showing the map with tracks, regions and viewshed. Add one honest accuracy
   number by distance band.
4. **Density vision.** Title: "From pixels to populations."
   - Body: distance, speed and the watched area are the inputs ecologists use to estimate animals per km²
     without recognising individuals (camera-trap distance sampling and random-encounter models).
   - Each Flox camera already knows its watched area (the viewshed) and now measures distance and speed for every animal.
   - So a network of Flox cameras could report density, not just detections.
   - Visual: the viewshed fan with dots, shown as a fraction of 1 km².
5. **Team and credits.**
