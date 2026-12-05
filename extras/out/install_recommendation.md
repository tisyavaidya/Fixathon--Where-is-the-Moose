# Installation recommendation (simulated)

- Measure the heading when installing (landmarks or a compass sighting, ±2°). With only ±10° (our cameras today) the 90 % error passes 3 m by 9 m and 5 m by 16 m at any height or tilt: the sideways error grows with distance.
- Then mount at 3 m: under 3 m error up to 15 m and under 5 m up to 23 m. At Flox's usual 2 m: 13 m and 20 m; at 1 m: 12 m and 16 m.
- Tilt between 0 and 20° changes the usable range by at most 1 m: on flat ground with our lens it decides what is in view, not how accurate a dot is. Tilt it so the paths you care about are in the frame.
- Assumes flat ground, an animal straight ahead and our noise model (±3 px foot point, tilt ±0.5°, height ±10 %, 500 runs per point); slopes, occlusion and box errors above 3 px are not included.

Full grid: `install_table.csv`; curves: `install_error_vs_distance.png`.
