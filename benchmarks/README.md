# Reading the six trial records

Each row identifies a run and its recorded outcome. T3 has no layout identifier. The six complete runs cover five workstation scenarios.

- `trials.csv` reproduces the wall time, peak lift, current model response count and peak loaded cup tilt. Empty tilt cells refer to a highlighter and a plate.
- `trials.json` adds recorded ASR turns, decision fields, phase snapshots, individual response durations and the closing physical observations. T2 includes the yellow marker’s starting and ending XYZ coordinates in millimetres and their Euclidean distance under `distractor_displacement_mm`. T3 uses the selected skill list under `skills`. T5 includes a route event and a spoken clearance instruction. Its whiteboard moves through scripted human intervention.
- The wall clock includes initialization and current waits. T1, T2, T4 and T5 reuse earlier interaction records. The nine response durations come from the selected rows of the model call ledger, rounded to milliseconds. They total 75.78 s.
- Peak lift and peak loaded cup tilt (0.360–0.373°) come from the 60 Hz per-tick archived physics trace in `motion.csv`. The online evaluation hook checks stability at 10 Hz (every 6 ticks). Its final 21 observations span 120 ticks. Z is the object's origin height. T3 also records banana support inside the plate.
- The viewer embeds the JSON and loads paired JPEGs indexed by zero-based trial order, phase and camera. The verifier checks consistency with the table, frame availability and each release observation.

## Earlier timeout

An early direct blue-mug trial timed out before delivery. In the hybrid T1 recording, calibrated skills perform the motion and the current run uses one model response. Earlier clarification and memory turns are visible separately. The timeout is a diagnostic from development under different conditions and stays outside the six records.

## Recomputing the measurements

`motion.csv` contains one row per recorded physics tick. Numeric fields accept decimal or scientific notation. Subtract the first object height from its peak and convert metres to millimetres. T3 tracks the plate throughout and the banana separately through placement on the plate. The banana pickup value excludes later travel on the raised plate. Quaternion columns use WXYZ order and cover loaded cup transport only. Each release window in `trials.json` includes measured poses. The verifier compares them with the final pose using limits of 5 mm and 0.05 rad for each body.

## Motion and navigation figures

The supplemental files contain numerical fields from the archived simulation logs. The three original benchmark files are unchanged.

- `kinematics.csv` stores measured base XY coordinates in metres at 60 Hz for T1, T2, both T4 layouts and T5. Each of the 30,559 rows matches the case, tick and source object height in `motion.csv`. T2 also supplies pink XY and yellow XYZ in metres. Combine pink XY with the recorded Z. Compute the yellow displacement relative to `start_xyz_mm` in the trial JSON. Base speed at step t is 60 times the Euclidean distance between consecutive XY samples.
- `maps.json` records XY rectangles in metres, projected collision bounds with 25 mm clearance, and the archived outbound and return waypoints. The T4 geometry comes from the corresponding layout checks. The T5 initial map includes the whiteboard. Shift its X bounds by `offset_m` for the first feasible plan at step 219. The figure builder checks the initial blockage and recomputes each outbound route with the repository planner.
- Figure 5 partitions wall time at the initial scene observation, start of loaded transport and docking. The last segment includes placement and the remainder of the run. Tilt is plotted only where loaded quaternions exist. The dots mark the 21 release observations for each mug run.
