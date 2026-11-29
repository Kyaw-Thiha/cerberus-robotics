# Planner comparison (harness, not simulator)

Capabilities: `jeplo` (response source: see configs/capabilities). N = 200 seeded start-goal pairs per map.
Map source: ground_truth for house / house_b (real GRScenes house grid, two crops; doors from the grid-gap fallback detector, which has false positives) and synthetic maps for corridor_house / open_room.
success = plan found AND the chain reaches the goal (within 0.35 m) without the real 0.604 x 0.324 m rectangle touching an occupied cell. Rotations = rotate-in-place corners in the plan. Stops, heading jitter and time are measured on the executed run. Door crossings count planned crossings (attempted) and executed ones; doors on house maps come from the fallback detector.

| map | variant | success | collision | plan ok | length m | min clr m | rot | stops | doors ok/att | plan s | jitter rad/s² | time s | gap tick frac |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| house | astar_circle_0.25 | 38% | 62% | 100% | 3.4 | 0.23 | 6.0 | 4.7 | 0/0 | 0.01 | 0.13 | 12 | 0.000 |
| house | astar_circle_0.32 | 0% | 0% | 0% | nan | nan | nan | nan | 0/0 | 0.00 | nan | nan | nan |
| house | astar_circle_0.40 | 0% | 0% | 0% | nan | nan | nan | nan | 0/0 | 0.00 | nan | nan | nan |
| house | lattice_hull | 0% | 0% | 0% | nan | nan | nan | nan | 0/0 | 0.33 | nan | nan | nan |
| house | lattice_hull_no_doors | 0% | 0% | 0% | nan | nan | nan | nan | 0/0 | 0.10 | nan | nan | nan |
| house | astar_se2_simple | 0% | 0% | 0% | nan | nan | nan | nan | 0/0 | 0.03 | nan | nan | nan |
| house | s15_chain(circle0.25+slewed) | 0% | 100% | 100% | 1.2 | 0.21 | 6.0 | 0.0 | 0/0 | 0.01 | 0.33 | 4 | 1.000 |
| house_b | astar_circle_0.25 | 76% | 22% | 98% | 7.4 | 0.24 | 4.1 | 4.4 | 146/203 | 0.02 | 0.07 | 20 | 0.000 |
| house_b | astar_circle_0.32 | 16% | 0% | 16% | 6.1 | 0.30 | 2.5 | 3.5 | 27/27 | 0.01 | 0.07 | 16 | 0.000 |
| house_b | astar_circle_0.40 | 2% | 0% | 2% | 2.3 | 0.39 | 1.3 | 2.3 | 0/0 | 0.01 | 0.08 | 6 | 0.000 |
| house_b | lattice_hull | 94% | 4% | 98% | 8.4 | 0.21 | 7.0 | 7.0 | 197/206 | 0.64 | 0.10 | 24 | 0.000 |
| house_b | lattice_hull_no_doors | 94% | 3% | 98% | 8.4 | 0.21 | 7.0 | 7.0 | 198/206 | 0.34 | 0.10 | 24 | 0.000 |
| house_b | astar_se2_simple | 94% | 3% | 98% | 9.1 | 0.24 | 7.6 | 7.7 | 206/212 | 0.13 | 0.11 | 28 | 0.000 |
| house_b | s15_chain(circle0.25+slewed) | 7% | 90% | 98% | 2.6 | 0.24 | 4.1 | 0.0 | 10/203 | 0.03 | 0.21 | 7 | 1.000 |
| corridor_house | astar_circle_0.25 | 26% | 74% | 100% | 3.6 | 0.28 | 4.8 | 2.6 | 59/343 | 0.04 | 0.06 | 10 | 0.000 |
| corridor_house | astar_circle_0.32 | 9% | 0% | 9% | 3.1 | 0.61 | 0.0 | 1.0 | 0/0 | 0.02 | 0.00 | 5 | 0.000 |
| corridor_house | astar_circle_0.40 | 9% | 0% | 9% | 3.1 | 0.61 | 0.0 | 1.0 | 0/0 | 0.02 | 0.00 | 5 | 0.000 |
| corridor_house | lattice_hull | 95% | 5% | 100% | 8.8 | 0.24 | 7.3 | 7.4 | 325/344 | 0.70 | 0.11 | 26 | 0.000 |
| corridor_house | lattice_hull_no_doors | 72% | 28% | 100% | 6.5 | 0.25 | 6.3 | 5.2 | 228/335 | 0.62 | 0.11 | 18 | 0.000 |
| corridor_house | astar_se2_simple | 84% | 16% | 100% | 8.1 | 0.26 | 6.9 | 6.8 | 286/345 | 0.24 | 0.12 | 23 | 0.000 |
| corridor_house | s15_chain(circle0.25+slewed) | 9% | 91% | 100% | 1.6 | 0.28 | 4.8 | 0.0 | 0/343 | 0.04 | 0.20 | 5 | 1.000 |
| open_room | astar_circle_0.25 | 100% | 0% | 100% | 4.0 | 0.42 | 0.5 | 1.4 | 0/0 | 0.01 | 0.02 | 7 | 0.000 |
| open_room | astar_circle_0.32 | 100% | 0% | 100% | 4.3 | 0.45 | 0.8 | 1.8 | 0/0 | 0.01 | 0.03 | 8 | 0.000 |
| open_room | astar_circle_0.40 | 100% | 0% | 100% | 4.4 | 0.50 | 1.0 | 2.0 | 0/0 | 0.01 | 0.04 | 9 | 0.000 |
| open_room | lattice_hull | 100% | 0% | 100% | 4.0 | 0.41 | 2.5 | 2.6 | 0/0 | 0.17 | 0.08 | 8 | 0.000 |
| open_room | lattice_hull_no_doors | 100% | 0% | 100% | 4.0 | 0.41 | 2.5 | 2.6 | 0/0 | 0.16 | 0.08 | 8 | 0.000 |
| open_room | astar_se2_simple | 100% | 0% | 100% | 4.7 | 0.43 | 3.6 | 4.1 | 0/0 | 0.08 | 0.13 | 12 | 0.000 |
| open_room | s15_chain(circle0.25+slewed) | 86% | 14% | 100% | 3.5 | 0.42 | 0.5 | 0.0 | 0/0 | 0.00 | 0.05 | 10 | 0.998 |
