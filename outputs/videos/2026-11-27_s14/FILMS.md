# Cerberus clips - 27 November 2026

Robot: the pipeline's canonical fused Go2 + ARX5 (arm stowed). House: GRScenes-100 home
`MV7J6NIKTKJZ2AABAAAAADQ8_usd`, doors open, scene collision.

Labels: JEPLO adapted = **fine-tuned in our simulation with the arm mass randomised**; JEPLO released = **authors' released checkpoint, zero-shot**; PPO = **trained by us, legs-only with the arm as a randomised payload**; SLAM = **run on the recorded simulated LiDAR stream, time-aligned**; grasp = **scripted, ground-truth object pose**. N is stated on every comparison.

## Clips present

- `02_adapted_chase_map`
- `03_adapted_chase_lidar`

## Chapters left out (clip missing - no older footage is substituted)

- `01_ppo_house_tour`
- `04_ppo_vs_jeplo`
- `05_route_wing`
- `06_slam_map_building`
- `07_limiter_ab`
- `08_map_planning`
- `09_released_vs_adapted`
- `10_pick_and_place_in_house`
- `11_pick_and_place_arm`
- `12_speed_sweep`

## Films

- `00_cerberus_showcase.mp4`: 0 s, 0 chapters (none)
- `00_cerberus_showcase_extended.mp4`: 0 s, 0 chapters (none)

## Rebuild both films from whatever is in this folder

```
python3 scripts/host/s14_films.py --folder /home/kevin/Documents/Projects/cerberus-robotics/outputs/videos/2026-11-27_s14
```

## On-screen rules applied here

- no stage chip bar anywhere; one small caption line and a small clock badge per chapter;
- no session number in any on-screen text (the date is the only date shown);
- title card: a hero shot of the robot from behind in the house, a soft gradient on one side with the title,
  the one-line description and the date; the film ends on the results card.
