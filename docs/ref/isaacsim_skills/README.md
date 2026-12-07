# Isaac Sim 6.2.0 agent skills (vendored)

Verbatim copies of the agent skills NVIDIA ships with Isaac Sim 6.2.0, limited to the
five skills that cover the topics we asked for: URDF robot import, collision and
physics configuration, articulation drives, contact and solver settings, and sensors.

## Provenance

- Source repository: <https://github.com/isaac-sim/IsaacSim>
- Tree: `skills/`
- Tag: `v6.2.0`
- Commit: `74a9356b20250dd60337d90b4b4d913c9454d32b`
- Retrieved: 2026-12-07 (raw files from `raw.githubusercontent.com/isaac-sim/IsaacSim/v6.2.0/`)
- Upstream catalog page: <https://docs.isaacsim.omniverse.nvidia.com/latest/development_tools/agent_skills.html>
- Upstream skill index: <https://github.com/isaac-sim/IsaacSim/blob/v6.2.0/skills/SKILLS.md>

## License and redistribution

The Isaac Sim repository is licensed **Apache-2.0** (`LICENSE` at the tag; fetched copy in
`LICENSE-IsaacSim.txt`). Every vendored `SKILL.md` also carries `license: Apache-2.0` in
its YAML frontmatter. Redistribution inside this repository is therefore permitted,
provided the license and attribution are retained. The files are copied **unmodified**;
do not edit them here (edit upstream or add a separate note elsewhere).

## Skills copied

| Folder | Upstream skill | Covers |
|---|---|---|
| `urdf-mjcf-to-usd-conversion/` | `urdf-mjcf-to-usd-conversion` | URDF/MJCF to USD import, importer options, collision and joint configuration during import |
| `physics-simulation/` | `physics-simulation` | Rigid bodies, colliders, contact materials, joint drives and drive modes (`force`/`acceleration`), solver iteration counts, PhysX vs Newton |
| `usd-articulation/` | `usd-articulation` | Articulation roots, joint hierarchies, multi-arm assembly, validation |
| `isaac-sim-sensor/` | `isaac-sim-sensor` | RTX and physics sensors: RGB/depth/segmentation cameras, LiDAR, IMU, contact sensors |
| `isaac-camera/` | `isaac-camera` | USD camera setup, render products, intrinsics, lens distortion |

Each folder holds the upstream `SKILL.md` plus the local files the skill links to
(`scripts/`, `examples.md`) so references do not dangle. All were fetched from the same
tag.

## How an omp agent uses these

omp discovers skills as directories containing `SKILL.md` with `name` and `description`
frontmatter. Point `skills.customDirectories` at this directory (user or project config):

```yaml
skills:
  customDirectories:
    - /home/kevin/Documents/Projects/cerberus-m/docs/ref/isaacsim_skills
```

Without that setting the files are still readable directly (`docs/ref/isaacsim_skills/<skill>/SKILL.md`).

## Integrity

SHA-256 of every file except this README and `LICENSE-IsaacSim.txt`:

```
2cedb6f77f7f62fef101f15e8fb6882ba3ec2fa655f2f00e8fd8e484454cfcff  isaac-camera/SKILL.md
61b5690b1fbbef43be9c7f65610a7e8e79fca0f53241716a230425825aa7f7e0  isaac-sim-sensor/SKILL.md
18e989c6f0510659986caceb1e2911078f1f494a372b9a2b31320a5f9b171746  isaac-sim-sensor/scripts/attach_lidar_imu.py
a43603aa64b8474bb0f17eb59d750fb4adff76aef46587e7bde6cbea2eff2546  isaac-sim-sensor/scripts/create_camera_sensor.py
b10c0cc47216ec3cb899811d6aba21577cb2e46d379b2e54aa05e91619f843f2  isaac-sim-sensor/scripts/lidar_gmo_writer.py
731d4bf666fa0a399acb1e063c34cd247030b4d8055a1ebcc17790187760c51b  physics-simulation/SKILL.md
8557c2ea2723234223443ecfad96181115700893ec61a471ade8418959eefbd5  physics-simulation/examples.md
7d192ba8d11187a654de07fe193ef2173fc7e70eabf01fed613785e4c38b4309  physics-simulation/scripts/prim_physics_setup.py
ebb9d29e338cfc72dee5bf4e4e341b09cd205b212935578c266c212d371e562e  urdf-mjcf-to-usd-conversion/SKILL.md
25700942603277de3c32bbc1d5cd897781c83e312eb59a02d64b01de966f0d40  urdf-mjcf-to-usd-conversion/scripts/urdf_importer_ros.py
4355828c26ac25a6ff1d6045f0f1ed2ab137112281958f55524f870ca24b0752  usd-articulation/SKILL.md
aa3b16b42128355020d6152e4e7c54041dd311f9d239dd3eed4714302dfe9fc3  usd-articulation/scripts/apply_robot_schema.py
6bb31114986a21ee50d1ca188bc06efe1b00919e0381db709eb9d782730d6217  usd-articulation/scripts/multi_arm_assembly.py
54ab4d6a45e4b126f20b23b59bb4c64cecde95c99b43e7136c209516e583a72c  usd-articulation/scripts/validate_articulation.py
```

## Not copied

The upstream `skills/` tree at v6.2.0 has 40+ skills (rendering, ROS 2, navigation,
synthetic data, profiling, validators, and so on). Only the five above were requested;
fetch more from the same tag with the same raw URL pattern.
