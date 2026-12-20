# Model provenance

The robot assets under `vendor/genie_sim_robot_model/robots/genie/g2/` come
from the official AgiBot repository:

- Source: <https://github.com/AgibotTech/genie_sim_robot_model>
- Commit: `fb6de335f6a293605204a17608cf0b22b1fef6de` (2026-11-13, "fix(license):
  restore original Apache-2.0 terms")
- License: Apache-2.0 (see `LICENSE.genie_sim_robot_model` in this directory)
- Files copied: `robots/genie/g2/` (xacro sources, meshes, `robot.yml`,
  `overlays/`); all other robots in the upstream repository are omitted.
- Upstream README notes that the universal entry point is
  `xacro/robot.xacro`, and that the G2 crsB/swiftpicker variant is one of the
  Tier-1 maintained models.

## Variant and parameters used

`build/build_model.py` expands:

```text
robots/genie/g2/g2_crsB_swiftpicker.urdf.xacro
  inertia_source:=sysid
  arm=crsB
  lgripper=rgripper=swiftpicker
```

The upstream entry xacro hard-codes `collision_type="coarse"` for the torso and
arms; the build changes that to `collision_type="fine"` so MuJoCo gets the
convex-hull collision meshes.

The identified armature values injected into the MuJoCo model are copied from
`robots/genie/g2/overlays/g2_crsB.sysid-2026-09-22.yaml` under
`joints.*.armature` (they have no URDF representation). Damping and
frictionloss already round-trip through the sysid xacro.

## Local modifications (build scripts)

- COLLADA (`.dae`) visual meshes are converted to OBJ, split per material, and
  referenced from the URDF with `<material><color rgba=.../>`. MuJoCo 4.2.0
  cannot decode DAE directly.
- The URDF root gets a free joint named `root`; the robot root is static by
  default in MuJoCo's URDF importer.
- TCP sites `tcp_l` / `tcp_r` are added on `arm_{l,r}_link7` at local
  `[0.27, 0, 0]`, between the two finger pads.
- Collision geoms are group 3 (physics-only; MuJoCo hides group 3 by default), so
  rendering shows only the official visual meshes.  In the earlier renders the
  collision hulls were visible in group 0 and inherited the last visual's
  orange colour, producing large yellow/orange areas that are not part of the
  G2's visual appearance; the media was regenerated after this fix.
- The scene adds a floor, table, cube, lights, six cameras (three external
  plus the three official G2 RGB views), 32 position servos and a `home`
  keyframe.

## Camera calibration

The three RGB camera views (`head`, `hand_left`, `hand_right`) use the official
Genie Sim camera calibration, not a calibration from this machine:

- Source: `AgibotTech/genie_sim`, file
  `source/agent2act/examples/g2_llm_recipe.json`, block
  `rgb_camera_calibration` (commit
  `a2bbec0c0e2d05f7cb5c13c9a75bcbc16ea229be`, 2026-10-31; the example is
  labelled `g2_omnipicker`).
- Copied to [`assets/camera_calibration.json`](../assets/camera_calibration.json)
  with provenance metadata. The block gives, for each camera, `mount_frame`,
  `camera_to_mount` (a 4x4 pose of the camera in the mount frame) and OpenCV
  pinhole `intrinsics` including distortion.
- Mount frames: `head` -> `head_link3`, `hand_left` -> `arm_l_end_link`,
  `hand_right` -> `arm_r_end_link`. Our MJCF fuses both end links into
  `arm_{l,r}_link7`, so the build composes `camera_to_mount` with the fixed
  end-link joint (`xyz="0.09 0 0"`, `rpy="pi -pi/2 0"`).
- The product manual lists different native RGB-D resolutions/FOV for the
  physical head (1280x800) and wrist (1920x1080) RGB-D cameras. The example
  calibration is kept because its names, frames and observation shapes match
  Genie Sim / Agent2Act inputs (head 640x400, hand 1280x1056; videos use
  640x400 / 640x528).
- The MuJoCo renderer is an undistorted pinhole with the principal point at
  the image centre; the official distortion terms are retained in the JSON for
  downstream projection but are not rendered.
- The `home` keyframe also poses the 3-DoF head down toward the work area
  (`head_joint1=-0.35`, `head_joint3=0.47` rad), so the head camera sees the
  table; the arm home IK is unaffected.

