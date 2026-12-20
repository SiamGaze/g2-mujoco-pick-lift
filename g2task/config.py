"""Shared constants for the G2 pick-and-lift scene."""

from __future__ import annotations

import numpy as np

ROBOT_XML = "model/g2_robot.xml"
SCENE_XML = "model/scene_pick.xml"
KEYFRAME = "home"
CAMERA_CALIBRATION = "assets/camera_calibration.json"

# ---------------------------------------------------------------------------
# Scene geometry (metres)
# ---------------------------------------------------------------------------
BASE_Z = 0.04  # wheel radius (0.07) - wheel axle height (0.03) above base origin
TABLE_TOP = 0.75
TABLE_CENTER = (0.75, -0.05, TABLE_TOP / 2)
TABLE_HALF = (0.30, 0.28, TABLE_TOP / 2)
# Small open tray on the simple table.  The factory scene uses its handoff-table
# tray instead; tasks/pick_lift.py reads the tray position from sites.
TRAY_CENTER = (0.75, 0.0)
TRAY_HALF = (0.09, 0.065)
TRAY_WALL = 0.006
TRAY_HEIGHT = 0.06
TRAY_FLOOR = 0.005
CUBE_HALF = 0.025
CUBE_MASS = 0.15
CUBE_POS = (0.55, -0.18, TABLE_TOP + CUBE_HALF)

# ---------------------------------------------------------------------------
# Arm configuration
# ---------------------------------------------------------------------------
# The gripper approach is the wrist link's +x axis and the fingers open along
# its +/-y axis.  "fingers along x" = approach straight down, fingers close
# front-to-back along the world x axis.
R_GRASP = np.array(
    [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
    ]
)

# TCP (between the finger pads) targets, in world coordinates.
HOME_TCP = {
    "r": np.array([0.30, -0.35, 0.90]),
    "l": np.array([0.30, 0.35, 0.90]),
}

# Task waypoints for the right arm.
GRASP_Z = 0.79  # cube centre is 0.775; pads are ~7 cm long, so sit 15 mm high
PREGRASP_Z = GRASP_Z + 0.12
LIFT_Z = GRASP_Z + 0.15
TASK_TARGETS = {
    "pre": np.array([CUBE_POS[0], CUBE_POS[1], PREGRASP_Z]),
    "grasp": np.array([CUBE_POS[0], CUBE_POS[1], GRASP_Z]),
    "lift": np.array([CUBE_POS[0], CUBE_POS[1], LIFT_Z]),
}

# Gripper master joint: 0 = fully open, -0.91 = fully closed.
GRIPPER_OPEN = 0.0
GRIPPER_CLOSE = -0.55  # cube is 5 cm; nominal finger gap is 8.97 cm at 0 and
# 4.1 cm at -0.5, so the servo drives the gap ~1 cm inside the cube (preload).

# ---------------------------------------------------------------------------
# Camera views (official Genie Sim RGB camera calibration: head + 2 wrists)
# ---------------------------------------------------------------------------
VIEW_CAMERAS = ["head", "hand_left", "hand_right"]
# Video resolution used for the three view outputs (head matches its intrinsic
# size; hand videos are half the 1280x1056 intrinsic images, like Genie Sim's
# observation history).
VIEW_VIDEO_RES = {
    "head": (640, 400),
    "hand_left": (640, 528),
    "hand_right": (640, 528),
}
# Full intrinsic resolution for saved stills.
VIEW_FULL_RES = {
    "head": (640, 400),
    "hand_left": (1280, 1056),
    "hand_right": (1280, 1056),
}

# The home pose looks down at the pick area so the head camera sees the table.
# Values stay within the official G2 limits (head yaw +/-44 deg, pitch 0..27 deg).
HEAD_HOME = {
    "idx11_head_joint1": -0.35,
    "idx12_head_joint2": 0.0,
    "idx13_head_joint3": 0.47,
}

# ---------------------------------------------------------------------------
# Joint names / groups
# ---------------------------------------------------------------------------
ARM_JOINT_BASE = {"l": 21, "r": 61}


def arm_joint_names(side: str) -> list[str]:
    base = ARM_JOINT_BASE[side]
    return [f"idx{base + i}_arm_{side}_joint{i + 1}" for i in range(7)]


BODY_JOINTS = [f"idx0{i}_body_joint{i}" for i in range(1, 6)]
HEAD_JOINTS = [f"idx1{i}_head_joint{i}" for i in range(1, 4)]
LEFT_ARM_JOINTS = arm_joint_names("l")
RIGHT_ARM_JOINTS = arm_joint_names("r")
LEFT_GRIPPER_JOINT = "idx31_gripper_l_inner_joint1"
RIGHT_GRIPPER_JOINT = "idx71_gripper_r_inner_joint1"
STEERING_JOINTS = [
    "idx111_chassis_lwheel_front_joint1",
    "idx131_chassis_rwheel_front_joint1",
    "idx141_chassis_rwheel_rear_joint1",
    "idx121_chassis_lwheel_rear_joint1",
]
WHEEL_JOINTS = [
    "idx112_chassis_lwheel_front_joint2",
    "idx132_chassis_rwheel_front_joint2",
    "idx142_chassis_rwheel_rear_joint2",
    "idx122_chassis_lwheel_rear_joint2",
]

# Joints that get a position actuator.  Mimic followers are driven by the
# equality constraints emitted by MuJoCo's URDF parser.
POSITION_JOINTS = BODY_JOINTS + HEAD_JOINTS + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS + [
    LEFT_GRIPPER_JOINT,
    RIGHT_GRIPPER_JOINT,
] + STEERING_JOINTS + WHEEL_JOINTS

# Joint effort limits from the official URDF (Nm).
EFFORT = {
    **{n: 50.0 for n in BODY_JOINTS},
    **{n: 50.0 for n in HEAD_JOINTS},
    LEFT_GRIPPER_JOINT: 50.0,
    RIGHT_GRIPPER_JOINT: 50.0,
    **{n: 15.0 for n in STEERING_JOINTS},
    **{n: 8.0 for n in WHEEL_JOINTS},
}
for side_joints in (LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS):
    for name, effort in zip(side_joints, (110.0, 110.0, 70.0, 70.0, 19.0, 19.0, 19.0)):
        EFFORT[name] = effort

# Identified rotor / reflected armature (kg m^2) from the official sysid
# overlay `g2_crsB.sysid-2026-09-22.yaml`.  URDF cannot express armature, so it
# is injected into the MuJoCo model.  Without it the wrist joints are far too
# light for explicit position servos at a 2 ms timestep.
ARMATURE = {
    "idx21_arm_l_joint1": 1.51643658513,
    "idx22_arm_l_joint2": 1.50286458875,
    "idx23_arm_l_joint3": 0.56894429841,
    "idx24_arm_l_joint4": 0.571721931374,
    "idx25_arm_l_joint5": 0.286984147643,
    "idx26_arm_l_joint6": 0.287126732263,
    "idx27_arm_l_joint7": 0.284978370614,
    "idx61_arm_r_joint1": 1.55644600499,
    "idx62_arm_r_joint2": 1.55017654422,
    "idx63_arm_r_joint3": 0.576228196952,
    "idx64_arm_r_joint4": 0.587655301398,
    "idx65_arm_r_joint5": 0.287813029206,
    "idx66_arm_r_joint6": 0.285802770738,
    "idx67_arm_r_joint7": 0.292475889962,
}

# Position-servo gains (kp Nm/rad or N/m, kv Nms/rad).
GAINS = {
    **{n: (3000.0, 150.0) for n in BODY_JOINTS},
    **{n: (100.0, 10.0) for n in HEAD_JOINTS},
    **{n: (500.0, 30.0) for n in LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS},
    LEFT_GRIPPER_JOINT: (50.0, 5.0),
    RIGHT_GRIPPER_JOINT: (50.0, 5.0),
    **{n: (200.0, 20.0) for n in STEERING_JOINTS},
    **{n: (200.0, 20.0) for n in WHEEL_JOINTS},
}

# Target angle for the servo when simply holding / braking.
HOLD_TARGET = {
    **{n: 0.0 for n in BODY_JOINTS},
    **{n: HEAD_HOME[n] for n in HEAD_JOINTS},
    LEFT_GRIPPER_JOINT: GRIPPER_OPEN,
    RIGHT_GRIPPER_JOINT: GRIPPER_OPEN,
    **{n: 0.0 for n in STEERING_JOINTS},
    **{n: 0.0 for n in WHEEL_JOINTS},
}
