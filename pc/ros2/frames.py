"""ROS 2 frame names and the camera body -> optical rotation.

The point cloud and rectified images are produced in the optical convention:
x right, y down, z forward.  The camera body frame is the REP-103 convention:
x forward, y left, z up.  A cloud in optical coordinates must not be labelled
``camera_left``; doing so makes RViz/Nav2 apply the wrong rotation.
"""
from __future__ import annotations


CAMERA_BODY_FRAME = "camera_left"
CAMERA_OPTICAL_FRAME = "camera_left_optical"

# Quaternion (x, y, z, w) rotating body coordinates into optical coordinates.
# It maps body x -> optical z, body y -> optical -x, body z -> optical -y.
BODY_TO_OPTICAL_QUATERNION = (0.5, -0.5, 0.5, 0.5)

# The static transform is parent=body, child=optical, so it stores the inverse.
OPTICAL_TO_BODY_QUATERNION = (-0.5, 0.5, -0.5, 0.5)


def optical_static_args(body_frame: str = CAMERA_BODY_FRAME,
                        optical_frame: str = CAMERA_OPTICAL_FRAME) -> list[str]:
    """Arguments for tf2_ros static_transform_publisher (quaternion form)."""
    qx, qy, qz, qw = (str(v) for v in OPTICAL_TO_BODY_QUATERNION)
    return ["0", "0", "0", qx, qy, qz, qw, body_frame, optical_frame]
