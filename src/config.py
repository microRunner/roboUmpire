"""Physical constants and configuration for the indoor cricket LBW camera."""

from dataclasses import dataclass

FEET_TO_METERS = 0.3048
INCHES_TO_METERS = 0.0254


@dataclass
class SetupConfig:
    # Measured hallway geometry
    camera_to_stumps_m: float = 23.0 * FEET_TO_METERS   # 7.0104 m
    stump_height_m: float = 31.0 * INCHES_TO_METERS     # 0.7874 m
    ball_diameter_m: float = 0.067                      # Standard tennis ball ~6.7 cm
    camera_height_m: float = 0.05                       # Phone resting low on floor (~5 cm to lens)
    gravity_mps2: float = 9.81

    # Wood floor bounce restitution defaults (fallback when <3 post-bounce frames)
    default_restitution_y: float = 0.72
    default_restitution_z: float = 0.85

    # Processing resolution (scale factor from 1080x1920)
    # Using 0.5 (540x960) for fast detection/scanning, full res for precise measurement if needed
    work_width: int = 540
    work_height: int = 960

    @property
    def ball_radius_m(self) -> float:
        return self.ball_diameter_m / 2.0


DEFAULT_CONFIG = SetupConfig()
