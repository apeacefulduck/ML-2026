"""Top-down track_v2 generator and virtual A4Tech PK-925H perspective camera."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class TrackConfig:
    """Physical dimensions (in meters) and visual style matching track_v2 (compact sharp-curve layout)."""

    straight_len_m: float = 1.05
    curve_radius_m: float = 0.46
    lane_width_m: float = 0.50
    tape_width_m: float = 0.040
    pixels_per_meter: int = 360
    margin_m: float = 0.55

    # Visual colors (BGR) calibrated from data/lane/track_v2/raw frames
    road_bgr: Tuple[int, int, int] = (72, 74, 70)
    tape_bgr: Tuple[int, int, int] = (232, 234, 232)
    outer_bgr: Tuple[int, int, int] = (205, 212, 218)
    horizon_bgr: Tuple[int, int, int] = (152, 156, 158)


@dataclass
class CameraConfig:
    """Virtual camera intrinsics and mounting pose on the RC car."""

    width: int = 1280
    height: int = 720
    mount_height_m: float = 0.165
    mount_forward_m: float = 0.10
    pitch_deg: float = 21.0
    hfov_deg: float = 72.0
    horizon_frac: float = 0.14
    add_sensor_noise: bool = True


@dataclass
class ObstacleBox:
    """Axis-aligned or circular obstacle placed on the track for VL53L0X testing."""

    x_m: float
    y_m: float
    radius_m: float = 0.11


class TrackWorld:
    """Renders track_v2 top-down map, virtual 1280x720 camera frames, and ToF raycasts."""

    def __init__(self, track_cfg: Optional[TrackConfig] = None, cam_cfg: Optional[CameraConfig] = None) -> None:
        self.track = track_cfg or TrackConfig()
        self.cam = cam_cfg or CameraConfig()

        # Total world bounds in meters
        half_w = self.track.straight_len_m / 2.0 + self.track.curve_radius_m + self.track.lane_width_m / 2.0 + self.track.margin_m
        half_h = self.track.curve_radius_m + self.track.lane_width_m / 2.0 + self.track.margin_m
        self.world_w_m = 2.0 * half_w
        self.world_h_m = 2.0 * half_h
        self.origin_x_m = half_w
        self.origin_y_m = half_h

        self.map_w = int(round(self.world_w_m * self.track.pixels_per_meter))
        self.map_h = int(round(self.world_h_m * self.track.pixels_per_meter))

        self.centerline_pts = self._sample_stadium_centerline(n_per_seg=120)
        self.base_map_bgr = self._render_base_map()
        self._cam_ground_pts = self._precompute_camera_ground_rays()

    def _sample_stadium_centerline(self, n_per_seg: int = 120) -> np.ndarray:
        """Sample a closed stadium (rounded-rectangle) centerline in world meters."""
        hs = self.track.straight_len_m / 2.0
        r = self.track.curve_radius_m
        pts: List[Tuple[float, float]] = []

        # Bottom straight (left -> right)
        for t in np.linspace(-hs, hs, n_per_seg, endpoint=False):
            pts.append((float(t), -r))
        # Right semicircle (-pi/2 -> +pi/2)
        for a in np.linspace(-math.pi / 2.0, math.pi / 2.0, n_per_seg, endpoint=False):
            pts.append((hs + r * math.cos(a), r * math.sin(a)))
        # Top straight (right -> left)
        for t in np.linspace(hs, -hs, n_per_seg, endpoint=False):
            pts.append((float(t), r))
        # Left semicircle (+pi/2 -> 3*pi/2)
        for a in np.linspace(math.pi / 2.0, 1.5 * math.pi, n_per_seg, endpoint=False):
            pts.append((-hs + r * math.cos(a), r * math.sin(a)))

        return np.array(pts, dtype=np.float32)

    def world_to_map_px(self, x_m: float, y_m: float) -> Tuple[float, float]:
        """Convert world meters (origin at center, +Y up) to top-down map pixel coords."""
        px = (x_m + self.origin_x_m) * self.track.pixels_per_meter
        py = (self.origin_y_m - y_m) * self.track.pixels_per_meter
        return px, py

    def _pts_to_map_px(self, pts_m: np.ndarray) -> np.ndarray:
        """Vectorized world meters -> integer OpenCV polygon points."""
        px = np.empty_like(pts_m, dtype=np.int32)
        px[:, 0] = np.round((pts_m[:, 0] + self.origin_x_m) * self.track.pixels_per_meter).astype(np.int32)
        px[:, 1] = np.round((self.origin_y_m - pts_m[:, 1]) * self.track.pixels_per_meter).astype(np.int32)
        return px

    def _offset_closed_curve(self, pts: np.ndarray, offset_m: float) -> np.ndarray:
        """Offset closed centerline outward (+) or inward (-) along local normals."""
        prev_pts = np.roll(pts, 1, axis=0)
        next_pts = np.roll(pts, -1, axis=0)
        tangents = next_pts - prev_pts
        norms = np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-8
        tangents = tangents / norms
        # Outward normal for CCW loop: (ty, -tx)
        normals = np.stack([tangents[:, 1], -tangents[:, 0]], axis=1)
        return pts + normals * offset_m

    def _render_base_map(self) -> np.ndarray:
        """Pre-render high-resolution top-down track_v2 surface texture."""
        img = np.full((self.map_h, self.map_w, 3), self.track.outer_bgr, dtype=np.uint8)

        # Subtle floor texture outside the track (resembling light carpet/tiles)
        rng = np.random.default_rng(42)
        noise = rng.integers(-6, 7, size=(self.map_h, self.map_w, 1), dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        ppm = self.track.pixels_per_meter
        road_total_w = int(round((self.track.lane_width_m + self.track.tape_width_m * 2.0) * ppm))
        center_px = self._pts_to_map_px(self.centerline_pts).reshape((-1, 1, 2))

        # Draw charcoal cardboard road surface
        cv2.polylines(img, [center_px], isClosed=True, color=self.track.road_bgr, thickness=road_total_w, lineType=cv2.LINE_AA)

        # Draw subtle cardboard seam lines across the track (realistic detail seen in track_v2)
        seam_color = (56, 58, 55)
        for sx_m in (-0.35, 0.35):
            p1 = tuple(int(v) for v in self.world_to_map_px(sx_m, self.track.curve_radius_m + self.track.lane_width_m * 0.52))
            p2 = tuple(int(v) for v in self.world_to_map_px(sx_m, self.track.curve_radius_m - self.track.lane_width_m * 0.52))
            cv2.line(img, p1, p2, seam_color, max(2, int(0.008 * ppm)), cv2.LINE_AA)
            p3 = tuple(int(v) for v in self.world_to_map_px(sx_m, -self.track.curve_radius_m + self.track.lane_width_m * 0.52))
            p4 = tuple(int(v) for v in self.world_to_map_px(sx_m, -self.track.curve_radius_m - self.track.lane_width_m * 0.52))
            cv2.line(img, p3, p4, seam_color, max(2, int(0.008 * ppm)), cv2.LINE_AA)

        # Draw white inner and outer lane border tapes
        tape_px = max(3, int(round(self.track.tape_width_m * ppm)))
        half_lane = self.track.lane_width_m / 2.0
        outer_pts = self._pts_to_map_px(self._offset_closed_curve(self.centerline_pts, half_lane)).reshape((-1, 1, 2))
        inner_pts = self._pts_to_map_px(self._offset_closed_curve(self.centerline_pts, -half_lane)).reshape((-1, 1, 2))
        cv2.polylines(img, [outer_pts], isClosed=True, color=self.track.tape_bgr, thickness=tape_px, lineType=cv2.LINE_AA)
        cv2.polylines(img, [inner_pts], isClosed=True, color=self.track.tape_bgr, thickness=tape_px, lineType=cv2.LINE_AA)

        return img

    def _precompute_camera_ground_rays(self) -> Tuple[np.ndarray, np.ndarray]:
        """Precompute ground-plane (forward, left) coordinates for every pixel below the horizon."""
        w, h = self.cam.width, self.cam.height
        fx = (w / 2.0) / math.tan(math.radians(self.cam.hfov_deg / 2.0))
        fy = fx
        cx, cy = w / 2.0, h / 2.0

        pitch = math.radians(self.cam.pitch_deg)
        cos_p, sin_p = math.cos(pitch), math.sin(pitch)

        horizon_y = int(round(h * self.cam.horizon_frac))
        ys, xs = np.mgrid[horizon_y:h, 0:w].astype(np.float32)

        # Camera-frame ray (x_c right, y_c down, z_c forward)
        x_c = (xs - cx) / fx
        y_c = (ys - cy) / fy
        z_c = np.ones_like(x_c)

        # Rotate around X axis by +pitch so camera tilts downward onto Z=0 ground plane
        # World vehicle frame: +X_v forward, +Y_v left, +Z_v up
        ray_fwd = z_c * cos_p - y_c * sin_p
        ray_down = z_c * sin_p + y_c * cos_p
        ray_left = -x_c

        valid = ray_down > 0.03
        t = np.where(valid, self.cam.mount_height_m / np.maximum(ray_down, 0.03), 12.0)
        # Clamp far distance to keep texture lookup realistic
        t = np.clip(t, 0.0, 6.5)

        local_fwd = self.cam.mount_forward_m + t * ray_fwd
        local_left = t * ray_left
        return local_fwd, local_left

    def start_pose(self) -> Tuple[float, float, float]:
        """Return initial (x_m, y_m, theta_rad) on the bottom straight facing +X."""
        return -0.25, -self.track.curve_radius_m, 0.0

    def distance_to_centerline(self, x_m: float, y_m: float) -> Tuple[float, float]:
        """Return (signed_or_abs_offset_m, nearest_heading_error) relative to track centerline."""
        diffs = self.centerline_pts - np.array([[x_m, y_m]], dtype=np.float32)
        dists = np.hypot(diffs[:, 0], diffs[:, 1])
        idx = int(np.argmin(dists))
        return float(dists[idx]), float(idx)

    def render_camera_frame(
        self,
        x_m: float,
        y_m: float,
        theta_rad: float,
        obstacles: Optional[List[ObstacleBox]] = None,
    ) -> np.ndarray:
        """Render a realistic 1280x720 virtual camera view from the car's pose."""
        local_fwd, local_left = self._cam_ground_pts
        cos_t = math.cos(theta_rad)
        sin_t = math.sin(theta_rad)

        # Transform local vehicle (fwd, left) -> world (x_m, y_m)
        world_x = x_m + local_fwd * cos_t - local_left * sin_t
        world_y = y_m + local_fwd * sin_t + local_left * cos_t

        map_x = ((world_x + self.origin_x_m) * self.track.pixels_per_meter).astype(np.float32)
        map_y = ((self.origin_y_m - world_y) * self.track.pixels_per_meter).astype(np.float32)

        ground_patch = cv2.remap(
            self.base_map_bgr,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=self.track.outer_bgr,
        )

        # Assemble full 1280x720 frame with top room-background strip
        frame = np.empty((self.cam.height, self.cam.width, 3), dtype=np.uint8)
        horizon_y = int(round(self.cam.height * self.cam.horizon_frac))
        frame[:horizon_y, :] = self.track.horizon_bgr
        # Subtle vertical furniture-like silhouettes in the top room band
        for bx in (180, 430, 820, 1080):
            cv2.rectangle(frame, (bx, 0), (bx + 26, horizon_y), (110, 114, 116), -1)
        frame[horizon_y:, :] = ground_patch

        # Render any 3D-ish obstacle box in perspective if in front of the camera
        if obstacles:
            self._draw_obstacles_in_camera(frame, x_m, y_m, theta_rad, obstacles)

        if self.cam.add_sensor_noise:
            noise = np.random.normal(0.0, 2.2, size=frame.shape).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        return frame

    def _draw_obstacles_in_camera(
        self,
        frame: np.ndarray,
        x_m: float,
        y_m: float,
        theta_rad: float,
        obstacles: List[ObstacleBox],
    ) -> None:
        """Project simple cylindrical/box obstacles onto the virtual camera image."""
        w, h = self.cam.width, self.cam.height
        fx = (w / 2.0) / math.tan(math.radians(self.cam.hfov_deg / 2.0))
        fy = fx
        cx, cy = w / 2.0, h / 2.0
        pitch = math.radians(self.cam.pitch_deg)
        cos_p, sin_p = math.cos(pitch), math.sin(pitch)
        cos_t, sin_t = math.cos(theta_rad), math.sin(theta_rad)

        for obs in obstacles:
            dx = obs.x_m - x_m
            dy = obs.y_m - y_m
            fwd = dx * cos_t + dy * sin_t - self.cam.mount_forward_m
            left = -dx * sin_t + dy * cos_t
            if fwd <= 0.08:
                continue

            # Camera frame coordinates for bottom and top of obstacle (height ~ 0.18m)
            obs_h = 0.18
            for z_world, is_top in ((0.0, False), (obs_h, True)):
                dz = z_world - self.cam.mount_height_m
                # Rotate world (fwd, -left, -dz) by -pitch into camera frame
                z_c = fwd * cos_p - dz * sin_p
                y_c = -fwd * sin_p - dz * cos_p
                x_c = -left
                if z_c <= 0.05:
                    continue
                u = int(round(cx + fx * (x_c / z_c)))
                v = int(round(cy + fy * (y_c / z_c)))
                half_w_px = max(6, int(round(fx * (obs.radius_m / z_c))))
                if not is_top:
                    v_bot = v
                    u_center = u
                    hw_bot = half_w_px
                else:
                    cv2.rectangle(
                        frame,
                        (u_center - hw_bot, v),
                        (u_center + hw_bot, v_bot),
                        (35, 65, 210),
                        -1,
                    )
                    cv2.rectangle(
                        frame,
                        (u_center - hw_bot, v),
                        (u_center + hw_bot, v_bot),
                        (20, 35, 130),
                        2,
                    )

    def raycast_tof_cm(
        self,
        x_m: float,
        y_m: float,
        theta_rad: float,
        obstacles: Optional[List[ObstacleBox]] = None,
        max_range_cm: float = 200.0,
    ) -> float:
        """Simulate VL53L0X forward ToF sensor measurement in centimeters."""
        if not obstacles:
            return max_range_cm

        cos_t, sin_t = math.cos(theta_rad), math.sin(theta_rad)
        # Sensor mounted at front bumper (~0.12m ahead of axle)
        sx = x_m + 0.12 * cos_t
        sy = y_m + 0.12 * sin_t
        best_cm = max_range_cm

        for obs in obstacles:
            vx = obs.x_m - sx
            vy = obs.y_m - sy
            proj = vx * cos_t + vy * sin_t
            if proj < 0.0:
                continue
            perp = abs(-vx * sin_t + vy * cos_t)
            if perp <= obs.radius_m + 0.03:
                hit_m = max(0.0, proj - math.sqrt(max(0.0, obs.radius_m ** 2 - max(0.0, perp - 0.03) ** 2)))
                best_cm = min(best_cm, hit_m * 100.0)

        return float(best_cm)
