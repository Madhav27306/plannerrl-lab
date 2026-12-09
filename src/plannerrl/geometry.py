"""Bounding-box gaps and lane assignment for simulated driving scenarios."""

from __future__ import annotations

import math
from collections.abc import Sequence


def wrap_angle(delta: float) -> float:
    """Wrap an angle difference into ``[-pi, pi]``."""
    return (delta + math.pi) % (2.0 * math.pi) - math.pi


def lane_id_at_y(y: float, centers: Sequence[float], lane_width: float) -> int:
    """Return the lane index, or ``-1`` when ``y`` is on the right shoulder."""
    rightmost = min(centers)
    if y < rightmost - lane_width / 2.0:
        return -1
    best_i = 0
    best_d = abs(y - centers[0])
    for i, center in enumerate(centers):
        dist = abs(y - center)
        if dist < best_d:
            best_d = dist
            best_i = i
    return best_i


def nearest_lane_index(y: float, centers: Sequence[float]) -> int:
    """Index of the lane center closest to ``y``."""
    best_i = 0
    best_d = abs(y - centers[0])
    for i, center in enumerate(centers):
        dist = abs(y - center)
        if dist < best_d:
            best_d = dist
            best_i = i
    return best_i


def half_extents(length: float, width: float, heading: float) -> tuple[float, float]:
    """Axis-aligned half extents of a rectangle rotated by ``heading``."""
    c = abs(math.cos(heading))
    s = abs(math.sin(heading))
    hx = 0.5 * (length * c + width * s)
    hy = 0.5 * (length * s + width * c)
    return hx, hy


def box_gap(
    dx: float,
    dy: float,
    hx1: float,
    hy1: float,
    hx2: float,
    hy2: float,
) -> float:
    """Positive separation between two AABBs, or a negative overlap depth."""
    sep_x = abs(dx) - (hx1 + hx2)
    sep_y = abs(dy) - (hy1 + hy2)
    if sep_x < 0.0 and sep_y < 0.0:
        return max(sep_x, sep_y)
    if sep_x >= 0.0 and sep_y >= 0.0:
        return math.hypot(sep_x, sep_y)
    return sep_x if sep_x > 0.0 else sep_y


def min_bbox_gap(scenario: dict) -> float:
    """Minimum AABB gap between every pair of bodies over the horizon.

    A negative value means the boxes overlap. With no agents the gap is infinite.
    """
    bodies = [scenario["ego"], *scenario["agents"]]
    if len(bodies) < 2:
        return math.inf
    n_steps = len(bodies[0]["states"])
    gap = math.inf
    for t in range(n_steps):
        poses: list[tuple[float, float, float, float]] = []
        for body in bodies:
            state = body["states"][t]
            hx, hy = half_extents(body["length_m"], body["width_m"], state["heading"])
            poses.append((state["x"], state["y"], hx, hy))
        for i in range(len(poses)):
            x1, y1, hx1, hy1 = poses[i]
            for j in range(i + 1, len(poses)):
                x2, y2, hx2, hy2 = poses[j]
                gap = min(gap, box_gap(x2 - x1, y2 - y1, hx1, hy1, hx2, hy2))
    return gap


def peak_speed_accel(states: Sequence[dict], dt: float) -> float:
    """Max absolute change in speed between consecutive samples, in m/s^2."""
    peak = 0.0
    prev = math.hypot(states[0]["vx"], states[0]["vy"])
    for state in states[1:]:
        speed = math.hypot(state["vx"], state["vy"])
        peak = max(peak, abs(speed - prev) / dt)
        prev = speed
    return peak
