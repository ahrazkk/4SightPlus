"""Scripted scenes. Each one exercises a requirement from the design doc."""

from __future__ import annotations

from collections.abc import Callable

from foursight.sim.world import SimObstacle, SimWorld

PERSON = (60, 160, 230)
FURNITURE = (80, 140, 80)
UNKNOWN = (150, 90, 160)


def empty(seed: int = 1) -> SimWorld:
    """Floor only. Anything the system says here is a false alarm (N7, S4)."""
    return SimWorld(obstacles=[], seed=seed)


def empty_walk(seed: int = 1) -> SimWorld:
    """Walking at 1.4 m/s over an empty floor with the head bobbing (+-1.5 deg)."""
    return SimWorld(obstacles=[], walk_speed=1.4, seed=seed)


def branch(seed: int = 1) -> SimWorld:
    """G1: an overhanging branch at head height, centred, user walking at 1.4 m/s.

    A cane sweeping the floor would pass under it. No detector class exists for it.
    """
    return SimWorld(
        obstacles=[
            SimObstacle("branch", None, 0.05, 4.0, 1.45, 1.85, 0.9, 0.3, colour=UNKNOWN),
        ],
        walk_speed=1.4,
        seed=seed,
    )


def cabinet(seed: int = 1) -> SimWorld:
    """An open cabinet door sticking out at head height on the right."""
    return SimWorld(
        obstacles=[
            SimObstacle("cabinet door", None, 0.35, 3.0, 1.3, 1.9, 0.5, 0.03, colour=UNKNOWN),
        ],
        walk_speed=1.0,
        seed=seed,
    )


def person_approach(seed: int = 1) -> SimWorld:
    """F5: a person walks toward the user from 7 m, slightly left."""
    return SimWorld(
        obstacles=[
            SimObstacle("person", "person", -0.3, 7.0, 0.0, 1.75, 0.5, 0.3, vy=-1.2, colour=PERSON),
        ],
        seed=seed,
    )


def hallway(seed: int = 1) -> SimWorld:
    """A mixed scene for the live demo: chair, person, cabinet door."""
    return SimWorld(
        obstacles=[
            SimObstacle("chair", "chair", -0.7, 2.6, 0.0, 0.9, 0.5, 0.5, colour=FURNITURE),
            SimObstacle("person", "person", 0.6, 8.0, 0.0, 1.75, 0.5, 0.3, vy=-0.6, colour=PERSON),
            SimObstacle("cabinet door", None, 0.3, 5.0, 1.35, 1.9, 0.5, 0.03, colour=UNKNOWN),
        ],
        walk_speed=0.0,
        seed=seed,
    )


SCENARIOS: dict[str, Callable[[int], SimWorld]] = {
    "empty": empty,
    "empty_walk": empty_walk,
    "branch": branch,
    "cabinet": cabinet,
    "person": person_approach,
    "hallway": hallway,
}
