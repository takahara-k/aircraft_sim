"""aircraft_sim — 可変形状型・飛行シミュレータ

PyBullet を必要とするコンポーネント（AircraftEnv）は遅延ロードする。
これにより、PyBullet が無い環境でも空力モジュール単体のテストが可能。
"""
from .config import (
    ShapeParams,
    PhysicsParams,
    MotorParams,
    SimParams,
    WindParams,
    FullConfig,
)
from .logger import FlightLogger
from .urdf_generator import build_urdf_string, write_urdf_to_path
from . import aerodynamics


def __getattr__(name):
    """AircraftEnv だけは遅延ロード（PyBullet が import できない環境を許容）。"""
    if name == "AircraftEnv":
        from .aircraft_env import AircraftEnv
        return AircraftEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ShapeParams",
    "PhysicsParams",
    "MotorParams",
    "SimParams",
    "WindParams",
    "FullConfig",
    "AircraftEnv",
    "FlightLogger",
    "build_urdf_string",
    "write_urdf_to_path",
    "aerodynamics",
]