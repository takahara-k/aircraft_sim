"""
logger.py
---------
1ステップごとの状態・入力・報酬を蓄積し、CSV / DataFrame で吐き出す。
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


class FlightLogger:
    """1エピソード分の飛行ログを保持するクラス。

    記録項目（1行 = 1ステップ）:
      step, t,
      x, y, z,                       # 位置（ワールド）
      roll, pitch, yaw,              # オイラー角
      vx, vy, vz,                    # 速度（ワールド）
      wx, wy, wz,                    # 角速度（ワールド）
      throttle_l, throttle_r,        # 入力
      alpha, beta, V,                # 空力角・対気速度
      wind_x, wind_y, wind_z,        # 大気外乱（ワールド座標の風速ベクトル [m/s]）
      reward, done                   # RL 用
    """

    COLUMNS = [
        "step", "t",
        "x", "y", "z",
        "roll", "pitch", "yaw",
        "vx", "vy", "vz",
        "wx", "wy", "wz",
        "throttle_l", "throttle_r",
        "alpha", "beta", "V",
        "wind_x", "wind_y", "wind_z",
        "reward", "done",
    ]

    def __init__(self):
        self._rows: list[dict] = []

    def log(
        self,
        step: int,
        t: float,
        position: np.ndarray,
        euler: np.ndarray,
        velocity: np.ndarray,
        angular_velocity: np.ndarray,
        throttle: tuple[float, float],
        aero_angles: tuple[float, float, float],
        reward: float,
        done: bool,
        wind: Optional[np.ndarray] = None,
    ) -> None:
        wx_w, wy_w, wz_w = (0.0, 0.0, 0.0) if wind is None else (
            float(wind[0]), float(wind[1]), float(wind[2])
        )
        self._rows.append({
            "step": step,
            "t": t,
            "x": position[0], "y": position[1], "z": position[2],
            "roll": euler[0], "pitch": euler[1], "yaw": euler[2],
            "vx": velocity[0], "vy": velocity[1], "vz": velocity[2],
            "wx": angular_velocity[0], "wy": angular_velocity[1], "wz": angular_velocity[2],
            "throttle_l": throttle[0], "throttle_r": throttle[1],
            "alpha": aero_angles[1], "beta": aero_angles[2], "V": aero_angles[0],
            "wind_x": wx_w, "wind_y": wy_w, "wind_z": wz_w,
            "reward": reward,
            "done": int(done),
        })

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self._rows, columns=self.COLUMNS)

    def save_csv(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_dataframe()
        df.to_csv(path, index=False)
        return path

    def __len__(self) -> int:
        return len(self._rows)

    def summary(self) -> dict:
        """エピソードの要約統計（平均・最大・最終など）。"""
        if not self._rows:
            return {}
        df = self.to_dataframe()
        return {
            "duration_s": float(df["t"].iloc[-1]),
            "n_steps": len(df),
            "max_height": float(df["z"].max()),
            "final_height": float(df["z"].iloc[-1]),
            "max_speed": float(df["V"].max()),
            "total_reward": float(df["reward"].sum()),
            "crashed": bool(df["done"].iloc[-1]),
        }