"""
aircraft_env.py
---------------
PyBullet を物理エンジンとして使う飛行環境。Gym 風 I/F (reset/step/close)。

物理ループの流れ（1ステップ）:
  1. action（左右スロットル）を受け取る
  2. 現在の状態（位置・速度・姿勢）を取得
  3. 自前の空力（揚力・抗力・モーメント）を計算
  4. 自前のモーター推力・反トルクを計算
  5. 風外乱を加算
  6. すべての力・トルクを applyExternalForce / applyExternalTorque で印加
  7. PyBullet の stepSimulation() を呼ぶ
  8. 終端判定（墜落・タイムアウト）
  9. ロガーに記録
 10. observation, reward, done を返す
"""
from __future__ import annotations

import math
import os
import time
from typing import Optional

import numpy as np
import pybullet as p
import pybullet_data

from .config import FullConfig
from .urdf_generator import write_urdf_to_tempfile
from .aerodynamics import (
    aerodynamic_forces_and_moments,
    motor_forces_and_moments,
    compute_aero_angles,
    world_to_body,
    update_wind_velocity,
)
from .logger import FlightLogger


class AircraftEnv:
    """可変形状型・飛行シミュレータ。

    Parameters
    ----------
    config : FullConfig
        形状・物理・モーター・シミュレーション設定の全部入り。
    seed : int, optional
        乱数シード（風外乱に使用）。
    """

    # action: [throttle_left, throttle_right] in [0, 1]
    ACTION_DIM = 2
    # observation: pos(3) + euler(3) + vel(3) + ang_vel(3) + aero(3) = 15
    OBS_DIM = 15

    def __init__(self, config: Optional[FullConfig] = None, seed: int = 0):
        self.cfg = config or FullConfig()
        self._rng = np.random.default_rng(seed)

        self._client_id: Optional[int] = None
        self._aircraft_id: Optional[int] = None
        self._plane_id: Optional[int] = None
        self._video_log_id: Optional[int] = None
        self._urdf_path: Optional[str] = None

        self.logger = FlightLogger()
        self._step_count = 0
        self._target_altitude = self.cfg.sim.initial_height  # 報酬計算用
        self._wall_t0: float = 0.0
        self._hud_ids: list[int] = []
        # 大気外乱: 乱流の状態（ワールド座標 [m/s]）。reset() で初期化される。
        self._wind_turbulence: np.ndarray = np.zeros(3)
        self._wind_total: np.ndarray = np.zeros(3)

    # ------------------------------------------------------------------
    # PyBullet 接続管理
    # ------------------------------------------------------------------
    def _connect(self):
        """PyBullet に接続。GUIモード / DIRECTモードを切り替える。"""
        if self._client_id is not None:
            return
        if self.cfg.sim.use_gui:
            self._client_id = p.connect(p.GUI)
            # GUI の余計なパネルを消してスッキリさせる
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
        else:
            self._client_id = p.connect(p.DIRECT)

        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        # 重力は自分で applyExternalForce する設計でも良いが、ここでは PyBullet に任せる
        p.setGravity(0, 0, -self.cfg.physics.g)
        p.setTimeStep(self.cfg.sim.dt)

    def _disconnect(self):
        if self._video_log_id is not None:
            p.stopStateLogging(self._video_log_id)
            self._video_log_id = None
        if self._client_id is not None:
            p.disconnect(self._client_id)
            self._client_id = None

    # ------------------------------------------------------------------
    # リセット
    # ------------------------------------------------------------------
    def reset(self) -> np.ndarray:
        """環境を初期化し、初期 observation を返す。"""
        self._disconnect()
        self._connect()

        p.resetSimulation()
        p.setGravity(0, 0, -self.cfg.physics.g)
        p.setTimeStep(self.cfg.sim.dt)

        # 地面
        self._plane_id = p.loadURDF("plane.urdf")

        # 機体: 形状から URDF を生成してロード
        self._urdf_path = write_urdf_to_tempfile(self.cfg.shape)
        start_pos = [0, 0, self.cfg.sim.initial_height]
        start_orn = p.getQuaternionFromEuler([0, 0, 0])
        self._aircraft_id = p.loadURDF(self._urdf_path, start_pos, start_orn)

        # 初期速度
        p.resetBaseVelocity(
            self._aircraft_id,
            linearVelocity=list(self.cfg.sim.initial_velocity),
            angularVelocity=[0, 0, 0],
        )

        # ロガー初期化
        self.logger = FlightLogger()
        self._step_count = 0
        self._hud_ids = []
        self._wall_t0 = time.perf_counter()
        self._wind_turbulence = np.zeros(3)
        self._wind_total = np.array(self.cfg.wind.mean_world, dtype=np.float64)

        # 録画開始
        if self.cfg.sim.use_gui and self.cfg.sim.record_video:
            os.makedirs(os.path.dirname(self.cfg.sim.video_path) or ".", exist_ok=True)
            self._video_log_id = p.startStateLogging(
                p.STATE_LOGGING_VIDEO_MP4, self.cfg.sim.video_path
            )

        return self._get_observation()

    # ------------------------------------------------------------------
    # 状態取得
    # ------------------------------------------------------------------
    def _get_state(self):
        """位置・姿勢・速度・角速度をまとめて取得。"""
        pos, quat = p.getBasePositionAndOrientation(self._aircraft_id)
        lin_vel, ang_vel = p.getBaseVelocity(self._aircraft_id)
        return (
            np.array(pos, dtype=np.float64),
            np.array(quat, dtype=np.float64),       # (x, y, z, w)
            np.array(lin_vel, dtype=np.float64),
            np.array(ang_vel, dtype=np.float64),
        )

    def _get_observation(self) -> np.ndarray:
        pos, quat, vel, ang_vel = self._get_state()
        euler = np.array(p.getEulerFromQuaternion(quat), dtype=np.float64)
        v_body = world_to_body(vel, quat)
        V, alpha, beta = compute_aero_angles(v_body)
        return np.concatenate([
            pos, euler, vel, ang_vel,
            np.array([V, alpha, beta], dtype=np.float64),
        ])

    # ------------------------------------------------------------------
    # メインステップ
    # ------------------------------------------------------------------
    def step(self, action) -> tuple[np.ndarray, float, bool, dict]:
        """1ステップ進める。

        Parameters
        ----------
        action : array-like (2,)
            [throttle_left, throttle_right] ∈ [0, 1]
        """
        _step_t0 = time.perf_counter()
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        assert action.size == self.ACTION_DIM, f"action must be size {self.ACTION_DIM}"
        wl, wr = float(action[0]), float(action[1])

        pos, quat, vel, ang_vel = self._get_state()

        # --- 大気外乱（速度ベース）---------------------------------
        # 力で直接押すのではなく、ワールド座標の風速を更新し、対気速度
        # v_air = v_aircraft − v_wind を空力モデルに渡す。これで機体姿勢・速度に
        # 応じた自然なオーダーの力と、横滑り→ヨーモーメント等の二次効果も再現される。
        self._wind_turbulence = update_wind_velocity(
            self._wind_turbulence,
            dt=self.cfg.sim.dt,
            sigma=self.cfg.wind.turbulence_sigma,
            tau=self.cfg.wind.turbulence_tau,
            rng=self._rng,
        )
        self._wind_total = (
            np.array(self.cfg.wind.mean_world, dtype=np.float64)
            + self._wind_turbulence
        )

        # --- 力・トルクの計算 ---------------------------------------
        f_aero, m_aero = aerodynamic_forces_and_moments(
            vel, ang_vel, quat, self.cfg.shape, self.cfg.physics,
            wind_world=self._wind_total,
        )
        f_motor, m_motor = motor_forces_and_moments(
            wl, wr, self.cfg.shape, self.cfg.motor, quat
        )

        force_total = f_aero + f_motor
        torque_total = m_aero + m_motor

        # --- PyBullet に適用 ---------------------------------------
        # 重要: WORLD_FRAME の posObj は「ワールド座標における作用点」として解釈され、
        #       Bullet 内部で τ += (posObj − CG_world) × force が加算される。
        #       posObj=[0,0,0] のままだと「機体がどこにいてもワールド原点で押した」ことになり、
        #       機体位置に比例した寄生トルクが発生して飛行が破綻する。
        #       CG（= 機体の現在位置）を渡して寄生トルクをゼロにする。
        p.applyExternalForce(
            self._aircraft_id, -1,
            forceObj=force_total.tolist(),
            posObj=pos.tolist(),
            flags=p.WORLD_FRAME,
        )
        p.applyExternalTorque(
            self._aircraft_id, -1,
            torqueObj=torque_total.tolist(),
            flags=p.WORLD_FRAME,
        )

        # --- 物理シミュレーション ----------------------------------
        p.stepSimulation()
        self._step_count += 1

        # --- カメラ追従 --------------------------------------------
        if self.cfg.sim.use_gui:
            self._update_camera(pos)
            self._draw_debug_vectors(pos, f_aero, f_motor)

        # --- 新しい状態と報酬 --------------------------------------
        pos2, quat2, vel2, ang_vel2 = self._get_state()
        euler2 = np.array(p.getEulerFromQuaternion(quat2), dtype=np.float64)
        v_body2 = world_to_body(vel2, quat2)
        aero_angles2 = compute_aero_angles(v_body2)

        if self.cfg.sim.use_gui and self.cfg.sim.show_time_scale:
            self._update_hud(pos2, euler2, vel2)

        done = self._check_termination(pos2, euler2)
        reward = self._compute_reward(pos2, euler2, vel2, done)

        # --- ログ -------------------------------------------------
        self.logger.log(
            step=self._step_count,
            t=self._step_count * self.cfg.sim.dt,
            position=pos2,
            euler=euler2,
            velocity=vel2,
            angular_velocity=ang_vel2,
            throttle=(wl, wr),
            aero_angles=aero_angles2,
            wind=self._wind_total,
            reward=reward,
            done=done,
        )

        if done and self._video_log_id is not None:
            p.stopStateLogging(self._video_log_id)
            self._video_log_id = None

        info = {
            "alpha": aero_angles2[1],
            "beta": aero_angles2[2],
            "V": aero_angles2[0],
            "f_aero_norm": float(np.linalg.norm(f_aero)),
            "f_motor_norm": float(np.linalg.norm(f_motor)),
        }

        # --- リアルタイム同期スリープ ----------------------------------
        if self.cfg.sim.realtime_scale > 0.0:
            target_wall = self.cfg.sim.dt / self.cfg.sim.realtime_scale
            remaining = target_wall - (time.perf_counter() - _step_t0)
            if remaining > 0.0:
                time.sleep(remaining)

        return self._get_observation(), reward, done, info

    # ------------------------------------------------------------------
    # 終端判定 / 報酬
    # ------------------------------------------------------------------
    def _check_termination(self, pos: np.ndarray, euler: np.ndarray) -> bool:
        # 高度
        if pos[2] < self.cfg.sim.crash_z:
            return True
        # 反転（ロール or ピッチが過大）
        if abs(euler[0]) > self.cfg.sim.inverted_threshold and pos[2] < 1.0:
            return True
        # タイムアウト
        if self._step_count >= self.cfg.sim.max_steps:
            return True
        return False

    def _compute_reward(
        self, pos: np.ndarray, euler: np.ndarray, vel: np.ndarray, done: bool
    ) -> float:
        """報酬: 水平姿勢（roll=0, pitch=0）からの角度距離の負値 + 墜落ペナルティ。"""
        roll, pitch = euler[0], euler[1]
        r = -math.sqrt(roll ** 2 + pitch ** 2)
        if done and pos[2] < self.cfg.sim.crash_z:
            r -= 100.0
        return float(r)

    # ------------------------------------------------------------------
    # GUI 補助
    # ------------------------------------------------------------------
    def _update_camera(self, target_pos: np.ndarray) -> None:
        p.resetDebugVisualizerCamera(
            cameraDistance=4.0,
            cameraYaw=50,
            cameraPitch=-25,
            cameraTargetPosition=target_pos.tolist(),
        )

    def _update_hud(
        self, pos: np.ndarray, euler: np.ndarray, vel: np.ndarray
    ) -> None:
        """カメラ行列から画面端を計算し、左上・右上に固定 HUD を表示する。

        左上（黄）: t_sim / t_real / 時間倍率 / 高度
        右上（水色）: x,y,z / roll,pitch,yaw / vx,vy,vz  ← 小さめ
        """
        for uid in self._hud_ids:
            p.removeUserDebugItem(uid)
        self._hud_ids = []

        # --- カメラ行列からワールド座標系のカメラ軸と eye 位置を取得 --------
        cam = p.getDebugVisualizerCamera()
        vm = cam[2]   # view matrix (column-major, 16 floats)
        pm = cam[3]   # projection matrix (column-major, 16 floats)

        # カメラの right / up / forward 方向（ワールド座標系）
        right  = np.array([vm[0], vm[4], vm[8]],   dtype=float)
        cam_up = np.array([vm[1], vm[5], vm[9]],   dtype=float)
        fwd    = np.array([-vm[2], -vm[6], -vm[10]], dtype=float)  # into scene

        # カメラ eye 位置（view 行列の逆変換）
        tx, ty, tz = vm[12], vm[13], vm[14]
        eye = np.array([
            -(vm[0]*tx + vm[1]*ty + vm[2]*tz),
            -(vm[4]*tx + vm[5]*ty + vm[6]*tz),
            -(vm[8]*tx + vm[9]*ty + vm[10]*tz),
        ], dtype=float)

        # --- テキスト配置点の計算 -------------------------------------------
        # projection matrix から FOV を逆算して d 前方での画面端オフセットを求める
        # pm[0]=cot(fov_h/2), pm[5]=cot(fov_v/2)
        d = 2.0
        h_span = d / max(abs(pm[0]), 1e-6)   # 水平半幅 (d * tan(fov_h/2))
        v_span = d / max(abs(pm[5]), 1e-6)   # 垂直半幅 (d * tan(fov_v/2))
        lh     = v_span * 0.14               # 行間隔

        base = eye + d * fwd

        # ---- 左上：時間・高度 (黄) ------------------------------------------
        t_sim  = self._step_count * self.cfg.sim.dt
        t_wall = time.perf_counter() - self._wall_t0
        eff_hz = self._step_count / t_wall if t_wall > 1e-6 else float("nan")
        scale_s = f"{t_sim / t_wall:.2f}x" if t_wall > 1e-6 else " — "
        hz_s    = f"{eff_hz:.0f} Hz" if math.isfinite(eff_hz) else " — "

        tl = base - h_span * right + v_span * cam_up
        for i, text in enumerate([
            f"t_sim  {t_sim:6.2f} s",
            f"t_real {t_wall:6.2f} s  [{scale_s}]",
            f"Alt    {pos[2]:6.2f} m",
            f"step   {self._step_count}/{self.cfg.sim.max_steps}  {hz_s}",
        ]):
            self._hud_ids.append(p.addUserDebugText(
                text,
                (tl - i * lh * cam_up).tolist(),
                textColorRGB=[0.95, 0.92, 0.2],
                textSize=1.2,
                lifeTime=0.0,
            ))

        # ---- 右上：状態ベクトル (水色・小さめ) --------------------------------
        tr = base + h_span * 0.15 * right + v_span * cam_up
        for i, text in enumerate([
            f"x={pos[0]:6.2f}  y={pos[1]:6.2f}  z={pos[2]:6.2f} m",
            f"R={math.degrees(euler[0]):5.1f}  P={math.degrees(euler[1]):5.1f}"
            f"  Y={math.degrees(euler[2]):5.1f} deg",
            f"vx={vel[0]:5.2f}  vy={vel[1]:5.2f}  vz={vel[2]:5.2f} m/s",
        ]):
            self._hud_ids.append(p.addUserDebugText(
                text,
                (tr - i * lh * cam_up).tolist(),
                textColorRGB=[0.65, 0.88, 0.98],
                textSize=0.9,
                lifeTime=0.0,
            ))

        # ---- 右下：目標速度倍率 -----------------------------------------
        rs = self.cfg.sim.realtime_scale
        speed_label = f"x{rs:.2f}" if rs > 0.0 else "FREE"
        br = base + h_span * 0.75 * right - v_span * 0.88 * cam_up
        self._hud_ids.append(p.addUserDebugText(
            speed_label,
            br.tolist(),
            textColorRGB=[0.75, 0.75, 0.75],
            textSize=1.5,
            lifeTime=0.0,
        ))

    def _draw_debug_vectors(
        self, pos: np.ndarray, f_aero: np.ndarray, f_motor: np.ndarray
    ) -> None:
        """空力・推力ベクトルを線で可視化。lifeTime=dt で次フレームに消す。"""
        scale = 0.05
        p.addUserDebugLine(
            pos.tolist(),
            (pos + scale * f_aero).tolist(),
            lineColorRGB=[0, 1, 0],
            lineWidth=2,
            lifeTime=self.cfg.sim.dt * 2,
        )
        p.addUserDebugLine(
            pos.tolist(),
            (pos + scale * f_motor).tolist(),
            lineColorRGB=[1, 0.5, 0],
            lineWidth=2,
            lifeTime=self.cfg.sim.dt * 2,
        )

    # ------------------------------------------------------------------
    # クリーンアップ
    # ------------------------------------------------------------------
    def close(self) -> None:
        self._disconnect()
        # 一時 URDF を削除
        if self._urdf_path and os.path.exists(self._urdf_path):
            try:
                os.unlink(self._urdf_path)
            except OSError:
                pass
            self._urdf_path = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()