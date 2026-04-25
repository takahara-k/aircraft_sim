"""
aerodynamics.py
---------------
空気力学計算の中核。PyBullet には依存しない（純粋な数値計算のみ）。

カバーする物理:
- 慣性テンソル（直方体近似）
- 迎角 α・横滑り角 β（速度ベクトルから算出）
- 揚力 L = q S CL(α)、抗力 D = q S CD(α)
- 復元モーメント（揚力中心と重心のオフセットによるピッチモーメント）
- モーター推力＋反トルク

座標系の規約（ボディフレーム）:
- x: 機首方向（前方）
- y: 右翼方向
- z: 上方
これは "ENU + 前方=x" の慣習。PyBulletはZ-upなので整合する。
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R

from .config import ShapeParams, PhysicsParams, MotorParams


# ============================================================
# 慣性テンソル
# ============================================================
def compute_inertia_tensor(shape: ShapeParams) -> np.ndarray:
    """等辺三角翼（薄いプリズム）+ 左右モーター点質量の慣性テンソルを計算する。

    返すのは **CG まわりの対角成分** [Ixx, Iyy, Izz]。
    URDF の `<inertial><origin xyz="cx cy cz"/>` と `<inertia ixx=… iyy=… izz=…/>`
    に直接書ける形にしてある。

    手順:
      1. 機体幾何中心（原点）まわりの対角 I を計算（翼＋モーター点質量）
      2. CG オフセット d=(cx,cy,cz) があれば、平行軸定理（テンソル形式）で
         「CG まわり」の対角 I に補正:

            Ixx_cg = Ixx_geom − M · (dy² + dz²)
            Iyy_cg = Iyy_geom − M · (dx² + dz²)
            Izz_cg = Izz_geom − M · (dx² + dy²)

         （CG オフセットは数 mm 程度なら補正項は I の 1 % 未満で実害なし。
           ただし整合のため理論通り計算する。）

    幾何中心まわりの素計算（薄板＋平行軸変換済み）:
        Ixx_wing  = M_wing · (B²/24 + H²/12)
        Iyy_wing  = M_wing · (L²/12 + H²/12)   ← 三角形重心からの平行軸込み
        Izz_wing  = M_wing · (B²/24 + L²/12)

    重要: shape.M は **総質量（モーター込み）** として扱う。
    したがって翼単体に使う質量は M_wing = shape.M − 2·motor_mass である。
    こうしないと「翼に総質量 M」+「モーターに点質量」という二重カウントになり、
    タマコロ級 (M=35g, motor_mass=3g→6g) では実質質量の 17 % 過大、
    旧ハードコード (motor_mass=50g/個) では 285 % 過大という非物理状態になる。

    Returns
    -------
    inertia : (3,) ndarray  CG まわりの [Ixx, Iyy, Izz]
    """
    L = shape.L
    B = shape.B
    H = shape.wing_thickness

    motor_mass = float(min(max(shape.motor_mass, 0.0), shape.M * 0.25))
    M_wing = shape.M - 2.0 * motor_mass

    Ixx_wing = M_wing * (B ** 2 / 24.0 + H ** 2 / 12.0)
    Iyy_wing = M_wing * (L ** 2 / 12.0 + H ** 2 / 12.0)
    Izz_wing = M_wing * (B ** 2 / 24.0 + L ** 2 / 12.0)

    Ixx_motor = 2.0 * motor_mass * shape.Ym ** 2
    Iyy_motor = 2.0 * motor_mass * shape.Xm ** 2
    Izz_motor = 2.0 * motor_mass * (shape.Xm ** 2 + shape.Ym ** 2)

    Ixx_geom = Ixx_wing + Ixx_motor
    Iyy_geom = Iyy_wing + Iyy_motor
    Izz_geom = Izz_wing + Izz_motor

    dx, dy, dz = shape.cg_offset_x, shape.cg_offset_y, shape.cg_offset_z
    M = shape.M
    Ixx_cg = Ixx_geom - M * (dy * dy + dz * dz)
    Iyy_cg = Iyy_geom - M * (dx * dx + dz * dz)
    Izz_cg = Izz_geom - M * (dx * dx + dy * dy)

    Ixx_cg = max(Ixx_cg, 1e-9)
    Iyy_cg = max(Iyy_cg, 1e-9)
    Izz_cg = max(Izz_cg, 1e-9)

    return np.array([Ixx_cg, Iyy_cg, Izz_cg])


def cg_offset_body(shape: ShapeParams) -> np.ndarray:
    """ボディ座標での CG オフセット（幾何中心 → CG）。"""
    return np.array([shape.cg_offset_x, shape.cg_offset_y, shape.cg_offset_z])


# ============================================================
# 速度ベクトルから空力角へ
# ============================================================
def world_to_body(vec_world: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    """ワールド座標のベクトルをボディ座標に変換。

    quat_xyzw : PyBullet が返す (x, y, z, w) 形式のクォータニオン。
    """
    rot = R.from_quat(quat_xyzw)         # scipy も (x,y,z,w)
    return rot.inv().apply(vec_world)


def body_to_world(vec_body: np.ndarray, quat_xyzw: np.ndarray) -> np.ndarray:
    """ボディ座標のベクトルをワールド座標に変換。"""
    rot = R.from_quat(quat_xyzw)
    return rot.apply(vec_body)


def compute_aero_angles(velocity_body: np.ndarray) -> tuple[float, float, float]:
    """ボディ速度ベクトルから対気速度・迎角・横滑り角を計算。

    迎角 α: ボディ x-z 平面内で「機首が速度ベクトルに対してどれだけ上を向いているか」
        α = atan2(-w, u)   （慣例：w>0 が下向きなので -w を使う）
    横滑り β: 真横方向の速度成分の角度
        β = asin(v / V)

    Returns
    -------
    V : 対気速度 [m/s]
    alpha : 迎角 [rad]
    beta  : 横滑り角 [rad]
    """
    u, v, w = velocity_body
    V = float(np.linalg.norm(velocity_body))
    if V < 1e-3:
        return 0.0, 0.0, 0.0
    alpha = float(np.arctan2(-w, u))   # w (z成分) は body z-up 規約で「上向き正」なので、
                                       # 機首相対では負の方が迎角＋になる。
                                       # 注: ここでは body z = up とし、機体が落ちている時 w<0、
                                       #     機首水平なら α≈0、機首上げで α>0 になる。
    # 上の符号は座標系の取り方で混乱しやすい。本実装は body z-up 前提:
    # 水平に飛んでいる機体が下降流を受ける → velocity_body の z 成分は負 →
    # alpha = atan2(-w, u) = atan2(positive, positive) > 0 ⇒ 迎角プラス。整合する。
    beta = float(np.arcsin(np.clip(v / V, -1.0, 1.0)))
    return V, alpha, beta


# ============================================================
# 揚力・抗力
# ============================================================
def lift_drag_coefficients(alpha: float, phys: PhysicsParams) -> tuple[float, float]:
    """迎角から揚力係数・抗力係数を算出。

    線形モデル + 失速制限 + 放物線抗力極（drag polar）。
    """
    CL = phys.CL0 + phys.CL_alpha * alpha
    CL = float(np.clip(CL, -phys.CL_max, phys.CL_max))   # 失速の表現
    CD = phys.CD0 + phys.k_induced * CL ** 2
    return CL, CD


def aerodynamic_forces_and_moments(
    velocity_world: np.ndarray,
    angular_velocity_world: np.ndarray,
    quat_xyzw: np.ndarray,
    shape: ShapeParams,
    phys: PhysicsParams,
    wind_world: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """機体に作用する空力（ワールド座標の力＋トルク）を計算。

    手順:
      1. 対気速度（v_aircraft − v_wind）をボディ座標に変換
      2. V, α, β を求める
      3. CL, CD から揚力・抗力を計算（ボディ座標）
      4. 復元ピッチモーメント（静安定）を加算
      5. 角速度に比例する減衰モーメント（簡易ダンピング）を加算
      6. 力をワールド座標に変換して返す

    Parameters
    ----------
    wind_world : 風速ベクトル（ワールド座標、[m/s]）。None で無風。
        対気速度 = velocity_world − wind_world として既存の空力計算に流す。

    Returns
    -------
    force_world  : (3,) ndarray  ワールド座標の合力 [N]
    torque_world : (3,) ndarray  ワールド座標のトルク [N*m]
    """
    if wind_world is not None:
        v_air_world = velocity_world - wind_world
    else:
        v_air_world = velocity_world

    v_body = world_to_body(v_air_world, quat_xyzw)
    omega_body = world_to_body(angular_velocity_world, quat_xyzw)

    V, alpha, beta = compute_aero_angles(v_body)

    if V < 1e-3:
        return np.zeros(3), np.zeros(3)

    q_dyn = 0.5 * phys.rho * V ** 2          # 動圧
    S = shape.wing_area
    CL, CD = lift_drag_coefficients(alpha, phys)

    # --- 力（ボディ座標） ---------------------------------------------
    # 抗力は速度の逆方向（ボディ座標）
    drag_body = -CD * q_dyn * S * (v_body / V)

    # 揚力は速度に直交し、機体上方寄り。
    # ボディ z-up 規約で α>0（機首上げ）なら揚力は (sin α, 0, cos α)*L 方向にほぼ向く。
    lift_dir_body = np.array([np.sin(alpha), 0.0, np.cos(alpha)])
    lift_body = CL * q_dyn * S * lift_dir_body

    # 横力（簡易: 横滑りに比例）
    side_body = np.array([0.0, -0.5 * q_dyn * S * beta, 0.0])

    force_body = drag_body + lift_body + side_body

    # --- モーメント（ボディ座標） -------------------------------------
    # 1) 静安定: 揚力中心が重心より少し前/後ろにある場合のピッチ復元
    #    M_pitch_restore = -static_margin * Lift  （正の static_margin で復元）
    pitch_restore = -phys.static_margin * (CL * q_dyn * S)

    # 2) 角速度減衰（自然な空気抵抗による回転ダンピング）
    damping_coeff = 0.5 * phys.rho * V * S * shape.wing_chord
    damp_p = -1.0 * damping_coeff * shape.B * omega_body[0]   # ロール減衰
    damp_q = -2.0 * damping_coeff * shape.L * omega_body[1]   # ピッチ減衰
    damp_r = -1.0 * damping_coeff * shape.B * omega_body[2]   # ヨー減衰

    torque_body = np.array([damp_p, pitch_restore + damp_q, damp_r])

    # --- ワールド座標へ ---------------------------------------------
    force_world = body_to_world(force_body, quat_xyzw)
    torque_world = body_to_world(torque_body, quat_xyzw)

    return force_world, torque_world


# ============================================================
# モーター推力（左右独立）
# ============================================================
def motor_forces_and_moments(
    throttle_left: float,
    throttle_right: float,
    shape: ShapeParams,
    motor: MotorParams,
    quat_xyzw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """左右モーターの推力・反トルクを計算（ワールド座標で返す）。

    モーター取付位置（ボディ座標）:
        左: (-Xm, -Ym, mount_z_offset)
        右: (-Xm, +Ym, mount_z_offset)

    推力ベクトル: 既定は +x（前方）。toe_in_left/right [rad] が非ゼロなら、
    左右でヨー方向に振れる（+ で内向き = 左モーターは +y 寄り、右は -y 寄り）。

    モーメント計算: 推力作用点（モーター位置）と CG（cg_offset_x/y/z）の差を
    モーメントアームとし、N = arm × F（ボディ座標）で集約する。
    これにより:
      * mount_z_offset ≠ 0 → スロットル up でピッチ変化（推力線が CG を通らない）
      * toe_in_* ≠ 0 → 等推力でも自然旋回
      * cg_offset_* ≠ 0 → 推力モーメントが幾何中心ではなく CG 基準になる
    といった「製作公差から来る飛びにくさ」が再現される。

    プロペラ反トルクは x 軸まわりに加算（左右逆回転で通常は打ち消し合う）。
    """
    wl = float(np.clip(throttle_left, 0.0, 1.0))
    wr = float(np.clip(throttle_right, 0.0, 1.0))

    Tl = motor.kT * wl ** 2
    Tr = motor.kT * wr ** 2

    pos_l_body = np.array([-shape.Xm, -shape.Ym, motor.mount_z_offset])
    pos_r_body = np.array([-shape.Xm, +shape.Ym, motor.mount_z_offset])
    cg_body = cg_offset_body(shape)
    arm_l = pos_l_body - cg_body
    arm_r = pos_r_body - cg_body

    # toe-in: + で内向き。左モーターは +y 方向、右モーターは -y 方向に推力ベクトルが傾く。
    cl, sl = float(np.cos(motor.toe_in_left)), float(np.sin(motor.toe_in_left))
    cr, sr = float(np.cos(motor.toe_in_right)), float(np.sin(motor.toe_in_right))
    thrust_l_body = Tl * np.array([cl, +sl, 0.0])
    thrust_r_body = Tr * np.array([cr, -sr, 0.0])

    force_body = thrust_l_body + thrust_r_body

    moment_thrust = np.cross(arm_l, thrust_l_body) + np.cross(arm_r, thrust_r_body)

    roll_reaction = (motor.kQ * wl ** 2 * motor.spin_dir_left
                     + motor.kQ * wr ** 2 * motor.spin_dir_right)
    moment_reaction = np.array([roll_reaction, 0.0, 0.0])

    torque_body = moment_thrust + moment_reaction

    force_world = body_to_world(force_body, quat_xyzw)
    torque_world = body_to_world(torque_body, quat_xyzw)
    return force_world, torque_world


# ============================================================
# 大気外乱（風 + Dryden 一次マルコフ近似）
# ============================================================
def update_wind_velocity(
    wind_state: np.ndarray,
    dt: float,
    sigma: float,
    tau: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Dryden 乱流の一次マルコフ（Ornstein–Uhlenbeck）近似で乱流成分を 1 ステップ更新する。

        v_{n+1} = (1 − dt/τ) · v_n  +  σ · √(2·dt/τ) · 𝒩(0, I)

    定常分散が σ² に収束するように係数を選んである。τ は時間相関で、
    τ → ∞ で「ステップごとに同じ風」、τ → 0 で「白色ノイズ」になる。

    Parameters
    ----------
    wind_state : (3,) ndarray  前ステップの乱流速度ベクトル [m/s]
    dt         : 物理ステップ [s]
    sigma      : 乱流強度 σ [m/s]（屋内 0.3、屋外 1〜3 程度）
    tau        : 時間相関 τ [s]（建物近傍 0.5、開けた地表 2〜3）
    rng        : np.random.Generator

    Returns
    -------
    new_state : (3,) ndarray  新しい乱流速度ベクトル
    """
    if sigma <= 0.0 or tau <= 0.0:
        return np.zeros(3)
    a = max(0.0, 1.0 - dt / tau)
    b = sigma * float(np.sqrt(2.0 * dt / tau))
    return a * wind_state + b * rng.normal(size=3)