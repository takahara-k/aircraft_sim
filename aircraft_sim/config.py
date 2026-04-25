"""
config.py
---------
シミュレータで使用する全パラメータの一元管理。

設計意図:
- 機体形状は「等辺三角翼（デルタ翼）」を前提とする。
  上面視: 機首頂点 (L/2, 0)、右翼端 (-L/2, +B/2)、左翼端 (-L/2, -B/2)
- 翼面積・平均空力翼弦 (MAC)・アスペクト比はすべて三角形から導出する。
- 空力係数 (CL_alpha, k_induced) は FullConfig.__post_init__ でアスペクト比から自動計算。
- すべて dataclass にすることで、RL環境からの動的書き換えとシリアライズを容易に。

# 想定機体クラス（オーダー）
このシミュレータが第一義に想定するのは、
  「ESP32 + 716 ブラシモータ ×2 + 45mm プロペラ + LiPo 150mAh×2 + スパイカメラ」
を A3 級紙翼に載せた **60〜75g 級・超小型モータグライダー** です。
力のオーダーはおおむね次のとおり（README 参照）:
  - 重力 W ≈ 0.59 〜 0.74 N （= mg, m=60〜75g）
  - 必要揚力 ≈ 0.59 〜 0.74 N（定常滑空で W に釣り合う）
  - 巡航抗力 ≈ 0.08 〜 0.15 N（CD ≒ 0.07, L/D ≒ 8.8 を想定）
  - 必要推力 ≈ 0.08 〜 0.15 N（抗力 ≒ 推力）
  - 2 モーター最大静止推力 ≈ 0.31 N（716 + 45mm prop, ≒32 gf）
  - 巡航速度 ≈ 5 〜 8 m/s
  - 翼面積 ≈ 0.015 〜 0.030 m²

このオーダーに収まるように MotorParams.kT・PhysicsParams.static_margin
などのデフォルトを調整している。タマコロ級 (35g) 等のもっと小さい機体も
shape を上書きすれば同じパラメータ群でそれらしく動く設計。
"""
import math
from dataclasses import dataclass, field, replace, asdict
from typing import Tuple


@dataclass
class ShapeParams:
    """機体の形状を定義する 5 つの主要パラメータ（等辺三角翼専用）。

    上面視形状: 機首頂点 (L/2, 0)、右翼端 (-L/2, +B/2)、左翼端 (-L/2, -B/2)

    既定値は 70 g 級・超小型モータグライダーを想定:
      - L=0.21 m, B=0.30 m  →  S = 0.0315 m²  (A3 紙翼を想定した有効投影面積)
      - M=0.070 kg          →  W = 0.687 N
      - 716 モーター (1個 ≒ 3 g) を 2 個搭載 → motor_mass=0.003

    Attributes
    ----------
    L : 機体全長 [m]              — 三角形の高さ（機首〜後縁）= ルート翼弦
    B : 翼幅 [m]                 — 後縁底辺の長さ
    M : 機体質量 [kg]             — 機体総質量（モーターを含む）
    Xm: モーター後方距離 [m]       — 重心からのピッチ/ヨートルクアーム
    Ym: モーター左右半幅 [m]       — 重心からのロール/ヨートルクアーム
    motor_mass: モーター 1 個の質量 [kg]
        慣性テンソル計算に使用（= 翼質量 + 2*motor_mass で M に整合させる）。
        既定 0.003 kg は 716 ブラシモータ単体 (≒3 g) を想定。
    """
    L: float = 0.21
    B: float = 0.30
    M: float = 0.070
    Xm: float = 0.07
    Ym: float = 0.05

    # ---- 固定寸法パラメータ -----------------------------------------------
    wing_thickness: float = 0.005   # 機体板厚 [m]（ケント紙＋補強で〜5mm 等価）
    motor_radius: float = 0.0035    # モーター（円柱）半径 [m]（716 = φ7mm）
    motor_height: float = 0.016     # モーター高さ [m]（716 = 16mm）
    motor_mass: float = 0.003       # モーター 1 個の質量 [kg]（716 ≒ 3 g）

    # ---- 製作公差 / 非対称性（剛体としての不安定さ） ------------------------
    # CG オフセット: バッテリ位置・部品配置のズレで CG が幾何中心から動く [m]。
    # 紙工作・手はんだの個体差を再現する。+x で前寄り、+y で右寄り、+z で上寄り。
    # URDF の <inertial><origin> に反映され、PyBullet の getBasePositionAndOrientation
    # が返すのも「CG 位置」なので、ここを変えるだけで自然に偏った姿勢で釣り合う。
    cg_offset_x: float = 0.0
    cg_offset_y: float = 0.0
    cg_offset_z: float = 0.0

    # ---- 三角翼から導出するプロパティ ----------------------------------------
    @property
    def wing_area(self) -> float:
        """基準翼面積 S = B * L / 2 [m²]（等辺三角形の面積）"""
        return 0.5 * self.B * self.L

    @property
    def wing_chord(self) -> float:
        """平均空力翼弦 MAC = 2L/3 [m]（等辺三角形の MAC）"""
        return 2.0 * self.L / 3.0

    @property
    def aspect_ratio(self) -> float:
        """アスペクト比 AR = B² / S"""
        return self.B ** 2 / self.wing_area


@dataclass
class PhysicsParams:
    """空気力学・環境の物理定数。

    CL_alpha・k_induced は FullConfig.__post_init__ でアスペクト比から自動上書きされる。
    ここのデフォルトは AR ≈ 2.86（B=0.30, L=0.21 の三角翼）を想定した初期値。

    紙翼・低レイノルズ数 (Re ≈ 5e4) の特性として:
      - CD0 が大きい（〜0.07: 日大の模型紙飛行機実測値）
      - 最大揚抗比 L/D ≈ 6〜9（同実測 8.82）
    """
    rho: float = 1.225           # 空気密度 [kg/m^3] (海面標準大気)
    g: float = 9.81              # 重力加速度 [m/s^2]
    CL_alpha: float = 3.6        # 揚力傾斜 [1/rad]（FullConfig で AR から上書き）
    CL0: float = 0.1             # 迎角ゼロ時の揚力係数（三角翼はキャンバー小）
    CD0: float = 0.07            # 寄生抗力係数（紙翼・低 Re 実測値オーダー）
    k_induced: float = 0.16      # 誘導抗力係数（FullConfig で AR から上書き）
    CL_max: float = 1.2          # 失速上限（三角翼の渦揚力は非線形だが簡易的に制限）
    # 静安定マージン: 揚力中心と重心のオフセット [m]（正＝ピッチダウン復元）。
    # 典型値は MAC の 5〜15 %。MAC = 2L/3 = 0.14 m（既定機）に対して ≒ 11 % の保守値。
    # 小型機のスケールに自動追従させたい場合は MAC ベースで持つことも可能。
    static_margin: float = 0.015


@dataclass
class MotorParams:
    """モーター・プロペラのモデル。

    推力 T = kT * w^2、反トルク Q = kQ * w^2 という古典的モデル。
    w は規格化された 0〜1 のスロットル指令とする。

    既定値は 716 ブラシモータ + 45mm プロペラ × 2 個構成を想定:
      - 1 個あたり最大静止推力 ≒ 16 gf = 0.157 N → kT = 0.157
      - 1 個あたり反トルク ≒ 2.5 mN·m → kQ = 0.0025
      - 2 個合計 ≒ 32 gf = 0.31 N（70 g 機体に対して T/W ≒ 0.45）

    注: w² モデルなので w=0.5 では推力 0.5²=25%、つまり 1 個 0.04 N。
    """
    kT: float = 0.157            # 推力係数 [N]（w=1 で 1 個あたり 0.157 N）
    kQ: float = 0.0025           # 反トルク係数 [N·m]（w=1 で 1 個あたり 2.5 mN·m）
    spin_dir_left: int = +1      # 左モーターの回転方向 (+1 / -1)
    spin_dir_right: int = -1     # 右モーター（反対回転で反トルクを打ち消す設計）

    # ---- 推力線ズレ（剛体としての不安定さ） --------------------------------
    # mount_z_offset: モーターが翼面（z=0）からどれだけ上下に離れて取り付くか [m]。
    #   +z で翼上面に乗っている状態。CG (z=cg_offset_z) との Δz だけ生じる
    #   推力アームがピッチモーメントを生む（スロットル up でピッチダウン等）。
    # toe_in_left/right: モーター軸の内向き／外向きヨー角 [rad]。+ で内向き（toe-in）。
    #   左右非対称にすると、両モーター同推力でも自然に旋回する。
    # 既定 0 は完全対称。± 数 mm／± 数 deg を入れると現実的な「飛びにくさ」になる。
    mount_z_offset: float = 0.0
    toe_in_left: float = 0.0
    toe_in_right: float = 0.0


@dataclass
class WindParams:
    """大気外乱モデル（速度ベース）。

    実装方針:
      - 風を「力 [N]」ではなく「ワールド座標の風速 [m/s]」として持つ。
      - 機体の対気速度は v_air = v_aircraft − v_wind で計算し、
        既存の空力モデル（揚力・抗力・モーメント）にそのまま流す。
      - これにより、機体サイズや姿勢に応じて自然なオーダーの力が発生する。

    乱流モデル（Dryden の一次マルコフ近似 / Ornstein–Uhlenbeck）:

        v_turb_{n+1} = (1 − dt/τ) · v_turb_n  +  σ · √(2·dt/τ) · 𝒩(0, 1)

      σ = turbulence_sigma : 乱流強度 [m/s]。屋内 0.3、屋外穏やか 1.0、屋外強風 2〜3。
      τ = turbulence_tau   : 時間相関 [s]。建物近傍 0.5、開けた地表 2〜3、上空 5〜10。

    総風速:  v_wind = mean_world + v_turb

    Attributes
    ----------
    mean_world : 定常風ベクトル [m/s]（ワールド座標、x=東/前向き等は使い手が決める）
    turbulence_sigma : 乱流強度 [m/s]（0 で乱流オフ）
    turbulence_tau   : 乱流の時間相関 [s]
    """
    mean_world: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    turbulence_sigma: float = 0.0
    turbulence_tau: float = 2.0


@dataclass
class SimParams:
    """シミュレーション実行時のパラメータ。"""
    dt: float = 1.0 / 240.0      # PyBullet 標準ステップ
    max_steps: int = 240 * 30    # 最大 30 秒
    initial_height: float = 5.0  # 投下開始高度 [m]
    # 初期速度（前方=+x, 右=+y, 上=+z）。
    # 既定は (0,0,0) — つまり「静止状態からの放出」= 自由落下／投擲挙動の検証に使える。
    # 滑空テスト等で初速を持たせたい場合は run_single_flight.py の --init-vx などで指定する。
    initial_velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    # 終端条件
    crash_z: float = 0.1         # この高度以下で墜落判定
    inverted_threshold: float = 1.5  # |roll|>1.5rad かつ低高度で墜落

    # リアルタイム同期
    # 0.0 = 速度制限なし（フリーラン）、0.8 = 実時間の 0.8 倍速で進む
    realtime_scale: float = 0.0

    # GUI / 録画
    use_gui: bool = True
    show_time_scale: bool = True  # GUI 時: シム時間・壁時計・倍率 (t_sim / t_real) など
    record_video: bool = False
    video_path: str = "saved/flight/flight.mp4"
    log_path: str = "saved/flight/flight.csv"


@dataclass
class FullConfig:
    """4つの設定を束ねる便利クラス。

    __post_init__ でアスペクト比から CL_alpha・k_induced を自動計算し PhysicsParams に反映する。
    明示的に PhysicsParams を渡した場合も上書きされる（意図的な設計）。
    """
    shape: ShapeParams = field(default_factory=ShapeParams)
    physics: PhysicsParams = field(default_factory=PhysicsParams)
    motor: MotorParams = field(default_factory=MotorParams)
    sim: SimParams = field(default_factory=SimParams)
    wind: WindParams = field(default_factory=WindParams)

    def __post_init__(self) -> None:
        """三角翼のアスペクト比から空力係数を自動計算して PhysicsParams に反映する。

        Prandtl 有限翼補正:
            CL_alpha = 2π / (1 + 2/AR)
        誘導抗力係数（Oswald 効率 e = 0.75 を仮定）:
            k_induced = 1 / (π · AR · e)
        """
        AR = self.shape.aspect_ratio
        CL_alpha = 2.0 * math.pi / (1.0 + 2.0 / AR)
        k_induced = 1.0 / (math.pi * AR * 0.75)
        self.physics = replace(self.physics, CL_alpha=CL_alpha, k_induced=k_induced)

    def to_dict(self) -> dict:
        return {
            "shape": asdict(self.shape),
            "physics": asdict(self.physics),
            "motor": asdict(self.motor),
            "sim": asdict(self.sim),
            "wind": asdict(self.wind),
        }