"""
urdf_generator.py
-----------------
形状パラメータ → URDF (XML) 文字列。

設計判断:
- 機体ボディは「三角プリズム」形状のメッシュで表現する。
  上から見ると等辺三角形（機首が頂点、後縁が底辺 = 翼幅 B）。
- URDF visual には OBJ 形式を使う。
  PyBullet は STL を visual としてレンダリングしないため。
- STL は別途エクスポート用として生成する（CAD ツール等向け）。
- モーター×2 は固定サイズの円柱プリミティブとして base_link に貼り付ける。
- 衝突形状は薄い直方体（box）で近似する（メッシュより高速）。
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

try:
    # パッケージとして import されるとき（通常の使い方）
    from .config import ShapeParams
    from .aerodynamics import compute_inertia_tensor
except ImportError:
    # python3 aircraft_sim/urdf_generator.py のように直接実行されるとき
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
    from aircraft_sim.config import ShapeParams
    from aircraft_sim.aerodynamics import compute_inertia_tensor


# ============================================================
# 固定ビジュアル定数（パラメータ化しない）
# ============================================================
_WING_THICKNESS: float = 0.008   # 機体の板厚 [m]
_MOTOR_RADIUS:   float = 0.018   # モーター半径 [m]
_MOTOR_HEIGHT:   float = 0.022   # モーター長さ [m]


# ============================================================
# STL 生成（三角プリズム）
# ============================================================
def _normal(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """三角形の外向き法線ベクトルを計算（右手系 / 単位ベクトル）。"""
    n = np.cross(v1 - v0, v2 - v0)
    length = float(np.linalg.norm(n))
    return n / length if length > 1e-12 else np.zeros(3)


def build_stl_text(L: float, B: float) -> str:
    """紙飛行機（三角プリズム）の ASCII STL 文字列を生成する。

    座標系（ボディフレーム）:
        x = 機首方向（前方）
        y = 右翼方向
        z = 上方

    三角形の頂点:
        機首先端 : (L/2,    0  )
        右翼端   : (-L/2, +B/2)
        左翼端   : (-L/2, -B/2)

    板厚 _WING_THICKNESS を z 方向に持たせて三角プリズムにする。

    ポリゴン数: 8 面（上下各 1 三角 + 3 辺面 × 各 2 三角）
    """
    hz = _WING_THICKNESS / 2.0

    # 上面頂点（z = +hz）
    nt = np.array([ L / 2,     0.0,  hz])   # 機首
    rt = np.array([-L / 2,  B / 2,  hz])   # 右翼端
    lt = np.array([-L / 2, -B / 2,  hz])   # 左翼端

    # 下面頂点（z = -hz）
    nb = np.array([ L / 2,     0.0, -hz])
    rb = np.array([-L / 2,  B / 2, -hz])
    lb = np.array([-L / 2, -B / 2, -hz])

    # 8 枚の三角形 (v0, v1, v2) — 外向き法線になる巻き順
    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [
        # 上面（法線 +z）
        (nt, rt, lt),
        # 下面（法線 -z）
        (nb, lb, rb),
        # 左前縁（機首〜左翼端、法線は左前方 +x/-y 側）
        (nt, lt, lb),
        (nt, lb, nb),
        # 右前縁（機首〜右翼端、法線は右前方 +x/+y 側）
        (nt, rb, rt),
        (nt, nb, rb),
        # 後縁（左翼端〜右翼端、法線 -x）
        (lt, rt, lb),
        (rt, rb, lb),
    ]

    lines = ["solid paper_airplane"]
    for v0, v1, v2 in triangles:
        n = _normal(v0, v1, v2)
        lines.append(
            f"  facet normal {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}"
        )
        lines.append("    outer loop")
        for v in (v0, v1, v2):
            lines.append(f"      vertex {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid paper_airplane")
    return "\n".join(lines)


def build_obj_text(L: float, B: float) -> str:
    """紙飛行機（三角プリズム）の Wavefront OBJ 文字列を生成する。

    PyBullet の URDF visual メッシュは OBJ 形式を要求するため、
    STL とは別に OBJ も生成する。

    頂点番号（1-indexed）:
        1: 機首上   ( L/2,    0,  hz)
        2: 右翼端上 (-L/2, +B/2,  hz)
        3: 左翼端上 (-L/2, -B/2,  hz)
        4: 機首下   ( L/2,    0, -hz)
        5: 右翼端下 (-L/2, +B/2, -hz)
        6: 左翼端下 (-L/2, -B/2, -hz)
    """
    hz = _WING_THICKNESS / 2.0
    lines = ["# Paper airplane - triangular prism"]
    # 頂点
    for x, y, z in [
        ( L / 2,     0.0,  hz),   # 1 nose top
        (-L / 2,  B / 2,  hz),   # 2 right top
        (-L / 2, -B / 2,  hz),   # 3 left top
        ( L / 2,     0.0, -hz),   # 4 nose bottom
        (-L / 2,  B / 2, -hz),   # 5 right bottom
        (-L / 2, -B / 2, -hz),   # 6 left bottom
    ]:
        lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    lines.append("")
    # 面（外向き法線になる CCW 巻き順、1-indexed）
    for tri in [
        (1, 2, 3),   # 上面
        (4, 6, 5),   # 下面
        (1, 3, 6), (1, 6, 4),   # 左前縁
        (1, 5, 2), (1, 4, 5),   # 右前縁
        (3, 2, 6), (2, 5, 6),   # 後縁
    ]:
        lines.append(f"f {tri[0]} {tri[1]} {tri[2]}")
    return "\n".join(lines)


# ============================================================
# URDF テンプレート
# ============================================================
_URDF_TEMPLATE = """\
<?xml version="1.0"?>
<robot name="aircraft">
  <link name="base_link">

    <!-- ==================== 慣性 ====================
         <origin xyz=...> = CG オフセット（幾何中心 → CG）。
         PyBullet は内部で「ベース座標 = inertial origin = CG」として扱うので、
         ここを動かすだけで重力モーメント・推力アームが自然に変化する。
         <inertia ...> は CG まわりの値（aerodynamics.compute_inertia_tensor が
         平行軸補正済みで返す）。
    -->
    <inertial>
      <origin xyz="{cgx:.6f} {cgy:.6f} {cgz:.6f}" rpy="0 0 0"/>
      <mass value="{mass:.6f}"/>
      <inertia
        ixx="{ixx:.6f}" iyy="{iyy:.6f}" izz="{izz:.6f}"
        ixy="0" ixz="0" iyz="0"/>
    </inertial>

    <!-- ==================== 衝突形状（薄い直方体で近似） ==================== -->
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <box size="{L:.4f} {B:.4f} {H:.4f}"/>
      </geometry>
    </collision>

    <!-- ==================== 視覚: 三角翼ボディ（OBJ メッシュ） ==================== -->
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="{obj_path}"/>
      </geometry>
      <material name="wing_color">
        <color rgba="0.85 0.85 0.90 1.0"/>
      </material>
    </visual>

    <!-- ==================== 視覚: 左モーター ==================== -->
    <visual>
      <origin xyz="{mx:.4f} {my_l:.4f} 0" rpy="0 1.5708 0"/>
      <geometry>
        <cylinder radius="{mot_r:.4f}" length="{mot_h:.4f}"/>
      </geometry>
      <material name="motor_color">
        <color rgba="0.15 0.15 0.15 1.0"/>
      </material>
    </visual>

    <!-- ==================== 視覚: 右モーター ==================== -->
    <visual>
      <origin xyz="{mx:.4f} {my_r:.4f} 0" rpy="0 1.5708 0"/>
      <geometry>
        <cylinder radius="{mot_r:.4f}" length="{mot_h:.4f}"/>
      </geometry>
      <material name="motor_color">
        <color rgba="0.15 0.15 0.15 1.0"/>
      </material>
    </visual>

  </link>
</robot>
"""


def build_urdf_string(shape: ShapeParams, obj_path: str) -> str:
    """形状パラメータと OBJ パスから URDF の XML 文字列を生成する。

    Parameters
    ----------
    shape    : 機体形状パラメータ
    obj_path : 三角翼メッシュ OBJ の絶対パス（PyBullet が visual に使う）
    """
    inertia = compute_inertia_tensor(shape)

    motor_x = -shape.Xm          # モーターは重心より後方
    prop_r = shape.B * 0.08      # プロペラ径（見栄え用）

    return _URDF_TEMPLATE.format(
        mass=shape.M,
        cgx=shape.cg_offset_x,
        cgy=shape.cg_offset_y,
        cgz=shape.cg_offset_z,
        ixx=float(inertia[0]),
        iyy=float(inertia[1]),
        izz=float(inertia[2]),
        L=shape.L,
        B=shape.B,
        H=_WING_THICKNESS,
        obj_path=str(obj_path),
        mx=motor_x,
        my_l=-shape.Ym,
        my_r=+shape.Ym,
        mot_r=_MOTOR_RADIUS,
        mot_h=_MOTOR_HEIGHT,
        prop_r=prop_r,
    )


# ============================================================
# ファイル書き出しユーティリティ
# ============================================================
def write_urdf_to_tempfile(shape: ShapeParams) -> str:
    """OBJ + URDF を一時ファイルに書き出し、URDF パスを返す。

    PyBullet はファイルパスからのみ URDF をロードできる。
    visual には OBJ を使う（PyBullet は STL を visual レンダリングしない）。
    """
    obj_tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".obj", delete=False, encoding="utf-8"
    )
    obj_tmp.write(build_obj_text(shape.L, shape.B))
    obj_tmp.close()

    urdf_tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".urdf", delete=False, encoding="utf-8"
    )
    urdf_tmp.write(build_urdf_string(shape, obj_path=obj_tmp.name))
    urdf_tmp.close()

    return urdf_tmp.name


def write_urdf_to_path(shape: ShapeParams, path: str | Path) -> Path:
    """URDF / OBJ / STL を指定パスに書き出す。

    path が "foo/bar.urdf" のとき:
        foo/bar.urdf  ← PyBullet がロードする URDF（OBJ を参照）
        foo/bar.obj   ← URDF visual が参照するメッシュ
        foo/bar.stl   ← エクスポート用（CAD ツール等向け）
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    obj_path = path.with_suffix(".obj")
    obj_path.write_text(build_obj_text(shape.L, shape.B), encoding="utf-8")

    stl_path = path.with_suffix(".stl")
    stl_path.write_text(build_stl_text(shape.L, shape.B), encoding="utf-8")

    path.write_text(build_urdf_string(shape, obj_path=str(obj_path)), encoding="utf-8")

    return path


# ============================================================
# 形状図（PNG）生成
# ============================================================
def draw_shape_diagram(shape: ShapeParams, name: str, out_path: "str | Path") -> None:
    """三角翼の上面図・側面図を PNG で保存する。

    Parameters
    ----------
    shape    : 機体形状パラメータ
    name     : タイトルに使う機体名
    out_path : 保存先 PNG パス
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import Polygon as MplPolygon

    H = _WING_THICKNESS
    fig, (ax_top, ax_side) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"Paper Airplane — {name}\n"
        f"L={shape.L:.3f} m   B={shape.B:.3f} m   M={shape.M * 1000:.0f} g   "
        f"Xm={shape.Xm:.3f} m   Ym={shape.Ym:.3f} m   "
        f"S={shape.wing_area * 1e4:.0f} cm²   MAC={shape.wing_chord:.3f} m",
        fontsize=10,
    )

    # ── 上面図（三角形） ─────────────────────────────────────
    ax_top.set_title("Top View  (looking down ↓Z)", fontsize=10)
    ax_top.set_xlabel("X  forward [m]")
    ax_top.set_ylabel("Y  span [m]")
    ax_top.set_aspect("equal")

    # 翼（三角形ポリゴン）
    tri_xy = [
        ( shape.L / 2,  0.0),
        (-shape.L / 2,  shape.B / 2),
        (-shape.L / 2, -shape.B / 2),
    ]
    ax_top.add_patch(MplPolygon(
        tri_xy, closed=True,
        linewidth=1.8, edgecolor="steelblue", facecolor="lightsteelblue",
        alpha=0.75, label="Wing",
    ))

    # モーター位置（後方 Xm、左右 ±Ym）
    for ym, lbl in [(+shape.Ym, "R-motor"), (-shape.Ym, "L-motor")]:
        ax_top.plot(-shape.Xm, ym, "o", color="crimson",
                    markersize=9, zorder=5)
        ax_top.annotate(lbl, (-shape.Xm, ym), xytext=(6, 4),
                        textcoords="offset points", fontsize=7.5, color="crimson")

    # 重心
    ax_top.plot(0, 0, "k+", markersize=14, markeredgewidth=2.2, label="CG", zorder=6)

    # 寸法注記 — L（前後）
    mg = max(shape.B, shape.L) * 0.22
    ay = -shape.B / 2 - mg * 0.55
    ax_top.annotate("", xy=( shape.L / 2, ay), xytext=(-shape.L / 2, ay),
                    arrowprops=dict(arrowstyle="<->", color="dimgray", lw=1.2))
    ax_top.text(0, ay - mg * 0.15, f"L = {shape.L:.3f} m",
                ha="center", va="top", fontsize=8.5, color="dimgray")

    # 寸法注記 — B（左右）
    ax2 = -shape.L / 2 - mg * 0.55
    ax_top.annotate("", xy=(ax2,  shape.B / 2), xytext=(ax2, -shape.B / 2),
                    arrowprops=dict(arrowstyle="<->", color="dimgray", lw=1.2))
    ax_top.text(ax2 - mg * 0.1, 0, f"B = {shape.B:.3f} m",
                ha="right", va="center", fontsize=8.5, color="dimgray", rotation=90)

    ax_top.set_xlim(-shape.L / 2 - mg, shape.L / 2 + mg)
    ax_top.set_ylim(-shape.B / 2 - mg, shape.B / 2 + mg)
    ax_top.grid(True, alpha=0.25)
    ax_top.axhline(0, color="gray", lw=0.6, ls="--")
    ax_top.axvline(0, color="gray", lw=0.6, ls="--")
    ax_top.legend(fontsize=8.5, loc="upper right")

    # ── 側面図（XZ 平面）──────────────────────────────────────
    ax_side.set_title("Side View  (looking from +Y →)", fontsize=10)
    ax_side.set_xlabel("X  forward [m]")
    ax_side.set_ylabel("Z  up [m]")
    ax_side.set_aspect("equal")

    # 翼断面（超薄い直方体→ほぼ線）
    ax_side.add_patch(mpatches.FancyBboxPatch(
        (-shape.L / 2, -H / 2), shape.L, H,
        boxstyle="square,pad=0",
        linewidth=1.5, edgecolor="steelblue", facecolor="lightsteelblue",
        label="Wing profile",
    ))

    # モーター（板の上面に配置）
    mz = H / 2 + _MOTOR_RADIUS
    for ym in (+shape.Ym, -shape.Ym):
        ax_side.add_patch(plt.Circle((-shape.Xm, mz), _MOTOR_RADIUS,
                                     color="crimson", zorder=5))
    ax_side.annotate("L/R motors", (-shape.Xm, mz),
                     xytext=(6, 4), textcoords="offset points",
                     fontsize=7.5, color="crimson")

    # Xm 注記
    zm_ann = -H / 2 - _MOTOR_RADIUS * 2.5
    ax_side.annotate("", xy=(-shape.Xm, zm_ann), xytext=(0, zm_ann),
                     arrowprops=dict(arrowstyle="<->", color="dimgray", lw=1.2))
    ax_side.text(-shape.Xm / 2, zm_ann - _MOTOR_RADIUS * 0.8,
                 f"Xm = {shape.Xm:.3f} m",
                 ha="center", va="top", fontsize=8.5, color="dimgray")

    # 重心
    ax_side.plot(0, 0, "k+", markersize=14, markeredgewidth=2.2, label="CG", zorder=6)

    smg = shape.L * 0.25
    ax_side.set_xlim(-shape.L / 2 - smg, shape.L / 2 + smg)
    top_z = mz + _MOTOR_RADIUS + smg * 0.5
    bot_z = zm_ann - _MOTOR_RADIUS * 1.5
    ax_side.set_ylim(bot_z, top_z)
    ax_side.grid(True, alpha=0.25)
    ax_side.axhline(0, color="gray", lw=0.6, ls="--")
    ax_side.axvline(0, color="gray", lw=0.6, ls="--")
    ax_side.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def draw_comparison_diagram(
    patterns: "list[tuple[str, ShapeParams]]",
    out_path: "str | Path",
) -> None:
    """3 パターンの上面図を 1 枚に並べて比較 PNG を保存する。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    n = len(patterns)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    fig.suptitle("Paper Airplane Shape Comparison  (Top View)", fontsize=13, y=1.02)

    colors = ["#5B9BD5", "#70AD47", "#ED7D31"]

    for ax, (name, shape), color in zip(axes, patterns, colors):
        tri_xy = [
            ( shape.L / 2,  0.0),
            (-shape.L / 2,  shape.B / 2),
            (-shape.L / 2, -shape.B / 2),
        ]
        ax.add_patch(MplPolygon(
            tri_xy, closed=True,
            linewidth=1.8, edgecolor=color,
            facecolor=color, alpha=0.45,
        ))
        for ym in (+shape.Ym, -shape.Ym):
            ax.plot(-shape.Xm, ym, "o", color="crimson", markersize=8, zorder=5)
        ax.plot(0, 0, "k+", markersize=12, markeredgewidth=2, zorder=6)

        mg = max(shape.B, shape.L) * 0.22
        ax.set_xlim(-shape.L / 2 - mg, shape.L / 2 + mg)
        ax.set_ylim(-shape.B / 2 - mg, shape.B / 2 + mg)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.2)
        ax.axhline(0, color="gray", lw=0.5, ls="--")
        ax.axvline(0, color="gray", lw=0.5, ls="--")
        ax.set_title(
            f"{name}\nL={shape.L:.2f}  B={shape.B:.2f}  M={shape.M*1000:.0f}g",
            fontsize=10,
        )
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# __main__: インタラクティブ形状エディタ
#   スライダーで L/B/M/Xm/Ym をリアルタイム調整し、
#   Save スライダーを右端まで動かすと名前を入力して保存。
#
# 実行方法:
#   cd <repo_root>
#   .venv/bin/python3 -m aircraft_sim.urdf_generator
# ============================================================
if __name__ == "__main__":
    import sys
    import time
    from pathlib import Path as _Path

    _REPO_ROOT = _Path(__file__).resolve().parent.parent
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

    import pybullet as p
    import pybullet_data

    SAVE_ROOT = _REPO_ROOT / "saved" / "shapes"
    SAVE_ROOT.mkdir(parents=True, exist_ok=True)

    # ── PyBullet セットアップ ──────────────────────────────
    client = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=client)
    p.setGravity(0, 0, 0, physicsClientId=client)   # 重力なし（形状確認専用）
    p.loadURDF("plane.urdf", physicsClientId=client)

    # 斜め俯瞰カメラ（上面の三角形が見やすい角度）
    p.resetDebugVisualizerCamera(
        cameraDistance=1.6,
        cameraYaw=20,
        cameraPitch=-40,
        cameraTargetPosition=[0.0, 0.0, 0.0],
        physicsClientId=client,
    )

    # ── スライダー定義 ────────────────────────────────────
    #                        name                   min    max  default
    sl_L    = p.addUserDebugParameter("L  全長 [m]",       0.001, 2.00, 0.40, physicsClientId=client)
    sl_B    = p.addUserDebugParameter("B  翼幅 [m]",       0.001, 2.00, 0.50, physicsClientId=client)
    sl_M    = p.addUserDebugParameter("M  質量 [g]",      1.0, 500.0, 100.0, physicsClientId=client)
    sl_Xm   = p.addUserDebugParameter("Xm モーター前後 [m]", 0.001, 0.49, 0.14, physicsClientId=client)
    sl_Ym   = p.addUserDebugParameter("Ym モーター左右 [m]", 0.001, 0.74, 0.12, physicsClientId=client)
    sl_save = p.addUserDebugParameter("── Save（右端まで動かす） ──", 0.0, 1.0, 0.0, physicsClientId=client)

    def _read_shape() -> ShapeParams:
        L  = round(p.readUserDebugParameter(sl_L,  physicsClientId=client), 3)
        B  = round(p.readUserDebugParameter(sl_B,  physicsClientId=client), 3)
        M  = round(p.readUserDebugParameter(sl_M,  physicsClientId=client) / 1000.0, 4)
        Xm = round(min(p.readUserDebugParameter(sl_Xm, physicsClientId=client), L * 0.47), 3)
        Ym = round(min(p.readUserDebugParameter(sl_Ym, physicsClientId=client), B * 0.47), 3)
        return ShapeParams(L=L, B=B, M=M, Xm=Xm, Ym=Ym)

    def _save(shape: ShapeParams) -> None:
        """ターミナルで名前を入力して saved/shapes/{name}/ に保存する。"""
        print("\n" + "=" * 50)
        print(f"  現在の形状:")
        print(f"    L={shape.L} m   B={shape.B} m   M={shape.M*1000:.0f} g")
        print(f"    Xm={shape.Xm} m   Ym={shape.Ym} m")
        print(f"    翼面積 S={shape.wing_area*1e4:.1f} cm²   MAC={shape.wing_chord:.3f} m")
        name = input("  保存名を入力してください（空 Enter でキャンセル）: ").strip()
        if not name:
            print("  キャンセルしました。")
            return

        out_dir = SAVE_ROOT / name
        out_dir.mkdir(parents=True, exist_ok=True)

        write_urdf_to_path(shape, out_dir / f"{name}.urdf")
        draw_shape_diagram(shape, name, out_dir / f"{name}.png")

        print(f"  → {out_dir}/")
        print(f"     {name}.urdf  {name}.stl  {name}.png  を保存しました。")
        print("=" * 50 + "\n")

    # ── メインループ ──────────────────────────────────────
    aircraft_id: int | None = None
    prev_shape: ShapeParams | None = None
    save_was_high = False
    last_reload_time = 0.0
    RELOAD_INTERVAL = 0.12   # 秒: 再ロードの最小間隔（ちらつき防止）
    label_id: int | None = None

    print("=" * 55)
    print("  PyBullet 形状エディタ")
    print("  スライダーで形状を調整し、Save スライダーで保存。")
    print("  ウィンドウを閉じると終了します。")
    print("=" * 55 + "\n")

    try:
        while p.isConnected(client):
            now = time.time()
            shape = _read_shape()
            save_val = p.readUserDebugParameter(sl_save, physicsClientId=client)

            # Save トリガー（0→1 の立ち上がり）
            if save_val > 0.85 and not save_was_high:
                save_was_high = True
                _save(shape)
            elif save_val < 0.15:
                save_was_high = False

            # 形状が変わり、かつリロード間隔を超えたとき再ロード
            if shape != prev_shape and (now - last_reload_time) > RELOAD_INTERVAL:
                if aircraft_id is not None:
                    p.removeBody(aircraft_id, physicsClientId=client)
                if label_id is not None:
                    p.removeUserDebugItem(label_id, physicsClientId=client)

                urdf_tmp = write_urdf_to_tempfile(shape)
                aircraft_id = p.loadURDF(
                    urdf_tmp,
                    basePosition=[0.0, 0.0, 0.05],
                    physicsClientId=client,
                )
                label_id = p.addUserDebugText(
                    f"L={shape.L:.3f}  B={shape.B:.3f}  M={shape.M*1000:.0f}g\n"
                    f"S={shape.wing_area*1e4:.0f}cm²  Xm={shape.Xm:.3f}  Ym={shape.Ym:.3f}",
                    textPosition=[0.0, 0.0, 0.25],
                    textColorRGB=[0.05, 0.05, 0.05],
                    textSize=1.3,
                    physicsClientId=client,
                )

                prev_shape = shape
                last_reload_time = now

            p.stepSimulation(physicsClientId=client)
            time.sleep(1.0 / 60.0)

    except Exception:
        pass
    finally:
        if p.isConnected(client):
            p.disconnect(client)

    print("終了しました。")
