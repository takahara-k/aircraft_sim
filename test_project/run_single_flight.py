"""
run_single_flight.py
--------------------
単一の機体構成（等辺三角翼）で飛行をシミュレートし、GUI 表示・動画録画・CSV ログを出力する。
Vxはm/s
python3 test_project/run_single_flight.py \
    --shape tamakoro \
    --name flight_tamakoro_vx10 \
    --init-vx 10.0 \
    --left-w 0 \
    --right-w 0 \
    --no-gui

python3 test_project/run_single_flight.py \
    --shape motor_separated \
    --name flight_motor_sep_vx5 \
    --init-vx 5.0 \
    --left-w 0 \
    --right-w 0 \
    --no-gui

python3 test_project/run_single_flight.py \
    --shape motor_separated \
    --name flight_motor_sep_vx20_vy20 \
    --init-vx 20.0 \
    --init-vy 20.0 \
    --left-w 0 \
    --right-w 0 \
    --no-gui


python3 test_project/run_single_flight.py \
    --control \
    --init-vx 5.0 \
    --shape motor_separated \
    --name flight_control_movie

# ─────────────────────────────────────────────────────────────────
# 剛体としての不安定さ（製作公差）と大気外乱の実行例
#   --cg-x/y/z [m]       : CG（重心）が幾何中心からズレる量
#   --motor-z  [m]       : モーター取付面の Z オフセット（推力線が CG を通らない）
#   --toe-l-deg / -r-deg : 左右モーター toe-in 角 [deg]（+ で内向き）
#   --wind-x/y/z         : 定常風 [m/s]
#   --turb-sigma         : 乱流強度 σ [m/s]（0 で無効）
#   --turb-tau           : 乱流の時間相関 τ [s]
# ─────────────────────────────────────────────────────────────────

# (1) 比較用ベースライン: 6 m/s で投擲、外乱・非対称ゼロ
python3 test_project/run_single_flight.py \
    --name flight_complex_clean \
    --init-vx 6.0 --left-w 0 --right-w 0 --no-gui

# (2) CG が前 5 mm・右 3 mm にずれた機体を自由落下
#     → 重力モーメントで自然に機首下げ＋右ロールしながら落ちる
python3 test_project/run_single_flight.py \
    --name flight_complex_cg \
    --cg-x 0.005 --cg-y 0.003 \
    --left-w 0 --right-w 0 --no-gui

# (3) 推力線が CG より 8 mm 上に乗った機体を両モーター 0.6 で水平投擲
#     → スロットル up でピッチダウンモーメントが出る（自然な機首突っ込み）
python3 test_project/run_single_flight.py \
    --name flight_complex_thrust_offset \
    --init-vx 6.0 --motor-z 0.008 \
    --left-w 0.6 --right-w 0.6 --no-gui

# (4) 左モーターだけ 3deg 内向き（toe-in）。両モーター同推力でも自然に旋回
python3 test_project/run_single_flight.py \
    --name flight_complex_toe_in \
    --init-vx 6.0 --toe-l-deg 3.0 \
    --left-w 0.5 --right-w 0.5 --no-gui

# (5) 横風 2 m/s + 屋外穏やか相当の乱流（σ=1.0, τ=2.0）
python3 test_project/run_single_flight.py \
    --name flight_complex_wind \
    --init-vx 6.0 \
    --wind-y 2.0 --turb-sigma 1.0 --turb-tau 2.0 \
    --left-w 0.4 --right-w 0.4 --no-gui

# (6) 全部入り: 製作公差 + 推力線ズレ + toe + 横風 + 乱流
#     実機の手作り超小型機の "とりあえず作ってみた" 状態にいちばん近い
python3 test_project/run_single_flight.py \
    --name flight_complex_full_control \
    --shape gliders_cool \
    --init-vx 6.0 \
    --cg-x 0.005 --cg-y 0.002 --motor-z 0.006 \
    --toe-l-deg 2.0 --toe-r-deg -1.0 \
    --wind-x -1.5 --wind-y 1.0 --turb-sigma 0.8 --turb-tau 2 \
    --control

  キー操作:
    Q / A  : 左モーター +0.05 / -0.05
    E / D  : 右モーター +0.05 / -0.05
    W / S  : 両モーター +0.05 / -0.05
    Space  : 両モーター → 0 にリセット

  --marker-spacing N  : 前方距離マーカーの間隔 [m]（デフォルト 5 m）
  --marker-count  N   : 距離マーカーの個数（デフォルト 10 個）

"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import dataclasses
import datetime
import io
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pybullet as p

from aircraft_sim import (
    AircraftEnv,
    FullConfig,
    ShapeParams,
    SimParams,
    MotorParams,
    WindParams,
)


class _Tee(io.TextIOBase):
    """stdout を端末とファイルに同時に書き出す。"""

    def __init__(self, terminal: io.TextIOBase, log_file: io.TextIOBase):
        self._term = terminal
        self._file = log_file

    def write(self, data: str) -> int:
        self._term.write(data)
        self._file.write(data)
        return len(data)

    def flush(self) -> None:
        self._term.flush()
        self._file.flush()


def draw_aircraft_diagram(shape: ShapeParams, out_path: Path) -> None:
    """ShapeParams から上面図・側面図を描画して PNG 保存する（等辺三角翼対応）。"""
    # PyBullet の GL ウィンドウが開いたあとに呼ばれるため、
    # pyplot をファイル出力専用バックエンドに一時切り替えてから描画する。
    plt.switch_backend("agg")
    mac = shape.wing_chord    # 2L/3
    S   = shape.wing_area     # 0.5 * B * L
    AR  = shape.aspect_ratio
    H   = shape.wing_thickness
    mh  = shape.motor_height
    mr  = shape.motor_radius

    fig, (ax_top, ax_side) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"Delta-Wing Shape Diagram\n"
        f"L={shape.L} m   B={shape.B} m   M={shape.M} kg   "
        f"S={S:.4f} m²   AR={AR:.2f}   MAC={mac:.3f} m",
        fontsize=10,
    )

    # ── 上面図 (Top View: XY 平面, Z 軸下向きに見る) ──────────────────
    ax_top.set_title("Top View  (looking down ↓Z)", fontsize=10)
    ax_top.set_xlabel("X  forward [m]")
    ax_top.set_ylabel("Y  right [m]")
    ax_top.set_aspect("equal")

    # 三角翼本体（等辺三角形: 機首頂点・右翼端・左翼端）
    tri_xy = np.array([
        [ shape.L / 2,     0.0         ],
        [-shape.L / 2,  shape.B / 2   ],
        [-shape.L / 2, -shape.B / 2   ],
    ])
    ax_top.add_patch(mpatches.Polygon(
        tri_xy, closed=True, linewidth=1.5,
        edgecolor="navy", facecolor="lightsteelblue", alpha=0.75, label="Delta Wing",
    ))
    # CG（原点）と三角形重心（-L/6）
    ax_top.plot(0, 0, "k+", markersize=14, markeredgewidth=2, label="CG (origin)", zorder=6)
    ax_top.plot(-shape.L / 6, 0, "b^", markersize=8, label="Centroid (−L/6)", zorder=6)
    # モーター
    for ym, lbl in [(-shape.Ym, "R-motor"), (+shape.Ym, "L-motor")]:
        ax_top.add_patch(plt.Circle((-shape.Xm, ym), mr, color="crimson", zorder=5))
        ax_top.annotate(lbl, (-shape.Xm, ym), xytext=(5, 5),
                        textcoords="offset points", fontsize=7, color="crimson")
    # 寸法注記: L
    ax_top.annotate("", xy=(shape.L / 2, -shape.B / 2 * 1.15),
                    xytext=(-shape.L / 2, -shape.B / 2 * 1.15),
                    arrowprops=dict(arrowstyle="<->", color="gray"))
    ax_top.text(0, -shape.B / 2 * 1.22, f"L={shape.L} m",
                ha="center", va="top", fontsize=8, color="gray")
    # 寸法注記: B
    ax_top.annotate("", xy=(-shape.L / 2 * 1.15, shape.B / 2),
                    xytext=(-shape.L / 2 * 1.15, -shape.B / 2),
                    arrowprops=dict(arrowstyle="<->", color="gray"))
    ax_top.text(-shape.L / 2 * 1.2, 0, f"B={shape.B} m",
                ha="right", va="center", fontsize=8, color="gray", rotation=90)
    # MAC 注記（重心位置を中心に表示）
    ax_top.annotate("", xy=(-shape.L / 6 + mac / 2, 0),
                    xytext=(-shape.L / 6 - mac / 2, 0),
                    arrowprops=dict(arrowstyle="<->", color="steelblue"))
    ax_top.text(-shape.L / 6, shape.B * 0.06,
                f"MAC={mac:.3f} m", ha="center", va="bottom", fontsize=7, color="steelblue")

    mg = max(shape.B, shape.L) * 0.28
    ax_top.set_xlim(-shape.L / 2 - mg, shape.L / 2 + mg)
    ax_top.set_ylim(-shape.B / 2 - mg, shape.B / 2 + mg)
    ax_top.grid(True, alpha=0.25)
    ax_top.axhline(0, color="gray", lw=0.5, ls="--")
    ax_top.axvline(0, color="gray", lw=0.5, ls="--")
    ax_top.legend(fontsize=8, loc="upper right")

    # ── 側面図 (Side View: XZ 平面, +Y 方向から見る) ──────────────────
    ax_side.set_title("Side View  (looking from +Y →)", fontsize=10)
    ax_side.set_xlabel("X  forward [m]")
    ax_side.set_ylabel("Z  up [m]")
    ax_side.set_aspect("equal")

    # 中心線断面: 機首から後縁へのくさび形（上面が斜め、下面が水平）
    ax_side.fill(
        [ shape.L / 2, -shape.L / 2, -shape.L / 2],
        [ H / 2,        H / 2,       -H / 2       ],
        color="lightsteelblue", edgecolor="navy", linewidth=1.5,
        alpha=0.8, label="Wing x-section",
    )
    # モーター（翼上面に配置）
    mz = H / 2 + mh / 2
    ax_side.add_patch(plt.Circle((-shape.Xm, mz), mr, color="crimson", zorder=5))
    ax_side.annotate("L/R motors", (-shape.Xm, mz), xytext=(5, 5),
                     textcoords="offset points", fontsize=7, color="crimson")
    # Xm 注記
    ax_side.annotate("", xy=(-shape.Xm, -H * 3), xytext=(0, -H * 3),
                     arrowprops=dict(arrowstyle="<->", color="gray"))
    ax_side.text(-shape.Xm / 2, -H * 3.8, f"Xm={shape.Xm} m",
                 ha="center", va="top", fontsize=8, color="gray")
    # 重心
    ax_side.plot(0, 0, "k+", markersize=14, markeredgewidth=2, label="CG", zorder=6)

    smg = shape.L * 0.28
    ax_side.set_xlim(-shape.L / 2 - smg, shape.L / 2 + smg)
    ax_side.set_ylim(-H * 6, mz + mr + smg * 0.5)
    ax_side.grid(True, alpha=0.25)
    ax_side.axhline(0, color="gray", lw=0.5, ls="--")
    ax_side.axvline(0, color="gray", lw=0.5, ls="--")
    ax_side.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# ワールドマーカー（スタート位置・前方距離目盛り）
# ---------------------------------------------------------------------------

def place_world_markers(
    env: AircraftEnv,
    spacing: float = 5.0,
    count: int = 10,
) -> None:
    """地面上にスタートマーカーと等間隔の距離マーカーを配置する。

    - 赤球: スタート地点 (X=0)
    - 黄球: spacing ごとの距離標 (X=5, 10, … m)
    - グレー線: 前方方向の基準線
    """
    cid = env._client_id

    # ── スタートマーカー（赤い球 + ラベル） ──────────────────────────────
    vis_start = p.createVisualShape(
        p.GEOM_SPHERE, radius=0.20,
        rgbaColor=[1.0, 0.25, 0.25, 0.9],
        physicsClientId=cid,
    )
    p.createMultiBody(
        baseMass=0, baseVisualShapeIndex=vis_start,
        basePosition=[0.0, 0.0, 0.02],
        physicsClientId=cid,
    )
    p.addUserDebugText(
        "START", [0.0, 0.0, 0.55],
        textColorRGB=[1.0, 0.35, 0.35], textSize=1.6, lifeTime=0,
        physicsClientId=cid,
    )

    # ── 距離マーカー（黄球 + 距離ラベル） ──────────────────────────────
    for i in range(1, count + 1):
        x = float(i * spacing)
        vis = p.createVisualShape(
            p.GEOM_SPHERE, radius=0.12,
            rgbaColor=[0.95, 0.90, 0.20, 0.85],
            physicsClientId=cid,
        )
        p.createMultiBody(
            baseMass=0, baseVisualShapeIndex=vis,
            basePosition=[x, 0.0, 0.02],
            physicsClientId=cid,
        )
        p.addUserDebugText(
            f"{x:.0f} m", [x, 0.35, 0.45],
            textColorRGB=[0.95, 0.90, 0.20], textSize=1.2, lifeTime=0,
            physicsClientId=cid,
        )

    # ── 前方方向の基準線 ──────────────────────────────────────────────
    p.addUserDebugLine(
        [0.0, 0.0, 0.03], [float(count * spacing), 0.0, 0.03],
        lineColorRGB=[0.55, 0.55, 0.55], lineWidth=1.5,
        lifeTime=0, physicsClientId=cid,
    )


# ---------------------------------------------------------------------------
# キーボード操作によるモーター制御（--control モード）
# ---------------------------------------------------------------------------

# キー → (対象モーター, 変化量)  ※ delta=None はリセット
_CTRL_KEYS: dict[int, tuple[str, float | None]] = {
    ord('q'): ("left",  +0.05),
    ord('a'): ("left",  -0.05),
    ord('e'): ("right", +0.05),
    ord('d'): ("right", -0.05),
    ord('w'): ("both",  +0.05),
    ord('s'): ("both",  -0.05),
    32:       ("both",  None),   # Space → 両方 0 にリセット
}

# 操作方法テキスト（画面に常時表示）
_CTRL_HELP = (
    "Q/A: Left+/-  E/D: Right+/-  W/S: Both+/-  Space: Reset"
)


def poll_keyboard(
    wl: float, wr: float, cid: int
) -> tuple[float, float]:
    """PyBullet キーイベントを読み取りスロットルを更新して返す。

    KEY_WAS_TRIGGERED のみ反応（キー長押しで連続変化しないよう）。
    """
    try:
        keys = p.getKeyboardEvents(physicsClientId=cid)
    except Exception:
        return wl, wr

    for key, (target, delta) in _CTRL_KEYS.items():
        if key in keys and (keys[key] & p.KEY_WAS_TRIGGERED):
            if delta is None:
                wl, wr = 0.0, 0.0
            elif target == "left":
                wl = float(np.clip(wl + delta, 0.0, 1.0))
            elif target == "right":
                wr = float(np.clip(wr + delta, 0.0, 1.0))
            elif target == "both":
                wl = float(np.clip(wl + delta, 0.0, 1.0))
                wr = float(np.clip(wr + delta, 0.0, 1.0))

    return wl, wr


class ControlHUD:
    """--control モード用スロットル表示 HUD。

    PyBullet の addUserDebugText で画面左下にスロットルバーを描画する。
    """

    _BAR_LEN = 20   # バー最大文字数

    def __init__(self, env: AircraftEnv) -> None:
        self._env = env
        self._ids: list[int] = []
        # 操作ガイドは固定テキストとして一度だけ登録
        self._help_id: int | None = None

    def update(self, wl: float, wr: float) -> None:
        cid = self._env._client_id

        for uid in self._ids:
            p.removeUserDebugItem(uid, physicsClientId=cid)
        self._ids = []

        # カメラ座標系から「画面左下」付近のワールド座標を計算
        cam = p.getDebugVisualizerCamera(physicsClientId=cid)
        vm, pm = cam[2], cam[3]
        right  = np.array([vm[0], vm[4], vm[8]], dtype=float)
        cam_up = np.array([vm[1], vm[5], vm[9]], dtype=float)
        fwd    = np.array([-vm[2], -vm[6], -vm[10]], dtype=float)
        tx, ty, tz = vm[12], vm[13], vm[14]
        eye = np.array([
            -(vm[0]*tx + vm[1]*ty + vm[2]*tz),
            -(vm[4]*tx + vm[5]*ty + vm[6]*tz),
            -(vm[8]*tx + vm[9]*ty + vm[10]*tz),
        ], dtype=float)
        d      = 2.0
        h_span = d / max(abs(pm[0]), 1e-6)
        v_span = d / max(abs(pm[5]), 1e-6)
        lh     = v_span * 0.13
        base   = eye + d * fwd

        # 左下基点
        bl = base - h_span * 0.98 * right - v_span * 0.72 * cam_up

        def _bar(v: float) -> str:
            filled = round(v * self._BAR_LEN)
            return f"[{'|' * filled:{self._BAR_LEN}}]"

        lines = [
            _CTRL_HELP,
            f"Left  {_bar(wl)} {wl:.2f}",
            f"Right {_bar(wr)} {wr:.2f}",
        ]

        for i, text in enumerate(lines):
            uid = p.addUserDebugText(
                text,
                (bl + i * lh * cam_up).tolist(),
                textColorRGB=[0.25, 0.95, 0.45],
                textSize=1.05,
                lifeTime=0.0,
                physicsClientId=cid,
            )
            self._ids.append(uid)


def simple_pitch_controller(obs: np.ndarray, target_alt: float = 5.0) -> np.ndarray:
    """高度維持の超簡易 PD コントローラ。
    左右モーターを同じ値で動かす（ヨー・ロール制御はせず、純粋に推力で高度キープ）。
    """
    z = obs[2]
    vz = obs[8]
    err = target_alt - z
    throttle = 0.45 + 0.06 * err - 0.04 * vz
    throttle = float(np.clip(throttle, 0.0, 1.0))
    return np.array([throttle, throttle])


_SHAPES_DIR = Path("saved/shapes")


def _list_available_shapes() -> list[Path]:
    """saved/shapes/ にある URDF ファイルを列挙する。

    対応形式:
      フォルダ形式: saved/shapes/{name}/{name}.urdf
      フラット形式: saved/shapes/{name}.urdf
    """
    if not _SHAPES_DIR.exists():
        return []
    urdfs: list[Path] = []
    for entry in sorted(_SHAPES_DIR.iterdir()):
        if entry.is_dir():
            candidate = entry / f"{entry.name}.urdf"
            if candidate.exists():
                urdfs.append(candidate)
        elif entry.suffix == ".urdf":
            urdfs.append(entry)
    return urdfs


def _resolve_urdf_path(name_or_path: str) -> Path:
    """名前またはパス文字列から URDF の Path を返す。見つからなければ SystemExit。"""
    # 直接パス指定（拡張子 .urdf）
    direct = Path(name_or_path)
    if direct.suffix == ".urdf" and direct.exists():
        return direct

    # フォルダ形式: saved/shapes/{name}/{name}.urdf
    folder_urdf = _SHAPES_DIR / name_or_path / f"{name_or_path}.urdf"
    if folder_urdf.exists():
        return folder_urdf

    # フラット形式: saved/shapes/{name}.urdf
    flat_urdf = _SHAPES_DIR / f"{name_or_path}.urdf"
    if flat_urdf.exists():
        return flat_urdf

    available = [
        (p.parent.name if p.parent != _SHAPES_DIR else p.stem)
        for p in _list_available_shapes()
    ]
    sys.exit(
        f"[ERROR] 形状 '{name_or_path}' が見つかりません。\n"
        f"        利用可能: {', '.join(available) or '(なし)'}\n"
        f"        saved/shapes/ に URDF を置くか、直接 .urdf パスを指定してください。"
    )


def _shape_from_urdf(urdf_path: Path) -> ShapeParams:
    """URDF ファイルから ShapeParams を復元する。

    - inertial/mass            → M
    - collision/geometry/box   → L (x), B (y)
    - visual/geometry/cylinder → Xm (|x|), Ym (|y|) ※モーター要素から取得
    """
    import xml.etree.ElementTree as ET

    tree = ET.parse(urdf_path)
    link = tree.getroot().find("link")

    M = float(link.find("inertial/mass").get("value"))

    box_size = link.find("collision/geometry/box").get("size").split()
    L, B = float(box_size[0]), float(box_size[1])

    motor_origins = [
        v.find("origin")
        for v in link.findall("visual")
        if v.find("geometry/cylinder") is not None
    ]
    if motor_origins:
        xyz = motor_origins[0].get("xyz").split()
        Xm, Ym = abs(float(xyz[0])), abs(float(xyz[1]))
    else:
        _d = ShapeParams()
        Xm, Ym = _d.Xm, _d.Ym

    return ShapeParams(L=L, B=B, M=M, Xm=Xm, Ym=Ym)


def _shape_from_args(args: argparse.Namespace) -> tuple[ShapeParams, str | None]:
    """CLI 引数から ShapeParams と（あれば）ロード元 URDF パスを返す。

    優先順位: --shape の URDF > ShapeParams デフォルト
    その後、個別フラグ（--L, --B, …）で上書き。
    """
    urdf_src: str | None = None

    if args.shape:
        urdf_path = _resolve_urdf_path(args.shape)
        base = _shape_from_urdf(urdf_path)
        urdf_src = str(urdf_path)
    else:
        base = ShapeParams()

    field_names = (
        "L", "B", "M", "Xm", "Ym",
        "cg_offset_x", "cg_offset_y", "cg_offset_z",
    )
    updates = {name: getattr(args, name) for name in field_names
               if getattr(args, name, None) is not None}
    shape = dataclasses.replace(base, **updates) if updates else base
    return shape, urdf_src



def _default_use_gui() -> bool:
    """Linux では DISPLAY / WAYLAND があるとき True。Windows / mac は True。"""
    if sys.platform in ("win32", "darwin"):
        return True
    if sys.platform.startswith("linux"):
        return bool(
            os.environ.get("DISPLAY", "").strip()
            or os.environ.get("WAYLAND_DISPLAY", "").strip()
        )
    return True


def _resolve_use_gui(args: argparse.Namespace) -> bool:
    if args.no_gui:
        return False
    if args.gui:
        return True
    return _default_use_gui()


def main():
    parser = argparse.ArgumentParser()
    g = parser.add_mutually_exclusive_group()
    g.add_argument(
        "--no-gui", action="store_true", help="PyBullet DIRECT（ヘッドレス）"
    )
    g.add_argument(
        "--gui",
        action="store_true",
        help="PyBullet GUI を強制（DISPLAY 無しでも試すとき）",
    )
    parser.add_argument("--no-record", action="store_true", help="MP4 録画を無効化（デフォルトは録画あり）")
    parser.add_argument(
        "--control", action="store_true",
        help=(
            "インタラクティブ操縦モード（GUI 必須）。"
            "PyBullet ウィンドウにフォーカスしてキー入力でスロットルを操作する。\n"
            "  Q/A: 左モーター +/−0.05   E/D: 右モーター +/−0.05\n"
            "  W/S: 両モーター +/−0.05   Space: 両方リセット"
        ),
    )
    parser.add_argument(
        "--marker-spacing", dest="marker_spacing", type=float, default=5.0,
        help="前方距離マーカーの間隔 [m]（デフォルト: 5.0 m）",
    )
    parser.add_argument(
        "--marker-count", dest="marker_count", type=int, default=10,
        help="前方距離マーカーの個数（デフォルト: 10 個 → 最大 50 m）",
    )
    parser.add_argument(
        "--no-time-hud", action="store_true",
        help="GUI 時でもシム時間・壁時計・時間倍率の表示を出さない",
    )
    parser.add_argument(
        "--time-scale", dest="time_scale", type=float, default=1.0,
        help="実時間に対するシム速度倍率（1.0=実時間と同速、0.5=半速、0=制限なし）",
    )
    parser.add_argument("--steps", type=int, default=2400, help="最大ステップ数")
    parser.add_argument(
        "--name", type=str, default="flight",
        help="フライト名。saved/{name}/ フォルダを作りその中に出力する",
    )
    parser.add_argument(
        "--list-shapes", action="store_true",
        help="saved/shapes/ にある利用可能な形状を一覧表示して終了",
    )
    init = parser.add_argument_group(
        "初期状態（自由落下／投擲／滑空テスト用）"
    )
    init.add_argument(
        "--init-z", dest="init_z", type=float, default=None,
        help="投下開始高度 [m]（既定 5.0）",
    )
    init.add_argument(
        "--init-vx", dest="init_vx", type=float, default=None,
        help="初期前進速度 [m/s]（既定 0.0 = 静止放出 = 自由落下）",
    )
    init.add_argument(
        "--init-vy", dest="init_vy", type=float, default=None,
        help="初期横速度 [m/s]（右翼方向 +）",
    )
    init.add_argument(
        "--init-vz", dest="init_vz", type=float, default=None,
        help="初期上下速度 [m/s]（上 +）",
    )
    p = parser.add_argument_group(
        "形状（優先順位: 個別フラグ > --shape URDF > ShapeParams デフォルト）"
    )
    p.add_argument(
        "--shape", type=str, default=None, metavar="NAME_OR_PATH",
        help=(
            "saved/shapes/ の形状名 (例: default_30gram) または .urdf パスを指定。"
            "L/B/M/Xm/Ym の個別フラグで上書き可能。"
        ),
    )
    p.add_argument("--L", type=float, default=None, help="機体全長 L [m]（機首〜後縁）")
    p.add_argument("--B", type=float, default=None, help="翼幅 B [m]（後縁底辺の長さ）")
    p.add_argument("--M", type=float, default=None, help="機体質量 M [kg]")
    p.add_argument("--Xm", type=float, default=None, help="モーター後方距離 Xm [m]")
    p.add_argument("--Ym", type=float, default=None, help="モーター左右半幅 Ym [m]")

    asym = parser.add_argument_group(
        "剛体としての不安定さ（製作公差／非対称性）"
    )
    asym.add_argument(
        "--cg-x", dest="cg_offset_x", type=float, default=None,
        help="CG オフセット X [m]（+ で前寄り。バッテリ位置のズレを表現。例: 0.005）",
    )
    asym.add_argument(
        "--cg-y", dest="cg_offset_y", type=float, default=None,
        help="CG オフセット Y [m]（+ で右寄り。例: 0.003）",
    )
    asym.add_argument(
        "--cg-z", dest="cg_offset_z", type=float, default=None,
        help="CG オフセット Z [m]（+ で上寄り。例: 0.002）",
    )
    asym.add_argument(
        "--motor-z", dest="mount_z_offset", type=float, default=None,
        help="モーター取付面の Z オフセット [m]（+ で翼上面に乗っている。例: 0.008）",
    )
    asym.add_argument(
        "--toe-l-deg", dest="toe_in_left_deg", type=float, default=None,
        help="左モーター toe-in 角 [deg]（+ で内向き）",
    )
    asym.add_argument(
        "--toe-r-deg", dest="toe_in_right_deg", type=float, default=None,
        help="右モーター toe-in 角 [deg]（+ で内向き）",
    )

    wind = parser.add_argument_group(
        "大気外乱（風速ベース。Dryden 一次マルコフ近似）"
    )
    wind.add_argument(
        "--wind-x", dest="wind_mean_x", type=float, default=None,
        help="定常風 X [m/s]（ワールド座標、機首方向 +x で向かい風）",
    )
    wind.add_argument(
        "--wind-y", dest="wind_mean_y", type=float, default=None,
        help="定常風 Y [m/s]（横風）",
    )
    wind.add_argument(
        "--wind-z", dest="wind_mean_z", type=float, default=None,
        help="定常風 Z [m/s]（上昇／下降流）",
    )
    wind.add_argument(
        "--turb-sigma", dest="turb_sigma", type=float, default=None,
        help="乱流強度 σ [m/s]（屋内 0.3 / 屋外穏やか 1.0 / 屋外強風 2〜3。0 で無効）",
    )
    wind.add_argument(
        "--turb-tau", dest="turb_tau", type=float, default=None,
        help="乱流の時間相関 τ [s]（建物近傍 0.5 / 開けた地表 2〜3 / 上空 5〜10）",
    )

    m = parser.add_argument_group("モーター スロットル固定 (未指定はコントローラ自動制御)")
    m.add_argument(
        "--left-w", dest="left_w", type=float, default=None,
        help="左モータースロットル固定値 [0.0–1.0]",
    )
    m.add_argument(
        "--right-w", dest="right_w", type=float, default=None,
        help="右モータースロットル固定値 [0.0–1.0]",
    )
    args = parser.parse_args()

    # --list-shapes: 利用可能な形状を一覧して終了
    if args.list_shapes:
        urdfs = _list_available_shapes()
        if not urdfs:
            print(f"(saved/shapes/ に URDF が見つかりません)")
        else:
            print("利用可能な形状 (--shape で指定):")
            for u in urdfs:
                name = u.parent.name if u.parent != _SHAPES_DIR else u.stem
                print(f"  {name:<24s}  {u}")
        sys.exit(0)

    # --control は GUI 必須
    if args.control and args.no_gui:
        parser.error("--control は GUI モードが必要です。--no-gui と同時に使えません。")
    if args.control and not args.gui:
        args.gui = True  # 自動的に GUI を有効にする

    use_gui = _resolve_use_gui(args)
    shape, urdf_src = _shape_from_args(args)

    # フライト名ごとに出力フォルダを作成
    out_dir = Path("saved") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_base = out_dir / args.name  # saved/test_flight/test_flight

    # ── log.out: 以降の print をファイルにも書き出す ──────────────────
    log_out_path = out_dir / "log.out"
    _log_file = open(log_out_path, "w", encoding="utf-8")
    _orig_stdout = sys.stdout
    sys.stdout = _Tee(_orig_stdout, _log_file)

    # ヘッダ: 実行日時とコマンドを記録
    print(f"# run_single_flight.py  {datetime.datetime.now().isoformat(timespec='seconds')}")
    print(f"# command: {' '.join(sys.argv)}")
    print()

    sim_kwargs: dict = dict(
        use_gui=use_gui,
        show_time_scale=use_gui and not args.no_time_hud,
        realtime_scale=args.time_scale,
        record_video=not args.no_record,
        video_path=str(out_base.with_suffix(".mp4")),
        log_path=str(out_base.with_suffix(".csv")),
        max_steps=args.steps,
    )
    if args.init_z is not None:
        sim_kwargs["initial_height"] = float(args.init_z)
    base_v = SimParams().initial_velocity
    init_v = (
        float(args.init_vx) if args.init_vx is not None else base_v[0],
        float(args.init_vy) if args.init_vy is not None else base_v[1],
        float(args.init_vz) if args.init_vz is not None else base_v[2],
    )
    if init_v != base_v:
        sim_kwargs["initial_velocity"] = init_v

    motor_overrides: dict = {}
    if args.mount_z_offset is not None:
        motor_overrides["mount_z_offset"] = float(args.mount_z_offset)
    if args.toe_in_left_deg is not None:
        motor_overrides["toe_in_left"] = float(np.deg2rad(args.toe_in_left_deg))
    if args.toe_in_right_deg is not None:
        motor_overrides["toe_in_right"] = float(np.deg2rad(args.toe_in_right_deg))
    motor_cfg = (
        dataclasses.replace(MotorParams(), **motor_overrides)
        if motor_overrides else MotorParams()
    )

    base_wind = WindParams()
    wind_mean = (
        float(args.wind_mean_x) if args.wind_mean_x is not None else base_wind.mean_world[0],
        float(args.wind_mean_y) if args.wind_mean_y is not None else base_wind.mean_world[1],
        float(args.wind_mean_z) if args.wind_mean_z is not None else base_wind.mean_world[2],
    )
    wind_cfg = WindParams(
        mean_world=wind_mean,
        turbulence_sigma=(
            float(args.turb_sigma) if args.turb_sigma is not None else base_wind.turbulence_sigma
        ),
        turbulence_tau=(
            float(args.turb_tau) if args.turb_tau is not None else base_wind.turbulence_tau
        ),
    )

    cfg = FullConfig(
        shape=shape,
        sim=SimParams(**sim_kwargs),
        motor=motor_cfg,
        wind=wind_cfg,
    )

    env = AircraftEnv(cfg, seed=42)
    obs = env.reset()
    print(f"[INIT] name   = {args.name!r}  →  {out_dir}/")
    print(f"       use_gui= {use_gui}")
    if urdf_src:
        print(f"       shape  ← {urdf_src}")
    print(f"       shape  = {cfg.shape}")
    print(f"       inertia (Ixx,Iyy,Izz) computed from shape")
    print(
        f"       init   : z={cfg.sim.initial_height:.2f} m, "
        f"v=({cfg.sim.initial_velocity[0]:.2f}, "
        f"{cfg.sim.initial_velocity[1]:.2f}, "
        f"{cfg.sim.initial_velocity[2]:.2f}) m/s"
    )
    if (cfg.shape.cg_offset_x or cfg.shape.cg_offset_y or cfg.shape.cg_offset_z):
        print(
            f"       CG off : ({cfg.shape.cg_offset_x*1000:+.1f}, "
            f"{cfg.shape.cg_offset_y*1000:+.1f}, "
            f"{cfg.shape.cg_offset_z*1000:+.1f}) mm"
        )
    if (cfg.motor.mount_z_offset or cfg.motor.toe_in_left or cfg.motor.toe_in_right):
        print(
            f"       motor  : mount_z={cfg.motor.mount_z_offset*1000:+.1f} mm, "
            f"toe(L,R)=({np.rad2deg(cfg.motor.toe_in_left):+.2f}, "
            f"{np.rad2deg(cfg.motor.toe_in_right):+.2f}) deg"
        )
    if (any(abs(v) > 0 for v in cfg.wind.mean_world)
            or cfg.wind.turbulence_sigma > 0):
        print(
            f"       wind   : mean=({cfg.wind.mean_world[0]:+.2f}, "
            f"{cfg.wind.mean_world[1]:+.2f}, {cfg.wind.mean_world[2]:+.2f}) m/s, "
            f"σ={cfg.wind.turbulence_sigma:.2f} m/s, τ={cfg.wind.turbulence_tau:.2f} s"
        )
    if args.control:
        print(f"       mode   = INTERACTIVE CONTROL  (Q/A: Left  E/D: Right  W/S: Both  Space: Reset)")
    elif args.left_w is not None or args.right_w is not None:
        print(f"       fixed throttle: left_w={args.left_w}, right_w={args.right_w}")

    # ── 形状ダイアグラム（PyBullet GL 起動後に Agg で描画）──────────────
    diagram_path = out_dir / "shape.png"
    draw_aircraft_diagram(shape, diagram_path)
    print(f"       diagram saved : {diagram_path}")

    # ── ワールドマーカー（スタート地点 + 距離目盛り）──────────────────
    if use_gui:
        place_world_markers(
            env,
            spacing=args.marker_spacing,
            count=args.marker_count,
        )
        print(
            f"       markers : {args.marker_count} × {args.marker_spacing} m "
            f"(合計 {args.marker_count * args.marker_spacing:.0f} m)"
        )

    # ── 制御モードの初期スロットル ────────────────────────────────────
    if args.control:
        ctrl_wl = args.left_w  if args.left_w  is not None else 0.0
        ctrl_wr = args.right_w if args.right_w is not None else 0.0
        ctrl_hud = ControlHUD(env)
    else:
        ctrl_wl = ctrl_wr = 0.0
        ctrl_hud = None

    fixed_action = (
        np.array([
            args.left_w  if args.left_w  is not None else 0.0,
            args.right_w if args.right_w is not None else 0.0,
        ])
        if (not args.control and (args.left_w is not None or args.right_w is not None))
        else None
    )

    total_reward = 0.0
    for t in range(cfg.sim.max_steps):
        if args.control:
            # キーボードからスロットル更新
            ctrl_wl, ctrl_wr = poll_keyboard(ctrl_wl, ctrl_wr, env._client_id)
            action = np.array([ctrl_wl, ctrl_wr])
            if ctrl_hud is not None:
                ctrl_hud.update(ctrl_wl, ctrl_wr)
        elif fixed_action is not None:
            action = fixed_action
        else:
            action = simple_pitch_controller(obs, target_alt=cfg.sim.initial_height)
        obs, reward, done, info = env.step(action)
        total_reward += reward
        if done:
            print(f"[DONE] step={t}, reason: terminate (crash or timeout)")
            break

    # ロギング・サマリ
    log_path = env.logger.save_csv(cfg.sim.log_path)
    summary = env.logger.summary()
    print("\n=== Episode Summary ===")
    for k, v in summary.items():
        print(f"  {k:>15s}: {v}")
    print(f"  total_reward    : {total_reward:.2f}")
    print(f"  log saved to    : {log_path}")
    if not args.no_record:
        print(f"  video saved to  : {cfg.sim.video_path}")
    print(f"  log.out saved to: {log_out_path}")

    env.close()

    # Tee を閉じて stdout を戻す
    sys.stdout = _orig_stdout
    _log_file.close()


if __name__ == "__main__":
    main()