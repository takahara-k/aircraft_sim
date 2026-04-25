"""
visualize_flight.py
-------------------
CSV フライトログを読み込み、MP4 アニメーションとして保存する。

使い方:
    # 基本（形状パラメータは log.out から自動取得）
    python3 utils/visualize_flight.py --name test_flight

    # 2倍速で保存
    python3 utils/visualize_flight.py --name test_flight --speed 2.0

    # CSV パスを直接指定
    python3 utils/visualize_flight.py --csv saved/test_flight/test_flight.csv

    # 出力先を変える
    python3 utils/visualize_flight.py --name test_flight --out out.mp4

形状パラメータの優先順位:
    CLI 引数（--L, --B, …）> 同フォルダの log.out > ShapeParams デフォルト値
"""
from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

import subprocess
import time as _time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # 常にヘッドレス（MP4 保存専用）

import matplotlib.pyplot as plt
import matplotlib.animation as animation


def _nvenc_available() -> bool:
    """h264_nvenc が実際に動作するか 1x1 の空フレームで検証する。"""
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-f", "lavfi", "-i", "nullsrc=s=16x16:d=0.1",
                "-vcodec", "h264_nvenc",
                "-preset", "fast",
                "-f", "null", "-",
            ],
            capture_output=True,
            timeout=10,
        )
        return proc.returncode == 0
    except Exception:
        return False


_USE_NVENC: bool = _nvenc_available()

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aircraft_sim.config import ShapeParams


# ──────────────────────────────────────────────────────────────────────────────
# 2D 回転ユーティリティ
# ──────────────────────────────────────────────────────────────────────────────

def _rot2d(x: float, y: float, angle: float) -> tuple[float, float]:
    """点 (x, y) を angle [rad] だけ回転する。"""
    c, s = np.cos(angle), np.sin(angle)
    return c * x - s * y, s * x + c * y


# ──────────────────────────────────────────────────────────────────────────────
# 機体シルエット計算
# ──────────────────────────────────────────────────────────────────────────────

def _silhouette_side(
    cx: float, cz: float, pitch: float, L: float
) -> tuple[tuple, tuple]:
    """側面図（XZ 平面）の三角翼プロファイルを返す（等辺三角翼対応）。

    Returns
    -------
    spine    : ([x0, x1], [z0, z1])  機首〜後縁中心軸
    trailing : ([x0, x1], [z0, z1])  後縁（短い縦線）
    """
    # 中心軸（機首→後縁をピッチ回転）
    nx, nz = _rot2d(L / 2,  0.0, pitch)   # 機首
    bx, bz = _rot2d(-L / 2, 0.0, pitch)   # 後縁中点
    spine = ([cx + bx, cx + nx], [cz + bz, cz + nz])

    # 後縁: 微小な短線（視覚的に後縁を示す）
    te_h = L * 0.04
    ex, ez = _rot2d(0.0, te_h, pitch)
    trailing = ([cx + bx - ex, cx + bx + ex], [cz + bz - ez, cz + bz + ez])

    return spine, trailing


def _silhouette_top(
    cx: float, cy: float, yaw: float, L: float, B: float
) -> tuple[tuple, tuple]:
    """上面図（XY 平面）の三角翼シルエットを返す（等辺三角翼対応）。

    Returns
    -------
    triangle  : ([x0..x3], [y0..y3])  閉じた三角形（頂点×3 + 閉じる頂点）
    centerline: ([x0, x1], [y0, y1])  機首〜後縁中心線
    """
    # 機首・右翼端・左翼端（ボディフレーム: Y左が+）
    nx, ny = _rot2d( L / 2,  0.0,   yaw)
    rx, ry = _rot2d(-L / 2, -B / 2, yaw)   # 右翼端（Y−）
    lx, ly = _rot2d(-L / 2,  B / 2, yaw)   # 左翼端（Y+）
    bx, by = _rot2d(-L / 2,  0.0,   yaw)   # 後縁中点

    triangle = (
        [cx + nx, cx + lx, cx + rx, cx + nx],
        [cy + ny, cy + ly, cy + ry, cy + ny],
    )
    centerline = ([cx + nx, cx + bx], [cy + ny, cy + by])

    return triangle, centerline


# ──────────────────────────────────────────────────────────────────────────────
# スタイル
# ──────────────────────────────────────────────────────────────────────────────

_BG_FIG  = "#1a1a2e"
_BG_AX   = "#0d0d1a"
_C_TRAJ  = "#4488ff"
_C_BODY  = "#e0e0e0"
_C_WING  = "#44dd88"
_C_DOT   = "#ff6666"
_C_VLINE = "#ff6666"


def _style_axes(*axes):
    for ax in axes:
        ax.set_facecolor(_BG_AX)
        ax.tick_params(colors="0.55", labelsize=8)
        ax.xaxis.label.set_color("0.7")
        ax.yaxis.label.set_color("0.7")
        ax.title.set_color("0.88")
        for sp in ax.spines.values():
            sp.set_edgecolor("0.25")
        ax.grid(True, color="0.2", lw=0.5, alpha=0.5)


# ──────────────────────────────────────────────────────────────────────────────
# アニメーション構築
# ──────────────────────────────────────────────────────────────────────────────

def build_animation(
    df: pd.DataFrame,
    shape: ShapeParams,
    speed: float = 1.0,
    title: str = "",
) -> tuple[plt.Figure, animation.FuncAnimation]:
    """FuncAnimation を組み立てて (fig, ani) を返す。"""

    L = shape.L
    B = shape.B

    # ── Figure / GridSpec ────────────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 9))
    fig.patch.set_facecolor(_BG_FIG)

    gs = fig.add_gridspec(
        2, 2,
        hspace=0.42, wspace=0.32,
        left=0.07, right=0.97, top=0.92, bottom=0.07,
    )
    ax_side = fig.add_subplot(gs[0, 0])
    ax_top  = fig.add_subplot(gs[0, 1])
    ax_alt  = fig.add_subplot(gs[1, 0])
    ax_st   = fig.add_subplot(gs[1, 1])

    _style_axes(ax_side, ax_top, ax_alt, ax_st)

    # ── 軸範囲 ───────────────────────────────────────────────────────────────
    x_margin = max((df.x.max() - df.x.min()) * 0.1, 0.5)
    y_margin = max(B * 0.8, 0.3)
    z_margin = 0.5

    ax_side.set_title("Side View  (XZ)")
    ax_side.set_xlabel("X  forward [m]")
    ax_side.set_ylabel("Z  up [m]")
    ax_side.set_xlim(df.x.min() - x_margin, df.x.max() + x_margin)
    ax_side.set_ylim(-0.3, df.z.max() + z_margin)
    ax_side.axhline(0, color="0.35", lw=0.8, ls="--")

    ax_top.set_title("Top View  (XY)")
    ax_top.set_xlabel("X  forward [m]")
    ax_top.set_ylabel("Y  left [m]")
    ax_top.set_xlim(df.x.min() - x_margin, df.x.max() + x_margin)
    ax_top.set_ylim(df.y.min() - y_margin, df.y.max() + y_margin)
    ax_top.set_aspect("auto")

    ax_alt.set_title("Altitude")
    ax_alt.set_xlabel("t [s]")
    ax_alt.set_ylabel("z [m]")

    ax_st.set_title("State")
    ax_st.set_xlabel("t [s]")

    # ── 固定プロット（全時系列）──────────────────────────────────────────────
    ax_alt.plot(df.t, df.z, color=_C_TRAJ, lw=1.0, alpha=0.55)
    ax_alt.fill_between(df.t, df.z, 0, color=_C_TRAJ, alpha=0.07)
    ax_alt.axhline(0, color="0.35", lw=0.8, ls="--")

    ax_st.plot(df.t, df.V,
               color="#ffcc44", lw=1.0, alpha=0.7, label="V [m/s]")
    ax_st.plot(df.t, np.degrees(df.roll),
               color="#ff8866", lw=1.0, alpha=0.7, label="roll [deg]")
    ax_st.plot(df.t, np.degrees(df.pitch),
               color="#88ddff", lw=1.0, alpha=0.7, label="pitch [deg]")
    ax_st.axhline(0, color="0.35", lw=0.8, ls="--")
    ax_st.legend(fontsize=7, framealpha=0.25,
                 labelcolor="0.8", facecolor=_BG_AX, edgecolor="0.3",
                 loc="upper right")

    # ── 動的アーティスト ─────────────────────────────────────────────────────
    traj_side, = ax_side.plot([], [], color=_C_TRAJ, lw=1.0, alpha=0.45)
    body_side, = ax_side.plot([], [], color=_C_BODY, lw=2.5, solid_capstyle="round")
    wing_side, = ax_side.plot([], [], color=_C_WING, lw=4.5, solid_capstyle="round")
    dot_side,  = ax_side.plot([], [], "o", color=_C_DOT, ms=6, zorder=5)

    traj_top,  = ax_top.plot([], [], color=_C_TRAJ, lw=1.0, alpha=0.45)
    body_top,  = ax_top.plot([], [], color=_C_BODY, lw=2.5, solid_capstyle="round")
    wing_top,  = ax_top.plot([], [], color=_C_WING, lw=4.5, solid_capstyle="round")
    dot_top,   = ax_top.plot([], [], "o", color=_C_DOT, ms=6, zorder=5)

    vline_alt = ax_alt.axvline(x=0, color=_C_VLINE, lw=1.5, alpha=0.85)
    vline_st  = ax_st.axvline(x=0, color=_C_VLINE, lw=1.5, alpha=0.85)

    suptitle = fig.suptitle(
        title or "",
        fontsize=12, color="0.9", fontweight="bold", y=0.975,
    )

    # ── update ───────────────────────────────────────────────────────────────
    def update(i: int):
        row = df.iloc[i]
        x, y, z   = row.x, row.y, row.z
        pitch, yaw = row.pitch, row.yaw

        # 側面図（三角翼: 中心軸 + 後縁マーク）
        spine, te = _silhouette_side(x, z, pitch, L)
        traj_side.set_data(df.x.iloc[:i + 1], df.z.iloc[:i + 1])
        body_side.set_data(*spine)
        wing_side.set_data(*te)
        dot_side.set_data([x], [z])

        # 上面図（三角翼: 三角形輪郭 + 中心線）
        tri, cl = _silhouette_top(x, y, yaw, L, B)
        traj_top.set_data(df.x.iloc[:i + 1], df.y.iloc[:i + 1])
        body_top.set_data(*tri)
        wing_top.set_data(*cl)
        dot_top.set_data([x], [y])

        # 時系列マーカー
        vline_alt.set_xdata([row.t])
        vline_st.set_xdata([row.t])

        # スーパータイトル（title 未指定時は状態を表示）
        if not title:
            suptitle.set_text(
                f"t = {row.t:.3f} s   "
                f"z = {z:.2f} m   "
                f"V = {row.V:.1f} m/s   "
                f"pitch = {np.degrees(pitch):+.1f}°   "
                f"roll = {np.degrees(row.roll):+.1f}°"
            )

        return (traj_side, body_side, wing_side, dot_side,
                traj_top,  body_top,  wing_top,  dot_top,
                vline_alt, vline_st,  suptitle)

    # フレーム間隔 [ms]（速度倍率と 60fps 上限を考慮）
    dt_s = float(df.t.diff().dropna().median())
    interval_ms = max(dt_s / max(speed, 1e-9) * 1000.0, 16.0)

    ani = animation.FuncAnimation(
        fig, update,
        frames=len(df),
        interval=interval_ms,
        blit=False,
        repeat=False,
    )
    # fig に紐付けることで GC による早期破棄を防ぐ
    # （FuncAnimation がクロージャを持つと循環参照になり GC が先に回収することがある）
    fig._ani = ani
    return fig, ani


# ──────────────────────────────────────────────────────────────────────────────
# log.out から形状パラメータを読み取る
# ──────────────────────────────────────────────────────────────────────────────

def _load_shape_from_log(log_path: Path) -> ShapeParams | None:
    """log.out の ``# command:`` 行を解析して ShapeParams を返す。

    対象フラグ: --L, --B, --M, --Xm, --Ym
    見つからなければ None を返す。
    """
    if not log_path.exists():
        return None

    cmd_line: str | None = None
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# command:"):
            cmd_line = line[len("# command:"):].strip()
            break

    if cmd_line is None:
        return None

    # shlex で分割してから argparse でパース（知らないフラグは無視）
    _p = argparse.ArgumentParser(add_help=False)
    _p.add_argument("--L",  type=float, default=None)
    _p.add_argument("--B",  type=float, default=None)
    _p.add_argument("--M",  type=float, default=None)
    _p.add_argument("--Xm", type=float, default=None)
    _p.add_argument("--Ym", type=float, default=None)

    try:
        tokens = shlex.split(cmd_line)
        known, _ = _p.parse_known_args(tokens)
    except Exception:
        return None

    shape = ShapeParams()
    for attr in ("L", "B", "M", "Xm", "Ym"):
        val = getattr(known, attr)
        if val is not None:
            setattr(shape, attr, val)

    return shape


# ──────────────────────────────────────────────────────────────────────────────
# CLI エントリポイント
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="CSV フライトログを matplotlib アニメーションで再生する",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--name", type=str, nargs="+", default=None, metavar="NAME",
        help="フライト名（複数可）。saved/{name}/{name}.csv を読む",
    )
    parser.add_argument(
        "--csv", type=str, nargs="+", default=None, metavar="PATH",
        help="CSV パスを直接指定（複数可）。--name より優先",
    )
    parser.add_argument(
        "--out", type=str, default=None, metavar="PATH",
        help="出力 MP4 パス（1 件のみの場合に有効。複数件は自動命名）",
    )

    parser.add_argument(
        "--fps", type=float, default=None,
        help="出力 fps を固定（省略時: フレーム数 ÷ シム時間 で実時間に自動設定）",
    )
    parser.add_argument(
        "--speed", type=float, default=1.0,
        help="再生速度倍率（1.0 = 実時間、2.0 = 2倍速）",
    )

    p = parser.add_argument_group(
        "形状オーバーライド（未指定は log.out → ShapeParams デフォルトの順で適用）"
    )
    p.add_argument("--L",  type=float, default=None, help="機体全長 [m]（機首〜後縁）")
    p.add_argument("--B",  type=float, default=None, help="翼幅 [m]（後縁底辺の長さ）")
    p.add_argument("--M",  type=float, default=None, help="機体質量 [kg]")
    p.add_argument("--Xm", type=float, default=None, help="モーター後方距離 [m]")
    p.add_argument("--Ym", type=float, default=None, help="モーター左右半幅 [m]")

    args = parser.parse_args()

    # ── CSV パスリストを構築 ──────────────────────────────────────────────────
    entries: list[tuple[Path, str]] = []  # (csv_path, name)

    if args.csv:
        for c in args.csv:
            p = Path(c)
            entries.append((p, p.stem))
    elif args.name:
        for n in args.name:
            p = Path("saved") / n / f"{n}.csv"
            entries.append((p, n))
    else:
        parser.error("--name か --csv のどちらかを指定してください")

    if not entries:
        parser.error("処理対象が見つかりません")

    # --out は 1 件のみ有効
    if args.out and len(entries) > 1:
        print("[WARN] --out は複数件指定時に無視されます（自動命名に切り替え）")

    if _USE_NVENC:
        encoder = "h264_nvenc"
        extra_args = ["-preset", "fast", "-rc", "vbr", "-cq", "20"]
        encoder_label = "h264_nvenc (GPU)"
    else:
        encoder = "h264"
        extra_args = ["-preset", "fast", "-crf", "20"]
        encoder_label = "h264 (CPU)"

    bar_width = 40

    # ── 各フライトを順番に処理 ────────────────────────────────────────────────
    for idx, (csv_path, name) in enumerate(entries):
        if len(entries) > 1:
            print(f"\n[{idx + 1}/{len(entries)}] {name}")

        if not csv_path.exists():
            print(f"[ERROR] CSV が見つかりません: {csv_path}  → スキップ")
            continue

        df = pd.read_csv(csv_path)
        print(f"[INFO] {len(df)} ステップ  ({df.t.iloc[-1]:.3f} s)  ← {csv_path}")

        # ── ShapeParams（優先順位: CLI > log.out > デフォルト）────────────────
        log_path = csv_path.parent / "log.out"
        shape = _load_shape_from_log(log_path)
        if shape is not None:
            print(f"[INFO] 形状パラメータを log.out から読み込みました: {log_path}")
        else:
            shape = ShapeParams()

        for attr in ("L", "B", "M", "Xm", "Ym"):
            val = getattr(args, attr)
            if val is not None:
                setattr(shape, attr, val)
                print(f"[INFO]   --{attr} = {val}  (CLI オーバーライド)")

        print(f"[INFO] ShapeParams: L={shape.L} B={shape.B} M={shape.M} "
              f"Xm={shape.Xm} Ym={shape.Ym}  "
              f"S={shape.wing_area:.4f} m²  AR={shape.aspect_ratio:.2f}  MAC={shape.wing_chord:.3f} m")

        # ── アニメーション構築 → MP4 保存 ─────────────────────────────────────
        fig, ani = build_animation(df, shape, speed=args.speed, title=name)

        if args.out and len(entries) == 1:
            out_path = Path(args.out)
        else:
            out_path = csv_path.with_suffix(".replay.mp4")

        total = len(df)
        duration_s = float(df.t.iloc[-1])

        fps_save = args.fps if args.fps is not None else total / duration_s * args.speed
        video_s = total / fps_save

        print(f"[INFO] 保存中 ({fps_save:.1f} fps, {total} フレーム, 動画 {video_s:.1f} s, {encoder_label}): {out_path}")

        def _progress(current: int, total: int = total) -> None:
            done = min(current + 1, total)
            filled = int(bar_width * done / total)
            bar = "█" * filled + "░" * (bar_width - filled)
            pct = done / total * 100
            print(f"\r  [{bar}] {pct:5.1f}%  {done}/{total}", end="", flush=True)

        _t0 = _time.perf_counter()
        ani.save(
            str(out_path),
            writer=animation.FFMpegWriter(
                fps=fps_save, bitrate=-1, codec=encoder, extra_args=extra_args
            ),
            dpi=150,
            progress_callback=_progress,
        )
        _elapsed = _time.perf_counter() - _t0
        print(f"\n[INFO] 保存完了: {out_path}  ({_elapsed:.1f} s)")
        plt.close(fig)



if __name__ == "__main__":
    main()
