# aircraft_sim — 可変形状型・飛行シミュレータ

PyBullet を物理エンジンとして使い、**5つの形状パラメータから機体の物理特性
（慣性・空力・操縦応答）を自動計算**する飛行シミュレータです。
強化学習、形状最適化、Sim-to-Real の橋渡し用途を想定しています。

## 想定機体クラスと物理オーダー

第一義に想定するのは、**60〜75 g 級・超小型モータグライダー**（ESP32 +
716 ブラシモータ ×2 + 45 mm プロペラ + LiPo 150 mAh × 2 +
スパイカメラを A3 級紙翼に載せる構成）です。
このクラスでは **力のオーダー**は次のとおりで、デフォルト値もこれに合うよう調整しています。

| 項目                    | オーダー                       | 既定値（70 g 機体） |
|-------------------------|--------------------------------|---------------------|
| 機体重量 m              | 60 〜 75 g                     | 70 g                |
| 重力 W = mg             | 0.59 〜 0.74 N                 | 0.687 N             |
| 必要揚力（巡航）        | 0.59 〜 0.74 N                 | ≒ W                 |
| 巡航抗力                | 0.08 〜 0.15 N                 | L/D ≒ 6〜8 で算出   |
| 必要推力                | 0.08 〜 0.15 N                 | ≒ 抗力              |
| 2 モーター最大静止推力  | 0.31 N（≒ 32 gf）              | `2·kT = 0.314 N`    |
| 推力／重量比 T/W        | ≒ 0.45（自力上昇は不可）       | 0.46                |
| 巡航速度                | 5 〜 8 m/s                     | —                   |
| 翼面積 S                | 0.015 〜 0.030 m²              | 0.0315 m² (A3 流用) |
| 翼幅 B                  | 0.25 〜 0.40 m                 | 0.30 m              |
| ルート翼弦 L            | 0.15 〜 0.25 m                 | 0.21 m              |
| 静安定マージン          | MAC の 5〜15 %                 | 1.5 cm（MAC の 11 %）|

参考: 日本大学の模型紙飛行機実験では、翼幅 330 mm・重量 11.5 g の機体が
約 5.0 m/s で定常滑空。最小抗力係数 CD ≒ 0.07、最大揚抗比 ≒ 8.8 が実測値。

タマコロ級 (35 g) のさらに軽い機体も `--shape tamakoro` で同じパラメータ群で
動作します（こちらは T/W ≒ 0.91 で水平飛行ぎりぎり）。

## 特徴

- **形状パラメータ駆動**：胴体長 `L`, 翼幅 `B`, 質量 `M`, モーター距離 `Xm`, `Ym` の
  5変数から慣性テンソルと URDF を動的生成。
- **自前空力モデル**：PyBullet のデフォルト空力には頼らず、揚力・抗力・復元
  モーメント・回転ダンピングを `applyExternalForce` で印加。
- **Gym 風 I/F**：`reset()` / `step(action)` / `close()`。SB3 等の RL ライブラリに直結。
- **データロギング**：6 自由度の状態と入力を Pandas DataFrame / CSV で保存。
- **GUI ＋動画録画**：`p.connect(p.GUI)` でリアルタイム可視化、内蔵レコーダーで MP4 保存。

## フォルダ構成

```
aircraft_sim/
├── README.md                         # このファイル
├── requirements.txt
├── aircraft_sim/                     # コアパッケージ
│   ├── __init__.py
│   ├── config.py                     # 形状/物理/モーター/シミュ定数（dataclass）
│   ├── urdf_generator.py             # 形状 → URDF (XML) を動的生成
│   ├── aerodynamics.py               # 慣性・揚力・抗力・モーメントの数値計算
│   ├── aircraft_env.py               # PyBullet 統合の Gym 風環境
│   └── logger.py                     # CSV ロガー
├── examples/
│   ├── run_single_flight.py          # 1機体を GUI で飛ばす
│   └── compare_configurations.py     # 複数形状を比較バッチ実行
├── tests/
│   └── test_aerodynamics.py          # PyBullet なしで動く単体テスト
└── outputs/                          # CSV / MP4 の出力先
```

## 使い方

### 基本：1機体の飛行（GUI）
```bash
python -m examples.run_single_flight --config default
```

### 翼幅 2 倍の機体で動画録画
```bash
python -m examples.run_single_flight --config wide_wing --record
# → outputs/flight_wide_wing.mp4
# → outputs/flight_wide_wing.csv
```

### 自由落下／投擲／滑空の検証
```bash
# 静止状態から自由落下（既定の initial_velocity=(0,0,0)）
python3 test_project/run_single_flight.py --left-w 0 --right-w 0 --no-gui

# 6 m/s で水平に投擲してグライド
python3 test_project/run_single_flight.py --init-vx 6 --left-w 0 --right-w 0 --no-gui

# 高さ 10 m から横に 8 m/s 押し出して片モーターで姿勢崩壊を観察
python3 test_project/run_single_flight.py \
    --init-z 10 --init-vx 8 --left-w 0 --right-w 0.5 --no-gui
```

### 形状違いをまとめて比較（ヘッドレス）
```bash
python -m examples.compare_configurations
# → outputs/comparison_summary.csv に各構成の集計
```

### 単体テスト（PyBullet 不要）
```bash
python -m tests.test_aerodynamics
```

### Python から直接使う
```python
from aircraft_sim import AircraftEnv, FullConfig, ShapeParams, SimParams
import numpy as np

cfg = FullConfig(
    shape=ShapeParams(L=0.6, B=1.2, M=1.5, Xm=0.3, Ym=0.25),
    sim=SimParams(use_gui=False, max_steps=2000),
)

with AircraftEnv(cfg, seed=0) as env:
    obs = env.reset()
    for _ in range(2000):
        action = np.array([0.5, 0.5])  # 左右スロットル
        obs, reward, done, info = env.step(action)
        if done:
            break
    df = env.logger.to_dataframe()
    print(df.describe())
```

## アーキテクチャと設計判断

### 1. なぜ自前で空力を計算するのか
PyBullet 内蔵の空力モデルは限定的で、迎角・横滑り・失速・復元モーメントといった
飛行力学の本質的な現象を扱えません。本実装では**機体を単一リジッドボディ**として
扱い、ステップごとに空力を解析的に計算して `applyExternalForce` で印加します。
これにより、

- 教科書通りの式 `L = ½ρV²S CL(α)` を**そのまま**読める
- 形状パラメータの変更が即座に空力に反映される
- 失速モデルなど物理現象を後から追加しやすい

### 2. 座標系の規約
- **ワールド座標**：Z 軸が上向き（PyBullet 標準）
- **ボディ座標**：x = 機首方向、y = 右翼方向、z = 上方
- **クォータニオン**：`(x, y, z, w)` 形式で統一（PyBullet と scipy が一致）

### 3. 慣性テンソルの近似
直方体の主慣性モーメント
```
Ixx = M/12 * (B² + H²)   # ロール
Iyy = M/12 * (L² + H²)   # ピッチ
Izz = M/12 * (L² + B²)   # ヨー
```
にモーターの点質量寄与を加算。簡潔だが物理的に妥当。

### 4. 空力モデルの構成
| 力・モーメント       | 数式                                        | 備考                          |
|---------------------|--------------------------------------------|-------------------------------|
| 揚力                | `L = q·S·CL(α)`                            | `CL = CL0 + CL_α·α`、失速で頭打ち |
| 抗力                | `D = q·S·CD(α)`                            | `CD = CD0 + k·CL²`（drag polar）|
| 横力（横滑り）      | `Y ≈ -½ρV²S·β`                              | 横滑りに線形                    |
| ピッチ復元モーメント | `M_pitch = -static_margin · L`              | 静安定の表現                    |
| 回転ダンピング       | `M ∝ -ρVS·c·ω`                              | 自然な空気抵抗                  |
| 推力                | `T = kT·w²`                                 | `w` はスロットル指令 ∈ [0,1]    |
| プロペラ反トルク    | `Q = ±kQ·w²`                                | 左右逆回転で打ち消し合う設計    |

既定値は 716 ブラシモータ + 45 mm プロペラを基準に、`kT = 0.157 N/モータ`
（w=1 で 1 個 ≒ 16 gf）、`kQ = 2.5 mN·m`、紙翼の低 Re 特性を踏まえ
`CD0 = 0.07`、`CL0 = 0.1` としています。

### 5. PyBullet への力印加（注意点）

`applyExternalForce` を `WORLD_FRAME` で呼ぶ場合、`posObj` は
**ワールド座標における作用点**として解釈され、Bullet 内部で
`τ += (posObj − CG_world) × force` の寄生トルクが加算されます。
本実装では `posObj=pos.tolist()`（= 機体 CG の現在位置）を渡して
寄生トルクを完全にゼロにしています。`posObj=[0,0,0]` のままだと
「機体がワールド原点から離れるほど巨大なトルクが発生」して
飛行が破綻するので注意。

### 5. 動的 URDF
`urdf_generator.build_urdf_string(shape)` がテンプレートに形状を埋め込んで
XML を返します。`tempfile` 経由で書き出し、PyBullet がロード。
**これにより毎回のリセットで「形」を変えられる**ことが本シミュレータの肝です。

## 拡張ポイント

- **別の形状クラス**：`ShapeParams` を継承し、デルタ翼や複葉機などを追加。
- **より精緻な空力**：`aerodynamics.lift_drag_coefficients` を XFOIL データに置換。
- **電圧降下モデル**：`MotorParams` にバッテリー残量を追加し `kT` を時間依存に。
- **強化学習**：`AircraftEnv` を `gymnasium.Env` の薄いラッパで包めば SB3 から直接学習可能。
