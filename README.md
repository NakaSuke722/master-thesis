# AMBER によるマイクロサービスの根本原因分析

AMBER は各メトリクスの自己回帰モデルが障害の前後で変化したかを逐次評価し、根本原因の候補を順位付けします。障害の発生時刻は既知とします。

## 手法の概要

1. 正常期間の平均と標準偏差を使い、両期間の観測値を標準化します。
2. 正常期間の最初の $P$ 点を初期値として、残りの観測からベイズ AR($P$) の事後分布を求めます。主実験は切片ありの AR(3) です。
3. 係数と分散を両期間で共有する $M_0$ は正常期間の事後分布を引き継ぎます。期間ごとに別の組を持つ $M_1$ は障害期間を事前分布から始めます。
4. 直近 $P$ 点の実測値から両モデルの1期先予測密度を求めます。実測値に対する対数予測密度の差（$M_1$ から $M_0$ を引いた値）を累積したものがRCAスコア $\mathrm{RCS}_t$ です。採点後に両モデルを更新します。
5. 各サービスでメトリクスの上位3件（3件未満なら全件）のRCAスコアを平均し、降順に並べます。正式評価には最終時点の順位を使います。

スコアはモデル変化を支持する証拠の強さを表します。因果グラフやコールグラフは推論に使いません。

## 対応データセット

現在の実験構成では、次のマイクロサービス・データセットを対象とします。

- Online Boutique
- Sock Shop
- Train Ticket

データセット固有のファイル名、障害時刻、正解ラベルなどは、各設定ファイルおよびデータ読み込み処理を参照してください。

## ディレクトリ構成

```text
master-thesis/
├── configs/
│   ├── main/                      # RCAEval RE1 の主実験
│   ├── amber.yaml                 # BARO pilot の旧設定
│   ├── ablation/                  # アブレーション実験の設定
│   ├── baselines/                 # 比較手法の設定
│   └── sensitivity/               # 感度分析の設定
├── data/
│   ├── raw/                       # 元データ（Git 管理対象外）
│   └── processed/                 # 前処理済みデータ（Git 管理対象外）
├── src/
│   ├── models/
│   │   ├── amber.py               # AMBER の実験・順位計算
│   │   ├── sequential_ar.py       # 逐次ベイズ AR(P)
│   │   ├── ablations/             # AMBER の変種
│   │   └── baselines/             # 比較手法
│   └── evaluation/                # 評価指標・集計処理
├── scripts/
│   ├── run_main.sh                # AMBER の主要実験
│   ├── run_ablation.sh            # アブレーション実験
│   ├── run_baselines.sh           # 比較手法の実験
│   ├── run_sensitivity.sh         # 感度分析
│   └── make_figures.sh            # 図の生成
├── results/
│   ├── main/rcaeval_re1/          # AMBER の主要結果
│   ├── ablation/                  # アブレーション結果
│   ├── baselines/                 # 比較手法の結果
│   ├── sensitivity/               # 感度分析結果
│   ├── analysis/                  # 条件別分析・失敗事例
│   ├── figures/                   # 論文・発表用の図
│   └── debug/                     # デバッグ出力
├── tests/                         # テスト
├── notes/                         # 研究メモ
├── paper/                         # 修士論文・発表資料
├── README.md
├── pyproject.toml                 # Python依存関係の定義
└── uv.lock                        # 再現可能な依存関係のロックファイル
```

`results/metrics/` と `results/final_summary.json` は旧構成です。新しい実験では、後述する `results/main/`、`results/ablation/`、`results/baselines/`、`results/sensitivity/` を使用します。

## セットアップ

Python 3.10 以降と [uv](https://docs.astral.sh/uv/) を使用します。リポジトリのルートで次を実行してください。`uv sync` は `.venv/` を作成し、`uv.lock` に固定された通常実験・開発用の環境を構築します。

```bash
uv sync
```

コマンドは仮想環境を有効化せずに実行できます。

```bash
uv run pytest -q
uv run python src/runner.py --config configs/main/rcaeval_re1_zenodo_v2.yaml
```

比較手法（causal-learn / PyTorch）が必要な場合だけ、重い依存関係を追加します。`networkx` はbaselineのテスト収集にも使う軽量依存関係のため、通常の開発環境に含まれます。

```bash
uv sync --group baseline
uv run python src/runner.py --config configs/baselines/run.yaml
```

## データの配置

元データは `data/raw/` に配置し、必要に応じて前処理済みデータを `data/processed/` に生成します。大容量データは `.gitignore` により Git 管理から除外します。
データセット別のディレクトリ構造と、Git管理対象外のファイルは `data/README.md` に記載しています。

実験前に、設定ファイルが参照するデータパスと、障害発生時刻・対象データセット・評価粒度が正しいことを確認してください。

## 設定

主実験の設定は `configs/main/rcaeval_re1_zenodo_v2.yaml` です。`model.params.ar_order` で次数、`ar_include_intercept` で切片の有無、`ar_bayes_prior` で正規逆ガンマ事前分布を指定します。別条件を試す場合は YAML をコピーし、結果を分けるため `experiment.name` も変更します。

- `configs/amber.yaml` は旧 BARO pilot 用です。
- `configs/ablation/`: AR 処理やベイズ比較などの構成要素を除いた実験
- `configs/baselines/`: 比較手法
- `configs/sensitivity/`: AR 次数、事前分布、分析窓などの感度分析

再現性のため、結果とともに使用した設定ファイル、データセット名、評価粒度、乱数シードを記録してください。

## 実験の実行

以下のコマンドはリポジトリのルートで実行します。

### AMBER の合成実験

```bash
PYTHONPATH=src uv run python scripts/validate_sequential_ar.py
```

`configs/sensitivity/sequential_ar_synthetic.yaml` で生成条件と乱数シードを指定します。変化なし、ラグ係数のみ変更、分散のみ変更、水準のみ変更の4条件で同じ正常系列と乱数を使います。結果は `results/analysis/amber_sequential_ar3_synthetic/` の `summary.json` と `rcs_paths.csv` に保存します。

### AMBER の主要実験

RCAEval RE1 Zenodo v2 の前処理済みデータを使います。1ケースを実行する例です。

```bash
uv run python src/main.py --dataset re1_ob --fault adservice_cpu --run 1
```

3データセットの全375ケースを実行し、サービス別の順位を評価するコマンドです。

```bash
zsh scripts/run_main.sh service
```

正常・障害期間はそれぞれ最大600点です。`output.amber_diagnostics` は既定の `summary` で最終スコアと診断値を保存します。`full` では両モデルの予測値と対数予測密度、メトリクスとサービスの `rcs_path`、各時点のサービス順位 `ranking_path` も保存します。配列の先頭は障害期間の1点目です。詳細は[実験条件の記録](notes/decisions/2026-12-17_sequential_ar.md)を参照してください。

### アブレーション実験

```bash
bash scripts/run_ablation.sh
```

設定は `configs/ablation/` に置き、結果は `results/ablation/<variant>/<level>/` に保存します。代表的な変種は `no_ar` と `no_bayes` です。

### 比較手法

```bash
./scripts/run_baselines.sh
```

デフォルトは ε-Diagnosis、RCD、CIRCA、RUN を順に実行します。
RCAEval RE1 Zenodo v2 の375ケースをservice-levelで評価します。
各手法の既存case結果は `--resume` で確認し、未完了caseだけを実行します。
手法とcase並列数を指定する場合は次の通りです。

```bash
./scripts/run_baselines.sh --run 4
./scripts/run_baselines.sh --circa 1
./scripts/run_baselines.sh --baro 4
```

RUNの推論が完了し、集計だけをやり直す場合は次を使います。
このオプションではモデルを起動せず、大容量の診断情報も集計対象から除外します。

```bash
./scripts/run_baselines.sh --run --aggregate-only
```

前処理済みのcase ID一覧と保存結果を照合し、不足していればsummaryを書き換えず停止します。
成功時の出力先は
`results/baselines/rcaeval_re1/run_neural_granger_known_onset/summary_service.json` です。
各行の `Case 125/125, saved` はcase番号とその保存完了を示します。
並列実行では全caseの完了を意味せず、`Inference finished` の後に集計へ進みます。
既存summaryがなければ実験全体のwall-clock時間は復元できず、既存仕様に従って
`total_execution_time_sec`にはcase実行時間の合計を使います（並列実行の経過時間ではありません）。

RUNは`configs/baselines/run.yaml`の`model.params.execution_backend: vectorized`で
入力metricごとの独立したDLinear層をまとめて計算します。epoch数・hidden size・
入力metric数・targetごとに別モデルを学習する条件は削減しません。
`reference`にすると元の層ループで学習できます（循環除去はどちらも同値な高速版）。
新規結果の`run_diagnostics`にbackendと学習・循環除去の時間を記録します。
起動済みプロセスへコード変更は反映されないため、一度停止してから再開してください。

長い正式実験に入る前に、1ケースの少数targetだけで速度と同等性を確認できます。
これは正式case結果を上書きしません。

```bash
PYTHONPATH=src:. uv run python scripts/benchmark_run_optimization.py --dataset re1_tt --targets 3
```

CPUではTTの学習自体が重く、case並列数を増やしても1ケースの仕事量は減りません。
メモリ16 GBの環境ではまず`--workers 2`でメモリ使用量を確認してください。

BAROの実験名は `baro_robust_scorer_known_onset`、モデル識別子は
`baro_robust_scorer` です。`data/raw/baro` に置く旧BARO pilotデータセットとは
別物です。ここではAMBERと条件を揃えるため障害開始時刻を既知とし、
Multivariate BOCPDを含むend-to-end BAROではなく、公式RCAEval実装と同じ
RobustScorerを使います。結果は
`results/baselines/rcaeval_re1/baro_robust_scorer_known_onset/` に保存します。

### 感度分析（RQ4）と修論への反映

[感度分析の設定](configs/sensitivity/sequential_ar_re1.yaml)に従い、同じ375事例で次数と事前分布のハイパーパラメータを一つずつ変えます。
主実験と共通の設定を1回だけ評価し、計21条件の順位を実行時刻ごとに保存します。
前処理済みのRE1を用意し、リポジトリ直下で実行してください。引数は並列に処理する事例数です。

```bash
zsh scripts/run_sensitivity.sh 4
```

通常は原稿を変更しません。実験後に `--update-tex` で表2〜8、図4、本文の集計値を一括更新できます。
[更新と照合の手順](paper/thesis/README.md#数値実験と原稿の連動)に必要な結果と再実行の範囲をまとめました。

```bash
# 推論をせず、保存済みの結果から更新する
zsh scripts/update_thesis_tables.sh

# 書き込まずに原稿の集計値を照合する
zsh scripts/update_thesis_tables.sh --check
```

### 図の生成

```bash
bash scripts/make_figures.sh
```

集計済みの実験結果から、主要結果、アブレーション、比較、感度分析、追加分析の図を `results/figures/` 以下に生成します。

## 結果の格納先

```text
results/
├── main/rcaeval_re1/amber_sequential_ar3_zenodo_v2/
│   ├── service/                   # データセットごとのケース結果
│   └── summary_service.json       # データセット別の評価指標
├── ablation/
│   ├── no_ar/{metric,service}/
│   └── no_bayes/{metric,service}/
├── baselines/                     # 比較手法の結果
├── sensitivity/
│   ├── ar_order/
│   ├── prior/
│   └── window/
├── analysis/
│   ├── by_fault_type/             # 障害種別の分析
│   ├── by_dataset/                # データセット別の分析
│   └── failure_cases/             # 失敗事例
├── figures/
│   ├── main/
│   ├── ablation/
│   ├── comparison/
│   ├── sensitivity/
│   └── analysis/
└── debug/
```

`metric` は個々のメトリクスを、`service` は同一サービスに属する複数メトリクスを集約した順位付けを表します。実験出力の JSON は原則として再生成可能な成果物として扱い、論文で使用する確定済みの図だけを必要に応じて Git 管理します。

## 推奨する実験フロー

1. `data/raw/<benchmark>/` に元データを配置する。
2. 対象benchmarkの設定ファイルにあるデータパスと実験条件を確認する。
3. `scripts/run_main.sh` で主要実験を実行する。
4. `scripts/run_baselines.sh` で比較手法を実行する。
5. `scripts/run_ablation.sh` と `scripts/run_sensitivity.sh` で手法の構成要素とハイパーパラメータを検証する。
6. `scripts/make_figures.sh` で結果を可視化する。
7. `results/analysis/` でデータセット別・障害種別の傾向と失敗事例を整理する。

## 開発時の注意

- 正常期間の学習と標準化に障害期間の情報を混入させず、各時点の予測には直前までの観測だけを使ってください。
- 実験条件は YAML に残し、結果ファイル名またはメタデータから追跡できるようにしてください。
- `src/models/amber.py` を AMBER の正式な実装名とし、旧名 `bayesian_residual_rca` を新しいコードや文書で使用しないでください。
- 大容量データ、実験途中の JSON、デバッグ出力はコミットしないでください。
- 複数条件を比較するときは、データ分割、評価粒度、Top-K、乱数シードを揃えてください。

## ライセンス

ライセンスを定める場合は、リポジトリ直下に `LICENSE` を追加し、本節を更新してください。

## まとめ

結論として、 `master-thesis` は、単なる「RCAモデルを実装して実験するコード置き場」から、
データ→実験設定→モデル→評価→実験結果→解析・図表→修論
という**研究プロセス全体を再現可能に管理するリポジトリ**へ変わりました。

特に重要なのは、**AMBER本体・アブレーション・ベースライン比較・感度分析を明確に分離したこと**です。これから実験が増えても、「この結果は何の実験だったのか」が迷子になりにくくなっています。

### 現在の全体像

以下、それぞれの役割を整理します。

#### 1. `configs/` ―― 「どんな条件で実験したか」

```text
configs/
├── amber.yaml
├── ablation/
│   ├── baro/
│   └── rcaeval_re1_zenodo_v2/
├── main/
├── sensitivity/
└── baselines/
```

ここは**実験条件をコードから分離する場所**です。

重要なのは、

> モデルの実装を変更して実験条件を変える

のではなく、

> YAMLを変更して実験条件を変える

という思想です。

#### `configs/main/rcaeval_re1_zenodo_v2.yaml`

`src/main.py`、`src/runner.py`、`src/aggregate_results.py` の既定設定です。旧 BARO pilot を再現する場合は `--config configs/amber.yaml` を指定します。

---

#### `configs/ablation/`

**アブレーション実験**用です。例えば、

```text
configs/ablation/
├── baro/
│   ├── no_ar.yaml
│   ├── no_bayes.yaml
│   └── no_ar_no_bayes.yaml
└── rcaeval_re1_zenodo_v2/
    ├── no_ar.yaml
    ├── no_bayes.yaml
    └── no_ar_no_bayes.yaml
```

とします。目的は、「AMBERのどの構成要素が性能に寄与しているか？」を検証することです。
例えば、

| Method | AR | Bayesian model comparison |
|---|:---:|:---:|
| AMBER | ✓ | ✓ |
| w/o AR | × | ✓ |
| w/o Bayes | ✓ | × |

という比較を作るための設定です。

---

#### `configs/sensitivity/`

**感度分析**用です。

```text
configs/sensitivity/
├── ar_order.yaml
├── prior.yaml
└── window.yaml
```

アブレーションとの違いが重要です。アブレーションは、「ARあり vs. ARなし」のように**構成要素の必要性**を調べます。

感度分析は、p=1,2,3,5,10 のように、

> ハイパーパラメータを多少変えても結論が変わらないか？

を調べます。したがって、「robustnessの検証」に近い役割です。

---

#### `configs/baselines/`

BAROなどの**比較手法**の設定です。
目的は、「AMBERは既存手法に対して競争力があるか？」を調べること。
つまり、

- `ablation/` → **AMBER内部の分析**
- `baselines/` → **AMBERと他手法の比較**

です。

---

### 2. `data/` ―― 「何を観測したか」

ここは基本的に従来通りです。

```text
data/
├── raw/
│   ├── baro/
│   ├── rcaeval_zenodo_v2/
│   └── legacy/
└── processed/
    ├── baro/
    ├── rcaeval_zenodo_v2/
    └── legacy/
```

#### `data/raw/`

benchmark別の**元データ**です。BARO pilotは `data/raw/baro/`、正式RCAEvalは `data/raw/rcaeval_zenodo_v2/` に分離します。
ここは原則としてimmutable、つまり、研究コードから書き換えない方針にします。

---

#### `data/processed/`

AMBERへ入力できる形へ前処理したデータです。
例えば、

```text
data/processed/
└── baro/
    └── default/
        └── sock_shop/
            └── catalogue_cpu/
                └── 1/
                    ├── normal_data.csv
                    ├── abnormal_data.csv
                    └── graph_info.json
```

のような構造です。AMBERが実際に使う中心的な情報は、

\[
X^{(N)} = \{X(t):t<t_F\}
\]

と

\[
X^{(A)} = \{X(t):t\geq t_F\}
\]

です。

`graph.json` については、これまで決めた通り、**因果グラフ・コールグラフをAMBERのRCA推論に入力しない**という研究上の制約があります。

---

### 3. `src/` ―― 「研究手法そのもの」

ここが研究コードの中心です。

```text
src/
├── models/
│   ├── amber.py
│   ├── sequential_ar.py
│   ├── ablations/
│   └── baselines/
├── evaluation/
└── ...
```

#### `src/models/amber.py` と `src/models/sequential_ar.py`

`AMBER.fit_predict` がメトリクス別の採点とサービス集約を担当します。逐次モデルの正規化、1期先予測と事後更新は `sequential_ar.py` にあります。

---

#### `src/models/ablations/`

AMBERの構成要素を除去・置換するための実装を置く場所です。
ただし、前にも触れた通り、

```text
amber_no_ar.py
amber_no_bayes.py
amber_no_xxx.py
```

を大量に作るのは避けたいです。
可能なら `amber.py` の共通処理を再利用し、

```python
use_ar=False
```

などで切り替える設計にします。
ここには、どうしても別実装が必要なものだけ置くのがよいです。

---

#### `src/models/baselines/`

BAROなどの**既存手法・比較手法**を実装する場所です。AMBERとは明確に分離します。

---

### 4. `src/evaluation/` ―― 「良いRCAとは何か」

ここはモデルではなく**評価方法**を担当します。
AMBERが、

```text
cartservice_cpu
paymentservice_cpu
...
```

というランキングを返したら、AC@1,\ AC@3,\ AC@5 や Avg@1,\ Avg@3,\ Avg@5 を計算するのはこちら側です。

非常に重要なのは、Model≠Evaluation として分離することです。

これによりBAROを実装しても、

```text
AMBER ranking
      ↓
同じevaluation

BARO ranking
      ↓
同じevaluation
```

とできます。つまり**公平な比較**になります。

---

### 5. `scripts/` ―― 「実験開始ボタン」

```text
scripts/
├── run_main.sh
├── run_ablation.sh
├── run_baselines.sh
├── run_sensitivity.sh
└── make_figures.sh
```

ここは研究者が実験するときの**インターフェース**です。
理想的には、毎回

```bash
python src/main.py --foo ... --bar ...
```

という長いコマンドを覚える必要をなくします。

#### `run_main.sh`

AMBERのMain Experiment。

```bash
./scripts/run_main.sh
```
↓
Online Boutique / Sock Shop / Train Ticket
↓
service / metric
↓
AC@K / Avg@K

という流れです。

---

#### `run_ablation.sh`

アブレーションを一括実行します。

最終的には、

```bash
./scripts/run_ablation.sh
``` 
だけで、

```text
AMBER
w/o AR
w/o Bayes
```
を全部回せると理想的です。

---

#### `run_sensitivity.sh`

[感度分析（RQ4）](configs/sensitivity/sequential_ar_re1.yaml)で、次数 1、3、5、7、9、11、13 と事前分布の設定を比較します。

---

#### `make_figures.sh`

実験結果から修論用Figureを生成します。

したがって、

```text
run_main.sh
     ↓
JSON
     ↓
make_figures.sh
     ↓
PDF/PNG
```

という関係です。

---

### 6. `results/` ―― 今回最も大きく変わったところ

以前は、

```text
results/metrics/
```

を中心としていました。
これだと実験が増えたとき、

> これは本実験？
> アブレーション？
> prior変えたやつ？

が分からなくなります。
そこで**実験の目的別**に分けました。

```text
results/
├── main/
├── ablation/
├── baselines/
├── sensitivity/
├── analysis/
├── figures/
└── debug/
```

---

### 7. `results/main/rcaeval_re1/` の主実験結果

`amber_sequential_ar3_zenodo_v2/` に逐次モデルの結果を保存します。旧実験の `amber_zenodo_v2/` とは保存先を分けています。ケース別 JSON と集計結果は Git 管理の対象外です。

---

### 8. `results/ablation/`

例えば、

```text
results/ablation/
├── no_ar/
└── no_bayes/
```

です。

ここには、

> AMBERから特定要素を除いたらどうなったか

という結果だけを置きます。Main Resultと混ぜません。

---

### 9. `results/baselines/`

BAROなどとの比較結果。

最終的には修論の、

**Comparison with Existing Methods**

に対応します。

---

### 10. `results/sensitivity/`

```text
results/sensitivity/
├── ar_order/
├── prior/
└── window/
```

例えば `ar_order/` なら、

\[
p=1,2,3,5,10
\]

について、

\[
p \mapsto Avg@K
\]

を保存します。

修論では、

> AMBERの性能が特定の \(p=3\) だけに依存しているわけではない

という主張の根拠になります。

---

### 11. `results/analysis/`

ここは**単純な性能評価より一段深い考察**です。

```text
results/analysis/
├── by_fault_type/
├── by_dataset/
└── failure_cases/
```

例えば、

\[
\mathrm{Avg@5}_{CPU}
\]

\[
\mathrm{Avg@5}_{memory}
\]

\[
\mathrm{Avg@5}_{delay}
\]

\[
\mathrm{Avg@5}_{loss}
\]

を比較できます。

そして、

> AMBERはCPU/memoryには強いが、delayでは下流サービスへの異常伝播との区別が難しい

などの考察につなげます。

`failure_cases/` は特に重要で、

> **なぜAMBERが間違えるのか？**

を分析する場所です。

---

### 12. `results/figures/`

```text
results/figures/
├── main/
├── ablation/
├── comparison/
├── sensitivity/
└── analysis/
```

ここは**論文に載せられる完成図**です。

例えば、

```text
main/overall_performance.pdf
ablation/ablation_avg5.pdf
sensitivity/ar_order.pdf
analysis/by_fault_type.pdf
```

などです。

生のJSONとFigureを分離したことで、

\[
\text{raw results}
\rightarrow
\text{analysis}
\rightarrow
\text{publication figure}
\]

という流れが明確になりました。

---

### 13. `results/debug/`

これは研究成果ではありません。

例えば、

- AR residualのプロット
- Bayes Factorの途中値
- 正常/異常分布の確認
- ACF
- 特定ケースのデバッグ

などを一時的に出します。

つまり、「研究中には必要だが論文には載せないもの」です。

---

### 14. `tests/`

ここは今後かなり重要になります。

AMBERの性能が高くなってくるほど、

> 「コードのバグで高くなってない？」

という疑いを潰す必要があります。

例えば、

```text
tests/
├── test_amber.py
├── test_evaluation.py
└── test_data_loader.py
```

として、

- 正常/異常分割が正しい
- ranking順が正しい
- Bayes Factor計算が解析解と一致
- service/metric変換が正しい
- ground truth leakageがない

などを検証できます。

---

### 15. `notes/`

これは**研究者としての自分向け**です。

例えば、

```text
notes/
├── research_log.md
├── amber_theory.md
├── experiment_notes.md
└── meeting_notes.md
```

など。

特に、

> 8/14：ARなし実験。Online Boutiqueで性能低下。
> 仮説：raw系列の自己相関によりiid仮定が崩れるため。

のような記録を残しておくと、数か月後にDiscussionを書くとき非常に助かります。

---

### 16. `paper/` ―― 研究成果を文章にする場所

```text
paper/
├── shared/
├── thesis/
└── slide/
```

#### `paper/thesis/`

修士論文本体。

現在の

```text
sections/
├── 01_intro.tex
├── 02_background.tex
├── 03_method.tex
├── 04_experiment.tex
...
```

という構成は非常に自然です。

```text
src/models/amber.py
        ↓
03_method.tex

results/main/
results/ablation/
results/baselines/
results/sensitivity/
        ↓
04_experiment.tex

results/analysis/
        ↓
05_discussion.tex
```

という**コードと論文の対応関係**ができました。

---

### 17. `paper/shared/`

例えば、

```text
ref.bib
```

など、修論と発表スライドで共有するものを置けます。

同じ文献情報を、

```text
thesis/ref.bib
slide/ref.bib
```

と二重管理するのを避けられます。

---

### 18. `paper/slide/`

研究室発表・学会発表・修論審査用のBeamerなどです。

つまり、

```text
paper/thesis/
```

が文章、

```text
paper/slide/
```

がプレゼンです。

---

### 19. `.gitignore` の役割も以前より重要になった

今回、

```gitignore
results/main/**/*.json
results/ablation/**/*.json
...
```

としたことで、

**実験結果そのものはGitHubへ大量にpushしない**設計になっています。

一方、

```text
.gitkeep
```

は追跡します。
つまりGitHubには、

```text
results/
└── main/
    └── amber/
        ├── metric/
        └── service/
```

という**設計図だけ残る**。

ローカルで実験すると、

```text
metric/
└── online_boutique/
    ├── cartservice_cpu_run1.json
    ├── ...
```

が生成されますが、Gitには載りません。

---

### 20. `pyproject.toml` と `uv.lock`

`pyproject.toml` は、この研究コードを動かすためのPython依存関係の定義です。`uv.lock` は実際に使用するバージョンを固定する再現性のsource of truthです。

通常の実験・テスト環境は、

```bash
uv sync
```

だけで別PCでも再現できます。baseline用の依存関係は通常環境に含めず、必要なときだけ `uv sync --group baseline` を実行します。

---

### 21. `README.md`

READMEはこのリポジトリ全体の**取扱説明書**です。

最終的には第三者がREADMEだけ読んで、

```text
1. これは何の研究？
        ↓
2. AMBERとは？
        ↓
3. データはどこ？
        ↓
4. 環境構築は？
        ↓
5. Main experimentはどう実行する？
        ↓
6. Ablationは？
        ↓
7. 結果はどこ？
        ↓
8. 修論はどこ？
```

を理解できる状態にします。

---

### 全体を「研究の流れ」として見ると

今回の構造変更の本質はここです。

```text
                  ┌─────────────────┐
                  │      data/      │
                  │ 観測データ       │
                  └────────┬────────┘
                           ↓
                  ┌─────────────────┐
                  │    configs/     │
                  │ 実験条件         │
                  └────────┬────────┘
                           ↓
                  ┌─────────────────┐
                  │ src/models/     │
                  │ AMBER / baseline│
                  └────────┬────────┘
                           ↓
                  ┌─────────────────┐
                  │ src/evaluation/ │
                  │ AC@K / Avg@K    │
                  └────────┬────────┘
                           ↓
                  ┌─────────────────┐
                  │    results/     │
                  │ 実験結果         │
                  └────────┬────────┘
                           ↓
                ┌──────────┴──────────┐
                ↓                     ↓
       results/analysis/       results/figures/
          統計的解析              可視化
                └──────────┬──────────┘
                           ↓
                  ┌─────────────────┐
                  │     paper/      │
                  │ 修論・発表       │
                  └─────────────────┘
```

そして横から、

```text
scripts/
```

がこれらを実行し、

```text
tests/
```

が正しさを保証し、

```text
notes/
```

が研究過程を記録する、という構造です。
