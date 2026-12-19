# AMBER AR(3) と既存の RCA 手法の比較

2026-12-19 に RCAEval RE1（Zenodo v2、レコード `14590730`）の保存済み順位を再集計した。対象は Online Boutique、Sock Shop、Train Ticket 各125件。全手法で障害開始時刻を既知とし、正常・異常の各期間から最大600点を入力して、正解サービスの順位を評価した。

## 全375ケース

| 手法 | AC@1 | AC@3 | AC@5 | Avg@5 |
| --- | ---: | ---: | ---: | ---: |
| **AMBER AR(3)** | **62.93%（236件）** | **83.47%（313件）** | **90.93%（341件）** | **80.48%** |
| CIRCA（PC + RHT） | 50.67%（190件） | 78.67%（295件） | 87.47%（328件） | 73.87% |
| BARO（RobustScorer） | 16.53%（62件） | 57.60%（216件） | 73.87%（277件） | 50.51% |
| RCD | 26.13%（98件） | 36.53%（137件） | 37.33%（140件） | 34.13% |
| ε-Diagnosis | 1.07%（4件） | 9.33%（35件） | 13.87%（52件） | 8.43% |

AC@k は正解サービスが上位 k 件に入った割合で、括弧内は的中件数。Avg@5 は AC@1 から AC@5 までの算術平均。全体の値と手法間の差は、丸める前のケース別結果から計算した。各指標の最高値を太字で示す。

AMBER は全体の4指標で最高値となった。次点の CIRCA より、正解を1位に挙げたケースが46件、上位5件に含めたケースが13件多かった。以下は各ケースでの比較で、差は AMBER から CIRCA を引いた値。AC@k で「同じ」は、両方が的中した場合と両方が外した場合を含む。

| 指標 | AMBERが高い | CIRCAが高い | 同じ | 差（ポイント） |
| --- | ---: | ---: | ---: | ---: |
| AC@1 | 92 | 46 | 237 | +12.27 |
| AC@3 | 51 | 33 | 291 | +4.80 |
| AC@5 | 33 | 20 | 322 | +3.47 |
| Avg@5 | 120 | 80 | 175 | +6.61 |

## データセット別（各125ケース）

| データセット | 手法 | AC@1 | AC@3 | AC@5 | Avg@5 |
| --- | --- | ---: | ---: | ---: | ---: |
| Online Boutique | AMBER AR(3) | **56.80%** | 79.20% | 88.00% | 75.52% |
| Online Boutique | CIRCA（PC + RHT） | 55.20% | **86.40%** | 93.60% | **80.96%** |
| Online Boutique | BARO（RobustScorer） | 18.40% | 84.80% | **98.40%** | 69.76% |
| Online Boutique | RCD | 50.40% | 68.00% | 68.80% | 64.00% |
| Online Boutique | ε-Diagnosis | 3.20% | 24.00% | 37.60% | 22.40% |
| Sock Shop | AMBER AR(3) | **76.80%** | **96.00%** | **100.00%** | **92.16%** |
| Sock Shop | CIRCA（PC + RHT） | 54.40% | 83.20% | 95.20% | 78.40% |
| Sock Shop | BARO（RobustScorer） | 19.20% | 60.80% | 85.60% | 55.68% |
| Sock Shop | RCD | 20.80% | 31.20% | 32.00% | 28.48% |
| Sock Shop | ε-Diagnosis | 0.00% | 0.80% | 0.80% | 0.48% |
| Train Ticket | AMBER AR(3) | **55.20%** | **75.20%** | **84.80%** | **73.76%** |
| Train Ticket | CIRCA（PC + RHT） | 42.40% | 66.40% | 73.60% | 62.24% |
| Train Ticket | BARO（RobustScorer） | 12.00% | 27.20% | 37.60% | 26.08% |
| Train Ticket | RCD | 7.20% | 10.40% | 11.20% | 9.92% |
| Train Ticket | ε-Diagnosis | 0.00% | 3.20% | 3.20% | 2.40% |

AMBER と CIRCA の Avg@5 の差は、Sock Shop で +13.76 ポイント、Train Ticket で +11.52 ポイント、Online Boutique で −5.44 ポイントだった。Online Boutique で最も高かったのは、AC@1 では AMBER、AC@3 と Avg@5 では CIRCA、AC@5 では BARO だった。

## 障害種別ごとの Avg@5（各75ケース）

| 障害種別 | AMBER AR(3) | CIRCA | BARO | RCD | ε-Diagnosis |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cpu` | 77.07% | **78.93%** | 47.20% | 46.13% | 6.13% |
| `delay` | **73.07%** | 57.60% | 48.80% | 14.13% | 15.73% |
| `disk` | 90.93% | **93.87%** | 65.87% | 50.67% | 9.07% |
| `loss` | **62.13%** | 47.47% | 39.47% | 24.00% | 7.47% |
| `mem` | **99.20%** | 91.47% | 51.20% | 35.73% | 3.73% |

各障害種別は3データセットから25件ずつを含む。AMBER の Avg@5 は通信遅延（`delay`）、パケット損失（`loss`）、メモリ（`mem`）で最も高く、CPU とディスクでは CIRCA が最も高かった。

## 先行研究と評価条件

比較値は本リポジトリの実装で得た。各手法の設定と参照元は [主実験の設定](../../configs/main/rcaeval_re1_zenodo_v2.yaml) と [比較手法の設定](../../configs/baselines/) にある。AMBER は切片ありの AR(3) で、各サービスの上位3メトリクスの RCS を平均した。比較手法ではメトリクスの順位を上から読み、各サービスの初出順で順位を付けた。

| 手法と原論文 | 今回の実装・条件 |
| --- | --- |
| [CIRCA（Li ら、KDD 2022）](https://doi.org/10.1145/3534678.3539041) | 正常・異常の両期間から PC でグラフを推定し、RHT で採点。Online Boutique は full PC、Sock Shop と Train Ticket は PC 入力を最大60メトリクス、条件集合のサイズを最大1に制限。PC 入力外も親なしで採点した。 |
| [BARO（Pham ら、FSE 2024）](https://doi.org/10.1145/3660805) | 障害開始時刻は既知のため、変化点検出を省き RobustScorer を使用。正常時の中央値と四分位範囲で標準化し、異常時の符号付き最大値で採点した。 |
| [RCD（Ikram ら、NeurIPS 2022）](https://proceedings.neurips.cc/paper_files/paper/2022/hash/c9fcd02e6445c7dfbad6986abee53d0d-Abstract.html) | PyRCA を参照した局所的な多段階探索。離散化のビン数と分割単位は5、乱数シードは42。 |
| [ε-Diagnosis（Shan ら、WWW 2019）](https://doi.org/10.1145/3308558.3313653) | PyRCA を参照し、正常末尾と異常先頭を同じ長さに調整。ブートストラップ200回、有意水準0.01、乱数シード42。 |

RCD と ε-Diagnosis は最大5メトリクスを返すため、サービス数が5未満のケースがそれぞれ347件、276件あった。全5手法で空の順位表は0件。候補の補充やケースの除外はせず、正解サービスが候補にない場合も分母に含めて不正解とした。結果はこの実装と評価条件に限って解釈する。

### RUN の参考値

[RUN（Lin ら、AAAI 2024）](https://doi.org/10.1609/aaai.v38i1.27772) は保存済みの結果が Online Boutique 125件、Sock Shop 5件、Train Ticket 0件のため、375件の比較から除外した。Online Boutique 全125件での AC@1、AC@3、AC@5、Avg@5 は順に 12.00%、52.00%、72.00%、48.00% だった。

この125件はすべて循環除去後のグラフに辺がなく、全メトリクスの PageRank が同点だった。順位は入力列の順序に依存する。さらに108件は実行バックエンドの記録がなく、17件は `vectorized` だった。これらの参考値から RUN の識別性能は判断できない。

## 検証と再集計

コミット `5c49494` の設定で、AMBER と比較4手法の計1,875件を照合した。ケースID、データ源、元のケースパス、前処理、入力点数、メトリクス数、正解サービスが各手法で一致した。各結果のモデルパラメータを設定と照合し、`case_info.json` の正解と保存済み順位から再計算した指標が、各ケースの記録およびデータセット別の `summary_service.json` と一致することを確認した。推論の再実行やモデルの変更は行っていない。

`results/main/rcaeval_re1/` と `results/baselines/rcaeval_re1/` に各手法のケース別 JSON と集計結果がある環境で、次のコマンドにより全体表を再計算できる。

```sh
uv sync --locked --group baseline
PYTHONPATH=src uv run --frozen --group baseline python - <<'PY'
import json
from aggregate_results import aggregate_config
from experiments.config import load_config
from experiments.paths import experiment_dir

configs = ["main/rcaeval_re1_zenodo_v2", "baselines/circa", "baselines/baro",
           "baselines/rcd", "baselines/epsilon_diagnosis"]
for name in configs:
    cfg = load_config(f"configs/{name}.yaml")
    root = experiment_dir(cfg)
    result = aggregate_config(cfg, "service", require_complete=True)
    assert result["summary"] == json.loads((root / "summary_service.json").read_text())["summary"]
    hits = [0] * 5
    for ds in cfg["datasets"]:
        paths = list((root / "service" / ds).glob("*.json"))
        assert len(paths) == 125
        for path in paths:
            d = json.loads(path.read_text())
            assert d["model_parameters"] == cfg["model"]["params"]
            for i in range(5):
                hits[i] += d["evaluation_ground_truth"] in d["predicted_ranking"][:i+1]
    assert result["number_of_cases"] == 375
    print(name, hits, *(f"{hits[i]/375:.2%}" for i in (0, 2, 4)), f"{sum(hits)/1875:.2%}")
PY
```
