# 修士論文の執筆方針と序論・第2節の根拠

2026年12月30日、draft0 から draft5 まで段階的に作成する計画を撤回した。
[10月13日の記録](../diary/2026-10-13.md)にある draft0 のマージとタグ付けは、以後の執筆の前提にしない。
draft0 は読者設定と問題例の参考にとどめ、[修論本文](../../paper/thesis/main.tex)に教授のレビューに提出できる形で各節を書き進める。
旧稿の図表と執筆メモは [draft0 を取り込んだ時点の原稿](https://github.com/NakaSuke722/master-thesis/tree/0949cd9e3e0c36f9318c8215ef6d8564a112908e/paper/thesis) から参照できる。

## 2026年12月31日　序論のレビューを受けた節の役割分担

- [序論](../../paper/thesis/sections/01_intro.tex)の冒頭では、利用者への影響を抑えるために運用担当者がどこから調査を始めるかという課題を示す。先行研究と応答時間の例から、時系列の変化を検出できても、障害の起点まで絞り込めるかは別に検証する必要があることを説明する。
- 「根本原因の順位付け」は、原因の候補となるサービスを調査の優先度順に並べることを指す。先行研究との差は、メトリクスごとに自己回帰モデルを継続する場合と切り替える場合を比較し、その結果を根本原因の順位付けに用いる点にある。比較の範囲は序論で紹介した5手法に限定する。BAROの変化点検出と根本原因の評価は区別する。
- 研究課題はスコアの挙動（RQ1）、既存手法との比較（RQ2）、システム・障害種別による違い（RQ3）とする。その後に、運用担当者の調査範囲の判断と、RCAの研究者によるスコアの解釈・適用範囲の検討にどんな根拠を提供するかを述べる。評価対象は原因サービスの順位であり、AMBERによる復旧時間の短縮は測定していない。
- [手法](../../paper/thesis/sections/03_method.tex)には説明用の図、仮定、予測分布、スコアの更新式と集約方法を、[評価実験](../../paper/thesis/sections/04_experiment.tex)には実験条件、指標、数値結果と比較上の留意点を移した。両節は加筆前のため、今回のレビュー用PDFには含めない。
- 序論の構成は [MicroHECL 第I節](https://arxiv.org/pdf/2103.01782)と [CIRCA 第1節](https://arxiv.org/pdf/2206.05871)の問題提起から提案・貢献へ進む流れを参考にした。今回は結果を評価実験で示す。本文の折り返しと改ページは組版に任せ、段落の切れ目とページをまたぐ行をPDFで確認する。

## 2027年1月1日　第2節の記号と実装の対応

- [問題提起と背景](../../paper/thesis/sections/02_background.tex)は障害発生時刻が既知の事例を扱う。[記号一覧](../../paper/shared/amber_notation.tex)の第1表に合わせて、観測行列の行を時点、列をメトリクスとした。根本原因スコアは解釈と用途までを述べ、計算式と集約方法は第3節で扱う。
- [データ分割](../../src/prepare_rcaeval_re1.py)の条件に従い、障害発生時刻と一致する観測点は障害期間に含める。両期間の添字は1から振り直す。[標準化の実装](../../src/models/sequential_ar.py)では正常期間の観測点数を分母に分散を求め、両期間に同じ平均と標準偏差を用いる。本文では欠測のない系列を扱う。
- 表1は序論の例を具体化した説明用の系列である。正常期間の平均は200 ms、標準偏差は100 msで、標準化後に1の直後に再び1が現れる回数は正常期間で0回、障害期間で3回となる。

## 本文で採用した理論と評価

- [逐次ベイズ AR の研究判断](https://github.com/NakaSuke722/master-thesis/blob/c425d2212e776772e86b8f6c550445f0d51b35e7/notes/decisions/2026-12-17_sequential_ar.md)と[実装](https://github.com/NakaSuke722/master-thesis/blob/c425d2212e776772e86b8f6c550445f0d51b35e7/src/models/sequential_ar.py)を基準とする。主実験は切片付き AR(3)。実測値から両モデルの更新前の予測密度を評価し、対数比（分子は $M_1$）を累積する。draft0 の反実仮想予測と残差の比較、ゼミ用の切片なし AR(1) は主実験の説明には使わない。
- 合成実験の最終スコアの中央値は `results/analysis/amber_sequential_ar3_synthetic/rcs_paths.csv` の各条件の第300時点、32試行から再計算し、同じディレクトリの `summary.json` と照合した。
- [RE1の比較記録](https://github.com/NakaSuke722/master-thesis/blob/c425d2212e776772e86b8f6c550445f0d51b35e7/notes/experiments/2026-12-19_amber_ar3_baselines_re1.md)に対応する5手法の保存済み最終順位と `case_info.json` の正解を照合した。全体は375件、システム別は各125件、障害種別は各75件で集計した。候補外も分母に含め、丸め前の件数から割合を計算した。
- 比較は本研究の実装条件に限る。BARO は開始時刻既知で符号付き偏差の最大値を使う。CIRCA は Sock Shop と Train Ticket でグラフ推定の入力を60系列まで、条件集合を1変数までに制限した。旧手法のアブレーションから現行の構成要素の寄与は推定しない。

## 原典と本文の対応

| 本文での用途 | 確認箇所 |
| --- | --- |
| マイクロサービスの機能とメッセージのやり取り | [Dragoni ら](https://arxiv.org/pdf/1606.04036#page=2) 定義2、3。[書籍掲載版](https://doi.org/10.1007/978-3-319-67425-4_12)を引用した。 |
| 同じサービスの複数コンテナへの展開、障害の波及と伝播経路の探索 | [Liu らの MicroHECL](https://arxiv.org/pdf/2103.01782) 第I、III、IV節。第III節で指標間の相関に基づく候補の評価を説明している。 |
| サービスとメトリクスの対応、監視記録の多変量時系列としての表現 | [Pham らの BARO](https://arxiv.org/pdf/2405.09330#page=3) 第2.1、2.2節。第2節では障害の有無や発生時刻の推定は扱わない。 |
| 正常時と障害時を区別する変数に隣接するメトリクスの探索 | [Ikram らの RCD](https://proceedings.neurips.cc/paper_files/paper/2022/file/c9fcd02e6445c7dfbad6986abee53d0d-Paper-Conference.pdf) Algorithm 1 |
| 親変数を条件とした分布の変化 | [Li らの CIRCA](https://arxiv.org/pdf/2206.05871) 定理3.4、第4節 |
| 正常時と障害時の標本の比較 | [Shan らの ε-Diagnosis](https://monadyn.github.io/Papers/p3215-shan.pdf) Algorithm 1、式 (3) |
| 障害の開始時刻の推定と中央値・四分位範囲を用いた評価 | [Pham らの BARO](https://arxiv.org/pdf/2405.09330) Algorithm 1、第3.4.1節の式 (3)、(4)。開始時刻の推定に多変量の変化点検出を用い、その後にRobustScorerで各メトリクスを評価する。 |
| ベイズ因子と周辺尤度の比 | [Kass と Raftery](https://sites.stat.washington.edu/courses/stat527/s14/readings/KassRaftery_jasa1995.pdf) 第3節の式 (1)、(2)。手法では正常期間を条件にして予測密度の積に分解した。 |
| RE1 の対象システムと障害事例の内訳 | [RCAEval](https://doi.org/10.1145/3701716.3715290) 第3節。使用データは [Zenodo v2](https://doi.org/10.5281/zenodo.14590730)。 |

数値実験の比較対象は CIRCA、RCD、ε-Diagnosis、BARO の4手法。精度はすべて本研究での測定値である。
