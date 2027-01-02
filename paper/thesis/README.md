# 修論のビルドと文献管理

## PDF を作る

日本語対応の TeX Live（MacTeX など）で、リポジトリのルートから実行する。

```sh
(cd paper/thesis && latexmk -Werror)
```

[`.latexmkrc`](.latexmkrc) が upLaTeX、upBibTeX、dvipdfmx を必要に応じて実行する。
出力は [main.tex](main.tex) と同じディレクトリの `main.pdf`。SyncTeX も生成する。
手元の [ref.bib](../shared/ref.bib) を使うため、ビルド時に Zotero の起動や Python のセットアップは不要。
編集中は `cd paper/thesis` の後に `latexmk -pvc` で変更を監視できる。
中間ファイルだけを削除するには `latexmk -c`、PDF も削除するには `latexmk -C` を使う。

## Zotero から文献を追加する

1. Zotero デスクトップ版を起動し、設定の「詳細」でこのコンピューター上の他のアプリケーションとの通信を許可する。
2. マイ・ライブラリに論文を保存し、著者・題名・年・DOI を確認する。
3. リポジトリのルートで、1件に絞れるタイトルの一部と引用キーを指定する。

```sh
uv run --group thesis paper/shared/zotero.py "RCAEval" --key Pham2025RCAEval
```

この例は登録済みなので、同じ DOI の既存キーを表示して終了する。
新規文献では `--key` を省くと Zotero が出力したキーを使う。
検索結果が0件または複数件の場合、あるいは別の論文とキーが重複する場合は追記しない。

[取り込みスクリプト](../shared/zotero.py) はローカル API から書誌情報を読み、共有の `paper/shared/ref.bib` に1件ずつ追記する。
添付ファイルのパス・メモ・要旨・タグは取り込まない。
Zotero での修正や削除は自動反映されない。訂正時は引用キーを保って既存の項目を修正する。
DOI がない文献はキーで重複を判定するため、別キーでの二重登録に注意する。
コミット前に `git diff -- paper/shared/ref.bib` で書誌情報と公開範囲を確認する。

## 本文で引用する

```tex
RCAEval~\cite{Pham2025RCAEval} の RE1 を用いる．
```

`junsrt` で引用順に番号が付き、本文で引用した文献だけが謝辞の後、付録の前に掲載される。
登録済みの引用キーは [ref.bib](../shared/ref.bib) の各エントリの先頭で確認できる。
引用が `[?]` の場合はキーの綴りと `main.blg` を確認し、上のビルドコマンドを再実行する。

## 数値実験と原稿の連動

[第4節](sections/04_experiment.tex)は[集計済みのTeX](generated/experiment.tex)を読み込む。PDFのビルドに実験データやPythonは不要。
表2〜8、図4、本文で引用する集計値を変更するときは、リポジトリ直下で次を実行する。

```bash
zsh scripts/update_thesis_tables.sh          # 保存済みの結果を再集計
zsh scripts/update_thesis_tables.sh --check  # 差分や入力の不整合があれば書き込まず異常終了
(cd paper/thesis && latexmk -Werror)
```

### 実験と同時に更新する場合

既定では実験だけを実行する。次の例はそれぞれの処理の成功後に第4節全体の数値を更新する。
初めて結果を揃えるときは前処理と依存関係の準備を済ませ、最後の実験にだけ `--update-tex` を付ける。

```bash
PYTHONPATH=src uv run python scripts/validate_sequential_ar.py --update-tex
zsh scripts/run_main.sh service --update-tex
zsh scripts/run_baselines.sh --thesis 4 --update-tex
zsh scripts/run_sensitivity.sh 4 --update-tex
```

- RQ1 はシミュレーションの32試行の軌跡と集計値を照合する。
- RQ2・RQ3 では `--thesis` が CIRCA、BARO、RCD、ε-Diagnosis を選ぶ。既存の `--all` は RUN を含み BARO を含まない。前処理済みの RE1 の事例情報を基準に、主実験と4手法の事例IDの集合、正解サービス、障害の種類、版、窓幅、観測点数、入力列数、評価単位と手法ごとの設定を照合する。精度は順位から再計算し、候補外の事例も分母に含める。
- RQ4 は `results/sensitivity/rcaeval_re1/sequential_ar_re1/run-*.json` に実行ごとの条件、事例情報、順位を保存する。同時更新時はその実行結果を使い、単独更新時は最新の保存分を使う。過去の実行を選ぶには `--sensitivity-run <JSONへのパス>` を付ける。全条件と事例が揃い、基準の順位が主実験と全件一致することを確認する。
- いずれかの結果が不足した場合や条件が異なる場合は原稿を更新しない。実験の出力は残る。入力を揃えた後、単独更新で再試行できる。主実験・既存手法・シミュレーションの出力先は従来どおりなので、再計算前に必要な旧結果を退避する。
- 設定の説明、欠測数の原データ調査、結果の解釈は執筆者が管理する。数値の更新後は本文の大小関係や結論を確認し、集計済みTeXと原稿を一緒にコミットする。
