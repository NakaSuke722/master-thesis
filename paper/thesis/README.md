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
