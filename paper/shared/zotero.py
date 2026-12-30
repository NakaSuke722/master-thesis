"""Add a single Zotero reference to ref.bib without rewriting existing entries."""

import argparse
import re
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import URLError

import bibtexparser
from bibtexparser.bibdatabase import BibDatabase

BIB = Path(__file__).with_name("ref.bib")
API = "http://127.0.0.1:23119/api/users/0/items/top"
# Never export local attachment paths, tags, notes or abstracts to Git.
FIELDS = set("""
    ENTRYTYPE ID author editor title booktitle journal publisher address year
    volume number pages doi series edition organization school institution
    howpublished url month type
""".split())


def parse(text):
    parser = bibtexparser.bparser.BibTexParser(ignore_nonstandard_types=False)
    return bibtexparser.loads(text, parser=parser).entries


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("query", help="Zoteroで1件に絞れるタイトルの一部")
    cli.add_argument("--key", help="固定する引用キー（省略時はZoteroの出力を使用）")
    args = cli.parse_args()
    if not args.query.strip():
        cli.error("検索語が空です")
    params = urlencode({"q": args.query, "format": "bibtex", "limit": 2})
    try:
        with urlopen(f"{API}?{params}", timeout=20) as response:
            entries = parse(response.read().decode("utf-8"))
            count = int(response.headers.get("Total-Results", len(entries)))
    except URLError as exc:
        cli.error(f"Zoteroの起動とローカルAPI設定を確認してください: {exc}")
    if count != 1 or len(entries) != 1:
        cli.error("文献を1件に絞れません。タイトルの指定を見直してください")
    entry = {k: v for k, v in entries[0].items() if k in FIELDS}
    key = entry["ID"] = args.key or entry["ID"]
    if not re.fullmatch(r"[\w:.-]+", key):
        cli.error("--key で英数字などの引用キーを指定してください")
    text = BIB.read_text(encoding="utf-8")
    doi = entry.get("doi", "").casefold()
    for old in parse(text):
        if doi and old.get("doi", "").casefold() == doi:
            print("登録済み:", old["ID"])
            return
        if key.casefold() == old["ID"].casefold():
            cli.error("引用キーが重複しています。別の --key を指定してください")
    db = BibDatabase()
    db.entries = [entry]
    record = bibtexparser.dumps(db)
    with BIB.open("a", encoding="utf-8") as out:
        out.write(("\n" if text else "") + record)
    print(f"追加しました: \\cite{{{key}}}")


if __name__ == "__main__":
    main()
