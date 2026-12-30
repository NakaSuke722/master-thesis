# UTF-8 / upLaTeX → DVI → PDF
$pdf_mode = 3;
$latex = 'uplatex -kanji=utf8 -synctex=1 -interaction=nonstopmode -file-line-error -halt-on-error %O %S';
$bibtex = 'upbibtex -kanji=utf8 %O %B';
$dvipdf = 'dvipdfmx %O -o %D %S';
@default_files = ('main.tex');
# junsrt.bst は TeX Live の pBibTeX 用ディレクトリにある。
$kpsewhich = 'kpsewhich -progname=upbibtex %S';
