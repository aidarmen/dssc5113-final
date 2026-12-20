#!/bin/sh
# Build the report PDF from report/REPORT.md. Run from the repository root.
cd report
pandoc REPORT.md -o REPORT.pdf --pdf-engine=xelatex \
  -V geometry:margin=1.3cm -V fontsize=10pt -V mainfont="Arial Unicode MS" -V pagestyle=empty
