# Overleaf Instructions

Upload the full contents of this folder to Overleaf, or upload the generated `Overleaf.zip` file from `07_Report`.

```text
07_Report/Overleaf
```

Set the main document to:

```text
main.tex
```

The project contains:

- `main.tex`: main LaTeX entry file
- `front_matter.tex`: declaration, abstract, acknowledgements, and abbreviations
- `chapters/`: Chapters 1-7
- `appendices/`: experiment commands and generated artifact summary
- `references.tex`: numeric reference list
- `figures/`: all report figures used in Chapters 3-5

Recommended Overleaf compiler:

```text
pdfLaTeX
```

Formatting applied in `main.tex`:

- A4 page size with 1.25 inch left margin and 1 inch top/right/bottom margins.
- 12 pt Times-style font.
- One-and-a-half line spacing for main text.
- Justified paragraphs with first-line indentation.
- Compact chapter, section, and subsection heading spacing.
- Single-spaced table bodies with smaller table text.
- Numbered figure and table captions.
- Automatic Table of Contents, List of Figures, and List of Tables.

The figure files are already copied into `figures/`, so do not upload only `main.tex`. Upload the whole folder or the zip file so Overleaf can resolve every `\includegraphics` path.

The report currently includes:

- methodology workflow diagram,
- CMAPSS subset complexity figure,
- GRU-XGBoost hybrid architecture diagram,
- validation baseline comparison figure,
- residual shrinkage trade-off figure,
- GRU sequence-length sensitivity figure,
- GRU-units sensitivity figure,
- official test-set comparison figure,
- official test-set metric-winner figure.

After uploading, compile at least twice in Overleaf so the Table of Contents, List of Figures, and List of Tables update correctly.
