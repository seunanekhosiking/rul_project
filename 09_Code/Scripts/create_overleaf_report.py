from pathlib import Path
import re
import shutil


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DRAFTS_DIR = PROJECT_ROOT / "07_Report" / "Drafts"
OVERLEAF_DIR = PROJECT_ROOT / "07_Report" / "Overleaf"
FIGURES_DIR = OVERLEAF_DIR / "figures"
APPENDICES_DIR = OVERLEAF_DIR / "appendices"

CHAPTER_FILES = [
    "Chapter_1_Introduction_Draft.md",
    "Chapter_2_Literature_Review_Draft.md",
    "Chapter_3_Methodology_Draft.md",
    "Chapter_4_Implementation_Draft.md",
    "Chapter_5_Results_Draft.md",
    "Chapter_6_Discussion_Draft.md",
    "Chapter_7_Conclusion_Future_Work_Draft.md",
]

APPENDIX_FILES = [
    "Appendices_Draft.md",
]


def cite_command(start: int, end: int | None = None) -> str:
    if end is None:
        return "\\cite{" + f"ref{start}" + "}"
    keys = ",".join(f"ref{i}" for i in range(start, end + 1))
    return "\\cite{" + keys + "}"


def convert_citations(text: str) -> str:
    text = re.sub(r"\[R(\d+)\]-\[R(\d+)\]", lambda m: cite_command(int(m.group(1)), int(m.group(2))), text)
    text = re.sub(r"\[(\d+)\]-\[(\d+)\]", lambda m: cite_command(int(m.group(1)), int(m.group(2))), text)
    text = re.sub(r"\[R(\d+)\]", lambda m: cite_command(int(m.group(1))), text)
    text = re.sub(r"\[(\d+)\]", lambda m: cite_command(int(m.group(1))), text)
    return text


def escape_latex(text: str) -> str:
    placeholders: dict[str, str] = {}

    def hold(value: str) -> str:
        key = f"@@PLACEHOLDER{len(placeholders)}@@"
        placeholders[key] = value
        return key

    text = convert_citations(text)
    text = re.sub(r"\\cite\{[^}]+\}", lambda m: hold(m.group(0)), text)
    text = re.sub(r"`([^`]+)`", lambda m: hold("\\texttt{" + escape_latex(m.group(1)) + "}"), text)

    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    escaped = "".join(replacements.get(char, char) for char in text)
    escaped = re.sub(r"\*\*(.*?)\*\*", r"\\textbf{\1}", escaped)

    for key, value in placeholders.items():
        escaped = escaped.replace(key, value)
    return escaped


def table_to_latex(rows: list[str], caption: str) -> str:
    parsed = []
    for row in rows:
        cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            continue
        parsed.append(cells)
    if not parsed:
        return ""

    ncols = max(len(row) for row in parsed)
    colspec = "p{" + str(round(0.92 / ncols, 3)) + "\\textwidth}" 
    colspec = "|" + "|".join([colspec] * ncols) + "|"

    lines = [
        "\\begin{center}",
        "\\singlespacing",
        "\\small",
        f"\\begin{{longtable}}{{{colspec}}}",
        f"\\caption{{{escape_latex(caption)}}}\\\\",
        "\\hline",
    ]
    for idx, row in enumerate(parsed):
        padded = row + [""] * (ncols - len(row))
        cells = [escape_latex(cell) for cell in padded]
        lines.append(" & ".join(cells) + r" \\")
        lines.append("\\hline")
        if idx == 0:
            lines.append("\\endfirsthead")
            lines.append("\\hline")
            lines.append(" & ".join(cells) + r" \\")
            lines.append("\\hline")
            lines.append("\\endhead")
    lines.extend(["\\end{longtable}", "\\normalsize", "\\onehalfspacing", "\\end{center}"])
    return "\n".join(lines)


def flush_list(lines: list[str], list_type: str | None) -> None:
    if list_type == "itemize":
        lines.append("\\end{itemize}")
    elif list_type == "enumerate":
        lines.append("\\end{enumerate}")


def markdown_to_latex(markdown: str, initial_heading: str = "Report Table") -> str:
    output: list[str] = []
    table_rows: list[str] = []
    in_code = False
    list_type: str | None = None
    current_heading = initial_heading
    table_caption_counts: dict[str, int] = {}

    def flush_table() -> None:
        nonlocal table_rows
        if table_rows:
            table_caption_counts[current_heading] = table_caption_counts.get(current_heading, 0) + 1
            caption = f"Summary for {current_heading}"
            if table_caption_counts[current_heading] > 1:
                caption = f"{caption} ({table_caption_counts[current_heading]})"
            output.append(table_to_latex(table_rows, caption))
            table_rows = []

    for raw_line in markdown.splitlines():
        line = raw_line.rstrip()

        if line.startswith("```"):
            flush_table()
            flush_list(output, list_type)
            list_type = None
            output.append("\\begin{verbatim}" if not in_code else "\\end{verbatim}")
            in_code = not in_code
            continue

        if in_code:
            output.append(line)
            continue

        if line.startswith("|") and line.endswith("|"):
            table_rows.append(line)
            continue
        flush_table()

        if not line.strip():
            flush_list(output, list_type)
            list_type = None
            output.append("")
            continue

        image = re.match(r"!\[(.*?)\]\((.*?)\)", line)
        if image:
            flush_list(output, list_type)
            list_type = None
            caption = escape_latex(image.group(1))
            image_name = Path(image.group(2)).name
            output.extend(
                [
                    "\\begin{figure}[htbp]",
                    "\\centering",
                    f"\\includegraphics[width=0.85\\textwidth]{{figures/{image_name}}}",
                    f"\\caption{{{caption}}}",
                    "\\end{figure}",
                ]
            )
            continue

        if line.startswith("# "):
            flush_list(output, list_type)
            list_type = None
            title = line[2:].strip()
            current_heading = title
            if title.lower().startswith("chapter "):
                title = re.sub(r"^Chapter\s+\d+:\s*", "", title)
                output.append(f"\\chapter{{{escape_latex(title)}}}")
            elif title.lower().startswith("appendix "):
                title = re.sub(r"^Appendix\s+[A-Z]:\s*", "", title)
                output.append(f"\\chapter{{{escape_latex(title)}}}")
            else:
                output.append(f"\\chapter*{{{escape_latex(title)}}}")
            continue

        if line.startswith("## "):
            flush_list(output, list_type)
            list_type = None
            current_heading = line[3:].strip()
            output.append(f"\\section{{{escape_latex(current_heading)}}}")
            continue

        if line.startswith("### "):
            flush_list(output, list_type)
            list_type = None
            current_heading = line[4:].strip()
            output.append(f"\\subsection{{{escape_latex(current_heading)}}}")
            continue

        ordered = re.match(r"^\d+\.\s+(.*)", line)
        bullet = re.match(r"^-\s+(.*)", line)
        if ordered:
            if list_type != "enumerate":
                flush_list(output, list_type)
                output.append("\\begin{enumerate}")
                list_type = "enumerate"
            output.append("\\item " + escape_latex(ordered.group(1)))
            continue
        if bullet:
            if list_type != "itemize":
                flush_list(output, list_type)
                output.append("\\begin{itemize}")
                list_type = "itemize"
            output.append("\\item " + escape_latex(bullet.group(1)))
            continue

        flush_list(output, list_type)
        list_type = None
        output.append(escape_latex(line))

    flush_table()
    flush_list(output, list_type)
    return "\n".join(output).strip() + "\n"


def references_to_latex() -> str:
    text = (DRAFTS_DIR / "References_Draft.md").read_text(encoding="utf-8")
    items = []
    for line in text.splitlines():
        match = re.match(r"^\[R(\d+)\]\s+(.*)", line)
        if match:
            items.append((match.group(1), match.group(2)))

    lines = ["\\begin{thebibliography}{99}"]
    for number, body in items:
        body = re.sub(r"\*\*(.*?)\*\*", r"\1", body)
        body = body.replace("*", "")
        lines.append(f"\\bibitem{{ref{number}}} {escape_latex(body)}")
    lines.append("\\end{thebibliography}")
    return "\n\n".join(lines) + "\n"


def write_main_tex() -> None:
    main = r"""\documentclass[12pt,a4paper]{report}

\usepackage[left=1.25in,right=1in,top=1in,bottom=1in]{geometry}
\usepackage{newtxtext}
\usepackage{newtxmath}
\usepackage{graphicx}
\usepackage{float}
\usepackage{longtable}
\usepackage{array}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{setspace}
\usepackage{titlesec}
\usepackage{url}
\usepackage{caption}
\usepackage{enumitem}
\usepackage{microtype}
\usepackage{ragged2e}
\usepackage{indentfirst}
\usepackage[nottoc]{tocbibind}

\onehalfspacing
\raggedbottom
\AtBeginDocument{\justifying}
\setlength{\parindent}{1.25cm}
\setlength{\parskip}{0pt}
\setcounter{secnumdepth}{3}
\setcounter{tocdepth}{2}
\setlist{itemsep=1pt, topsep=2pt}
\captionsetup{font=small,labelfont=bf,justification=centering}
\titleformat{\chapter}[display]
  {\normalfont\bfseries\centering}
  {\chaptertitlename\ \thechapter}
  {0.5em}
  {\Large}
\titlespacing*{\chapter}{0pt}{-8pt}{18pt}
\titlespacing*{\section}{0pt}{10pt}{6pt}
\titlespacing*{\subsection}{0pt}{8pt}{4pt}
\hypersetup{
    colorlinks=true,
    linkcolor=black,
    citecolor=black,
    urlcolor=blue
}

\begin{document}

\begin{titlepage}
\centering
{\Large University of South Africa\par}
\vspace{1.5cm}
{\Huge\bfseries A Novel Hybrid GRU-XGBoost Model for Remaining Useful Life Prediction on the NASA CMAPSS Turbofan Dataset with Parameter Sensitivity Analysis\par}
\vspace{1.5cm}
{\Large Khosi Mafanya\par}
{\large Student Number: 19132379\par}
\vspace{1cm}
{\large Supervisor: Prof. M. Sumbwanyambe\par}
{\large Department of Electrical and Smart Systems Engineering\par}
\vfill
{\large July 2026\par}
\end{titlepage}

\pagenumbering{roman}
\input{front_matter}
\tableofcontents
\listoffigures
\listoftables
\clearpage

\pagenumbering{arabic}
\input{chapters/chapter1}
\input{chapters/chapter2}
\input{chapters/chapter3}
\input{chapters/chapter4}
\input{chapters/chapter5}
\input{chapters/chapter6}
\input{chapters/chapter7}
\appendix
\input{appendices/appendix_a}
\input{references}

\end{document}
"""
    (OVERLEAF_DIR / "main.tex").write_text(main, encoding="utf-8")


def write_front_matter() -> None:
    source = (DRAFTS_DIR / "Front_Matter_Draft.md").read_text(encoding="utf-8")
    declaration = re.search(r"## Declaration\n\n(.*?)\n\n## Abstract", source, re.S).group(1)
    abstract = re.search(r"## Abstract\n\n(.*?)\n\n## Acknowledgements", source, re.S).group(1)
    acknowledgements = re.search(r"## Acknowledgements\n\n(.*?)\n\n## List of Abbreviations", source, re.S).group(1)
    abbreviations = re.search(r"## List of Abbreviations\n\n(.*?)\n\n## Table of Contents", source, re.S).group(1)
    text = (
        "\\chapter*{Declaration}\n"
        + markdown_to_latex(declaration, "Declaration")
        + "\n\\chapter*{Abstract}\n"
        + markdown_to_latex(abstract, "Abstract")
        + "\n\\chapter*{Acknowledgements}\n"
        + markdown_to_latex(acknowledgements, "Acknowledgements")
        + "\n\\chapter*{List of Abbreviations}\n"
        + markdown_to_latex(abbreviations, "List of Abbreviations")
    )
    (OVERLEAF_DIR / "front_matter.tex").write_text(text, encoding="utf-8")


def main() -> None:
    (OVERLEAF_DIR / "chapters").mkdir(parents=True, exist_ok=True)
    APPENDICES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    write_main_tex()
    write_front_matter()

    for idx, filename in enumerate(CHAPTER_FILES, start=1):
        markdown = (DRAFTS_DIR / filename).read_text(encoding="utf-8")
        latex = markdown_to_latex(markdown)
        (OVERLEAF_DIR / "chapters" / f"chapter{idx}.tex").write_text(latex, encoding="utf-8")

    for idx, filename in enumerate(APPENDIX_FILES, start=1):
        markdown = (DRAFTS_DIR / filename).read_text(encoding="utf-8")
        latex = markdown_to_latex(markdown)
        (APPENDICES_DIR / f"appendix_{chr(96 + idx)}.tex").write_text(latex, encoding="utf-8")

    (OVERLEAF_DIR / "references.tex").write_text(references_to_latex(), encoding="utf-8")

    for figure in (PROJECT_ROOT / "06_Results" / "Figures").glob("*.png"):
        if figure.exists():
            shutil.copy2(figure, FIGURES_DIR / figure.name)

    print(f"Wrote Overleaf project to {OVERLEAF_DIR}")
    print(f"Open {OVERLEAF_DIR / 'main.tex'} in Overleaf.")


if __name__ == "__main__":
    main()
