from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DRAFTS_DIR = PROJECT_ROOT / "07_Report" / "Drafts"
OUTPUT_PATH = DRAFTS_DIR / "Final_Report_Compiled_Draft.md"

CHAPTER_FILES = [
    "Front_Matter_Draft.md",
    "Chapter_1_Introduction_Draft.md",
    "Chapter_2_Literature_Review_Draft.md",
    "Chapter_3_Methodology_Draft.md",
    "Chapter_4_Implementation_Draft.md",
    "Chapter_5_Results_Draft.md",
    "Chapter_6_Discussion_Draft.md",
    "Chapter_7_Conclusion_Future_Work_Draft.md",
]


def convert_reference_markers(text: str) -> str:
    """Convert working markers like [R12] to final numeric markers like [12]."""
    text = re.sub(r"\[R(\d+)\]", r"[\1]", text)
    text = re.sub(r"\[R(\d+)\]-\[R(\d+)\]", r"[\1]-[\2]", text)
    return text


def final_references() -> str:
    source = DRAFTS_DIR / "References_Draft.md"
    text = source.read_text(encoding="utf-8")
    lines = []
    capture = False
    for line in text.splitlines():
        if line.startswith("## Core PHM"):
            capture = True
        if line.startswith("## Notes for Final Editing"):
            break
        if capture:
            line = re.sub(r"^\[R(\d+)\]", r"[\1]", line)
            lines.append(line)
    return "# References\n\n" + "\n".join(lines).strip() + "\n"


def main() -> None:
    parts = []
    for filename in CHAPTER_FILES:
        path = DRAFTS_DIR / filename
        if not path.exists():
            raise FileNotFoundError(path)
        parts.append(convert_reference_markers(path.read_text(encoding="utf-8").strip()))

    parts.append(final_references())

    report = "\n\n---\n\n".join(parts).strip() + "\n"

    figure_note = """

<!--
Figure insertion note:
When converting to Word/PDF, insert these image files where they are referenced in Chapter 5:
- 06_Results/Figures/sensitivity_gru_sequence_length_FD001.png
- 06_Results/Figures/sensitivity_gru_units_FD001.png
-->
"""
    report += figure_note
    OUTPUT_PATH.write_text(report, encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

