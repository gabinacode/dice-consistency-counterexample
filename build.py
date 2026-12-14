"""Run python3 build.py to recreate the manuscript, arXiv package and metadata."""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
ARCHIVE = OUTPUT / "arxiv" / "bruniaux-dice-source.zip"
PDF = OUTPUT / "pdf" / "bruniaux-dice.pdf"


def metadata(source, pages):
    def field(name):
        return source.split("\\newcommand{\\" + name + "}{", 1)[1].split("}", 1)[0]

    abstract = source.split(r"\textbf{Abstract.}", 1)[1].split(r"\end{list}", 1)[0]
    abstract = " ".join(abstract.split())
    if not abstract.isascii() or len(abstract) > 1920:
        raise ValueError("Check the arXiv abstract length and character set.")
    return f"""Title
{field("papertitle")}

Authors
{field("authorname")}

Suggested primary category
cs.LG (Machine Learning)

Abstract
{abstract}

Comments
{pages} pages, 1 figure, 1 table. Examines the logistic consistency bounds in arXiv:2407.13746 (NeurIPS 2024 version) and arXiv:2605.28767v1. Includes a Python script for exact arithmetic checks.
"""


def main():
    tmp = ROOT / "tmp" / "pdfs"
    for folder in (tmp, ARCHIVE.parent, PDF.parent):
        folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp) as path:
        work = Path(path)
        bundle = work / ARCHIVE.name
        with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as z:
            for name in ("main.tex", "anc/verify.py"):
                z.write(ROOT / name, name)
        with ZipFile(bundle) as z:
            z.extractall(work)
        subprocess.run([sys.executable, "anc/verify.py"], cwd=work, check=True)
        cmd = ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
               "-halt-on-error", "main.tex"]
        for _ in range(3):
            job = subprocess.run(cmd, cwd=work, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT)
            if job.returncode:
                raise RuntimeError(job.stdout.decode(errors="replace")[-2000:])
        log = (work / "main.log").read_text(errors="replace")
        for line in log.splitlines():
            if re.search(r"Overfull |undefined references|LaTeX Warning:|multiply defined", line):
                raise RuntimeError(line)
        pages = re.search(r"Output written on main.pdf \((\d+) page", log).group(1)
        fields = metadata((work / "main.tex").read_text(), pages)
        (ARCHIVE.parent / "metadata.txt").write_text(fields, encoding="ascii")
        shutil.copyfile(work / "main.pdf", PDF)
        shutil.copyfile(bundle, ARCHIVE)
        print(f"Compiled {pages} pages from the extracted archive with pdfLaTeX.")


if __name__ == "__main__":
    main()
