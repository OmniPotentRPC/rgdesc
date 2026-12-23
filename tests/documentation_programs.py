"""Compile and run the C, C++ or Fortran programs of the documentation pages.

Usage: python3 tests/documentation_programs.py LANGUAGE COMMAND...

COMMAND compiles one program: `{source}` stands for the path of its source, `{program}` for the path
of the result and `{directory}` for the empty directory of both. The script fails when a program
does not compile, when it ends with an error, and when the pages have no program in this language.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs" / "orgmode"
SUFFIX = {"c": ".c", "cpp": ".cpp", "fortran": ".f90"}
MAIN = {
    "c": r"^int main\(",
    "cpp": r"^int main\(",
    "fortran": r"^program ",
}


def programs(language: str) -> list[tuple[str, str]]:
    """Place and source of every whole program in the language."""
    block = re.compile(rf"^#\+begin_src {language}\n((?s:.*?))^#\+end_src", re.MULTILINE)
    found = []
    for page in sorted(DOCS.rglob("*.org")):
        text = page.read_text()
        for match in block.finditer(text):
            lines_before = text.count("\n", 0, match.start(1))
            place = f"{page.relative_to(ROOT)}:{lines_before + 1}"
            if re.search(MAIN[language], match[1], re.MULTILINE):
                # The empty lines give the messages of a compiler the line numbers of the page.
                found.append((place, "\n" * lines_before + match[1]))
            else:
                print(f"no main program: {place}")
    return found


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] not in SUFFIX:
        print(__doc__, file=sys.stderr)
        return 2
    language, command = sys.argv[1], sys.argv[2:]
    found = programs(language)
    failures = 0
    for place, source in found:
        with tempfile.TemporaryDirectory() as directory:
            paths = {
                "{source}": str(Path(directory, "example" + SUFFIX[language])),
                "{program}": str(Path(directory, "example")),
                "{directory}": directory,
            }
            Path(paths["{source}"]).write_text(source)
            compiler = [paths.get(argument, argument) for argument in command]
            for step, arguments in (("compile", compiler), ("run", [paths["{program}"]])):
                code = subprocess.run(arguments, cwd=ROOT).returncode
                if code != 0:
                    print(f"FAILED ({step}, exit {code}): {place}")
                    failures += 1
                    break
            else:
                print(f"ok: {place}")
    print(f"{len(found)} {language} programs, {failures} failed")
    return 1 if failures or not found else 0


if __name__ == "__main__":
    sys.exit(main())
