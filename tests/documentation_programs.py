"""Compile and run the C, C++, Fortran or Rust programs of the documentation pages.

Usage: python3 tests/documentation_programs.py LANGUAGE COMMAND...

In C, C++ and Fortran every block with a main program is a program. COMMAND compiles it: `{source}`
stands for the path of its source, `{program}` for the path of the result and `{directory}` for the
empty directory of both.

In Rust the blocks of a page build on each other and form one program; a block with a `main` of its
own is another one. COMMAND builds and runs a program: `{manifest}` stands for the path of its
`Cargo.toml`. The dependencies are those that the page names, or those of
`tutorials/getting_started_rust.org` for a page without any. The crates of this repository come from
`crates/`, and Cargo refuses them when their version is not the one on the page.

A block with the header argument `:eval no` cannot run everywhere and is left out. The script fails
when a program does not compile, when it ends with an error, and when the pages have no program in
this language.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from typing import NamedTuple

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs" / "orgmode"
SUFFIX = {"c": ".c", "cpp": ".cpp", "fortran": ".f90", "rust": ".rs"}
MAIN = {
    "c": r"^int main\(",
    "cpp": r"^int main\(",
    "fortran": r"^program ",
    "rust": r"^fn main\(",
}
RUST_DEPENDENCIES = DOCS / "tutorials" / "getting_started_rust.org"


class Block(NamedTuple):
    """Code of a page, with the number of its first line."""

    line: int
    source: str


class Program(NamedTuple):
    """Source with the line numbers of the page, which the messages of a compiler repeat."""

    page: Path
    line: int
    source: str

    @property
    def place(self) -> str:
        return f"{self.page.relative_to(ROOT)}:{self.line}"


def blocks(page: Path, language: str) -> Iterator[Block]:
    """Blocks of the page in the language, without those that cannot run everywhere."""
    text = page.read_text()
    pattern = rf"^#\+begin_src {language}\b(.*)\n((?s:.*?))^#\+end_src"
    for match in re.finditer(pattern, text, re.MULTILINE):
        line = text.count("\n", 0, match.start(2)) + 1
        if ":eval no" in match[1]:
            print(f"not run: {page.relative_to(ROOT)}:{line}")
        else:
            yield Block(line, match[2])


def programs(language: str) -> Iterator[Program]:
    """Every program of the pages in the language."""
    for page in sorted(DOCS.rglob("*.org")):
        parts = []
        for block in blocks(page, language):
            if re.search(MAIN[language], block.source, re.MULTILINE):
                yield Program(page, block.line, "\n" * (block.line - 1) + block.source)
            else:
                parts.append(block)
        if parts and language == "rust":
            yield Program(page, parts[0].line, rust_program(parts))
        else:
            for block in parts:
                print(f"no main program: {page.relative_to(ROOT)}:{block.line}")


def rust_program(parts: list[Block]) -> str:
    """One `main` in which every block begins a scope inside the scope of the block before it.

    A block therefore sees the variables of the blocks above it and may repeat their imports.
    """
    lines = ["#![allow(unused)] fn main() -> Result<(), Box<dyn std::error::Error>> {"]
    for block in parts:
        lines += [""] * (block.line - 2 - len(lines))
        lines += ["{", *block.source.splitlines()]
    return "\n".join([*lines, "Ok(())" + " }" * (len(parts) + 1), ""])


def rust_manifest(page: Path) -> str:
    """`Cargo.toml` with the dependencies of the page and the crates of this repository."""
    crates = {}
    for path in ROOT.glob("crates/*/Cargo.toml"):
        crates[tomllib.loads(path.read_text())["package"]["name"]] = path.parent
    dependencies = {}
    for source in (page, RUST_DEPENDENCIES):
        for block in blocks(source, "toml"):
            dependencies |= tomllib.loads(block.source).get("dependencies", {})
        if dependencies:
            break
    lines = ["[package]", 'name = "page"', 'version = "0.0.0"', 'edition = "2024"']
    lines += ["[workspace]", "[dependencies]"]
    for name, dependency in dependencies.items():
        fields = {"version": dependency} if isinstance(dependency, str) else dict(dependency)
        if name in crates:
            fields["path"] = str(crates[name])
        table = ", ".join(f"{key} = {json.dumps(value)}" for key, value in fields.items())
        lines.append(f"{name} = {{ {table} }}")
    return "\n".join([*lines, ""])


def write(program: Program, language: str, directory: Path) -> dict[str, str]:
    """Write the files of the program and return what stands for the names in COMMAND."""
    if language == "rust":
        source = directory / "src" / "main.rs"
        source.parent.mkdir()
        manifest = directory / "Cargo.toml"
        manifest.write_text(rust_manifest(program.page))
        # The same versions as in the build of the crates.
        if (ROOT / "Cargo.lock").exists():
            shutil.copy(ROOT / "Cargo.lock", directory)
        names = {"{manifest}": manifest}
    else:
        source = (directory / "example").with_suffix(SUFFIX[language])
        names = {"{source}": source, "{program}": source.with_suffix(""), "{directory}": directory}
    source.write_text(program.source)
    return {name: str(path) for name, path in names.items()}


def main() -> int:
    if len(sys.argv) < 3 or sys.argv[1] not in SUFFIX:
        print(__doc__, file=sys.stderr)
        return 2
    language, command = sys.argv[1], sys.argv[2:]
    count = failures = 0
    for program in programs(language):
        count += 1
        with tempfile.TemporaryDirectory() as directory:
            names = write(program, language, Path(directory))
            steps = {"build": [names.get(argument, argument) for argument in command]}
            if "{program}" in names:
                steps["run"] = [names["{program}"]]
            for step, arguments in steps.items():
                code = subprocess.run(arguments, cwd=ROOT).returncode
                if code != 0:
                    print(f"FAILED ({step}, exit {code}): {program.place}")
                    failures += 1
                    break
            else:
                print(f"ok: {program.place}")
    print(f"{count} {language} programs, {failures} failed")
    return 1 if failures or not count else 0


if __name__ == "__main__":
    sys.exit(main())
