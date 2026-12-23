"""The C header, the library behind it and the Fortran module declare the same interface.

All three are written by hand, and no compiler sees two of them together. An argument that
differs between them is found only by a program that calls the function and gets wrong numbers.
The comparison uses the types of Rust as the common notation.
"""

from __future__ import annotations

from pathlib import Path
import re

import pytest

ROOT = Path(__file__).parents[2]
C_TYPES = {
    "char": "c_char",
    "double": "f64",
    "int": "c_int",
    "rgdesc_cell_kind_t": "u32",
    "size_t": "usize",
    "uint8_t": "u8",
    "uint32_t": "u32",
    "uint64_t": "u64",
    "void": "()",
}
FORTRAN_TYPES = {
    "c_char": "character(kind=c_char)",
    "c_int": "integer(c_int)",
    "f64": "real(c_double)",
    "rgdesc_status_t": "integer(c_int)",
    "u8": "integer(c_int8_t)",
    "usize": "integer(c_size_t)",
}

# Name of the function, its arguments with their types, and the type of its result.
Functions = dict[str, tuple[list[tuple[str, str]], str]]


def read(*names: str) -> str:
    return "\n".join((ROOT / name).read_text() for name in names)


def c_declaration(text: str) -> tuple[str, str]:
    """Name and type of `const double *positions` or `uint8_t periodic[3]`, or of a bare type."""
    const, base, stars, name, length = re.fullmatch(
        r"(const )?(?:struct )?(\w+) ?(\**)(\w*)(?:\[(\d+)\])?", " ".join(text.split())
    ).groups()
    kind = C_TYPES.get(base, base)
    for depth in range(len(stars)):
        kind = f"*{'const' if const and depth == 0 else 'mut'} {kind}"
    return name, f"[{kind}; {length}]" if length else kind


def header() -> str:
    text = re.sub(r"/\*.*?\*/", "", read("include/rgdesc_version.h", "include/rgdesc.h"), flags=re.S)
    return re.sub(r"^static inline .*?^}\n", "", text, flags=re.S | re.M)


def c_functions() -> Functions:
    functions: Functions = {}
    for result, name, arguments in re.findall(
        r"^([a-z][\w ]*?[ *]+)(rgdesc_\w+)\(([^)]*)\);", header(), re.M
    ):
        pairs = [] if arguments == "void" else [c_declaration(a) for a in arguments.split(",")]
        # An array argument is a pointer to its first element.
        pairs = [(n, re.sub(r"^\[(.+); \d+\]$", r"*mut \1", kind)) for n, kind in pairs]
        functions[name] = pairs, c_declaration(result)[1]
    return functions


def rust_functions() -> Functions:
    source = read("crates/rgdesc-capi/src/lib.rs", "crates/rgdesc-capi/src/sparse.rs")
    functions: Functions = {}
    for name, arguments, result in re.findall(
        r"^#\[unsafe\(no_mangle\)\]\npub (?:unsafe )?extern \"C\" fn (\w+)\((.*?)\)(?: -> ([^{]+))? \{",
        source,
        re.S | re.M,
    ):
        pairs = [tuple(a.strip().split(": ")) for a in arguments.split(",") if a.strip()]
        functions[name] = pairs, result or "()"
    return functions


def fortran_functions() -> dict[str, tuple[list[str], dict[str, str]]]:
    """Names of the arguments in their order, and the declaration of each name."""
    source = re.sub(r"!.*", "", read("fortran/src/rgdesc_ffi.f90"))
    source = re.sub(r"&\s*\n\s*", "", source)
    functions = {}
    for kind, name, arguments, symbol, body in re.findall(
        r"^ *(function|subroutine) (\w+)\((.*?)\) *bind\(c, name=\"(\w+)\"\)\n(.*?)^ *end \1 \2$",
        source,
        re.S | re.M,
    ):
        assert name == symbol
        declared = {}
        for attributes, names in re.findall(r"^ *(\S.*?) :: (.+)$", body, re.M):
            if attributes != "import":
                declared |= {re.sub(r"\(.*\)", "", n).strip(): attributes for n in names.split(",")}
        assert (name in declared) == (kind == "function"), name
        functions[name] = [a.strip() for a in arguments.split(",") if a.strip()], declared
    return functions


def fortran_arguments(kind: str) -> set[str]:
    """Declarations of a Fortran argument that takes the C argument."""
    pointer = re.fullmatch(r"\*(const|mut) (.+)", kind)
    if not pointer:
        return {f"{FORTRAN_TYPES[kind]}, value"}
    target = pointer[2]
    declared = "type(c_ptr)" if target.startswith("*") else FORTRAN_TYPES.get(target, f"type({target})")
    return {"type(c_ptr), value", f"{declared}, intent({'in' if pointer[1] == 'const' else 'out'})"}


def test_the_library_exports_the_functions_of_the_header() -> None:
    declared, exported = c_functions(), rust_functions()
    assert len(declared) >= 45
    assert sorted(declared) == sorted(exported)
    for name in declared:
        assert declared[name] == exported[name], name


def test_fortran_declares_the_functions_of_the_header() -> None:
    declared, interfaces = c_functions(), fortran_functions()
    assert sorted(declared) == sorted(interfaces)
    for name, (arguments, result) in declared.items():
        names, types = interfaces[name]
        assert names == [argument for argument, _ in arguments], name
        for argument, kind in arguments:
            assert types[argument] in fortran_arguments(kind), f"{name}: {argument}"
        if result != "()":
            pointer = result.startswith("*")
            expected = "type(c_ptr)" if pointer else FORTRAN_TYPES.get(result, f"type({result})")
            assert types[name] == expected, name


def test_cpp_wraps_the_functions_of_the_header() -> None:
    called = set(re.findall(r"\brgdesc_\w+", read("include/rgdesc.hpp")))
    # Its arguments and its result are plain numbers.
    assert c_functions().keys() - called == {"rgdesc_oas_sample_count"}


def test_the_structs_have_the_same_fields() -> None:
    library = {
        name: re.findall(r"^    pub (\w+): (.+),$", body, re.M)
        for name, body in re.findall(
            r"^#\[repr\(C\)\]\n(?:#\[derive[^\]]*\]\n)?pub struct (\w+) \{\n(.*?)^\}",
            read("crates/rgdesc-capi/src/lib.rs", "crates/rgdesc-capi/src/sparse.rs"),
            re.S | re.M,
        )
    }
    declared = {
        name: [c_declaration(field) for field in body.split(";") if field.strip()]
        for name, body in re.findall(r"^typedef struct (\w+) \{(.*?)^\} \1;", header(), re.S | re.M)
    }
    # The struct of DLPack comes from its own header.
    library.pop("DLManagedTensor")
    assert len(declared) >= 9
    assert declared == library


@pytest.mark.parametrize(
    ("name", "pattern"),
    [
        ("crates/rgdesc-capi/src/lib.rs", r"^(?:pub const |    )(RGDESC_\w+)(?:: u32)? = (-?\d+)[;,]$"),
        ("fortran/src/rgdesc_ffi.f90", r"parameter :: (RGDESC_\w+) = (-?\d+)_c_int(?:32_t)?$"),
    ],
    ids=["library", "Fortran"],
)
def test_the_constants_have_the_same_values(name: str, pattern: str) -> None:
    declared = dict(re.findall(r"^#define (RGDESC_ABI_\w+) (\d+)u$", header(), re.M))
    for body in re.findall(r"^typedef enum \w+ \{(.*?)^\}", header(), re.S | re.M):
        declared |= dict(re.findall(r"^\s*(RGDESC_\w+) = (-?\d+)", body, re.M))
    assert len(declared) >= 27
    assert dict(re.findall(pattern, read(name), re.M)) == declared
