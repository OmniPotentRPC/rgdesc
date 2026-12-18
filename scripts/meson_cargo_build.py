#!/usr/bin/env python3
"""Build the rgdesc C ABI (rgdesc-capi) via cargo rustc and copy artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _should_use_locked(src_root: Path) -> bool:
    """Return True only when Cargo.lock should be enforced via --locked.

    Cargo.lock is git-ignored in rgdesc. When a Meson wrap-git subproject or
    developer checkout bumps versions (e.g. 0.1.2 -> 0.1.3), a stale generated
    Cargo.lock can remain on disk and cause `cargo rustc --locked` to fail.
    Pass --locked only when:
      1. RGDESC_CARGO_LOCKED=1 is explicitly set in the environment, or
      2. Cargo.lock exists on disk AND either:
         (a) src_root is not a git checkout (e.g. an sdist/tarball shipping
             a lockfile, even if unpacked inside a parent git repo), or
         (b) Cargo.lock is genuinely tracked by git in src_root.
    """
    locked_env = os.environ.get("RGDESC_CARGO_LOCKED")
    if locked_env == "1":
        return True
    if locked_env == "0":
        return False

    if not (src_root / "Cargo.lock").is_file():
        return False

    git = shutil.which("git")
    if git is None:
        # Without git, treat a checkout with .git as untracked and a tarball
        # without .git as an sdist shipping its own lockfile.
        return not (src_root / ".git").exists()

    in_git = subprocess.run(
        [git, "-C", str(src_root), "rev-parse", "--is-inside-work-tree"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    if in_git.returncode != 0 or in_git.stdout.strip() != "true":
        # If .git exists but git failed (e.g. safe.directory), avoid --locked
        # since we cannot confirm Cargo.lock is tracked; otherwise it is an
        # sdist/tarball shipping Cargo.lock.
        return not (src_root / ".git").exists()

    lock_tracked = subprocess.run(
        [git, "-C", str(src_root), "ls-files", "--error-unmatch", "Cargo.lock"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if lock_tracked.returncode == 0:
        return True

    # Untracked Cargo.lock inside a git checkout (standalone repo, worktree,
    # submodule, or Meson wrap-git): let cargo refresh Cargo.lock cleanly.
    if (src_root / ".git").exists():
        return False

    # Distinguish a monorepo subdirectory where Cargo.toml is tracked (so
    # Cargo.lock is intentionally untracked) from an sdist unpacked inside a
    # git-ignored subprojects/ directory of an unrelated parent git repo.
    manifest_tracked = subprocess.run(
        [git, "-C", str(src_root), "ls-files", "--error-unmatch", "Cargo.toml"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if manifest_tracked.returncode == 0:
        return False

    return True


def main(argv: list[str]) -> int:
    if len(argv) != 9:
        print(
            "usage: meson_cargo_build.py CARGO SRC_ROOT TARGET_DIR PROFILE "
            "SHARED_NAME STATIC_NAME OUT_SHARED OUT_STATIC",
            file=sys.stderr,
        )
        return 2
    (
        cargo,
        src_root,
        target_dir,
        profile,
        shared_name,
        static_name,
        out_shared,
        out_static,
    ) = argv[1:9]

    src_root_p = Path(src_root)
    native_toolchain = {
        name: os.environ.get(name, "")
        for name in (
            "CC",
            "CXX",
            "AR",
            "CFLAGS",
            "CXXFLAGS",
            "CPPFLAGS",
            "RGDESC_NATIVE_TOOLCHAIN",
        )
    }
    toolchain_key = hashlib.sha256(
        json.dumps(native_toolchain, sort_keys=True).encode()
    ).hexdigest()[:16]
    target_dir = str(Path(target_dir) / toolchain_key)

    cmd = [
        cargo,
        "rustc",
        "--manifest-path",
        str(src_root_p / "Cargo.toml"),
        "-p",
        "rgdesc-capi",
        "--lib",
        "--target-dir",
        target_dir,
    ]
    if _should_use_locked(src_root_p):
        cmd.append("--locked")
    if (src_root_p / "vendor").is_dir():
        cmd.append("--offline")
    if profile == "release":
        cmd.append("--release")

    rustc_args = ["--crate-type=cdylib", "--crate-type=staticlib"]
    if sys.platform.startswith("linux"):
        rustc_args.append(f"-Clink-arg=-Wl,-soname,{shared_name}")
    elif sys.platform == "darwin":
        rustc_args.append(f"-Clink-arg=-Wl,-install_name,@rpath/{shared_name}")
    cmd.extend(["--", *rustc_args])

    subprocess.check_call(cmd, cwd=src_root, env=os.environ.copy())

    built = Path(target_dir) / profile
    shutil.copy2(built / shared_name, out_shared)
    shutil.copy2(built / static_name, out_static)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
