# Security policy

## Supported versions

Security fixes are released on the newest `vX.Y.Z` tag of `main` and on
crates.io and PyPI. Please upgrade to the newest release before you report a
problem that `CHANGELOG.md` already lists as fixed.

## Reporting a vulnerability

Report unfixed vulnerabilities privately rather than in a public GitHub issue.
Write to the maintainer, Rohit Goswami, at `rgoswami@ieee.org` with the
affected version, tag, or commit, the steps or minimal example that reproduce
the vulnerability, the observed effect, and any proposed fix.

The maintainer answers each vulnerability report within two working days and
gives a first assessment within five working days.

## Scope

In scope are memory-safety problems that the safe Rust interface, the Python
module or the documented C interface (`include/rgdesc.h`) can reach, and
unsound `unsafe` blocks behind the DLPack exchange.

Out of scope is use of the C interface outside its contract, such as freeing a
borrowed tensor or passing a buffer length mismatch.
