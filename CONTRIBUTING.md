# Contributing to rgdesc

Bug reports, fixes and pages for the manual are welcome.
Report a security problem as [SECURITY.md](SECURITY.md) describes, not in a public issue.

## Check a change

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

## Send a change

The [guide that all sister projects share](https://github.com/stackhands/.github/blob/main/CONTRIBUTING.md) describes branches, commit messages, changelog fragments and the checks of a pull request.

The [release guide](https://github.com/stackhands/.github/blob/main/RELEASING.md) describes how a new version comes out.
