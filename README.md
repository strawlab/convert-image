# convert-image - conversion functions to convert between image formats

[![Documentation](https://docs.rs/convert-image/badge.svg)](https://docs.rs/convert-image/)
[![Crates.io](https://img.shields.io/crates/v/convert-image.svg)](https://crates.io/crates/convert-image)

This crate converts between pixel formats defined by
[machine-vision-formats](https://crates.io/crates/machine-vision-formats).
It also supports conversion to and from the `image` crate's `DynamicImage`
and encoding frames as PNG or JPEG.

## Releases

Releases are made by [release-plz](https://release-plz.dev/). After CI passes
on `main`, release-plz prepares or updates a pull request with the next version
and its `CHANGELOG.md` entry. Once that pull request is merged and CI passes
on the merged commit, release-plz publishes the crate to crates.io and tags
the release.

The version and the changelog are computed from the commit messages, so these
must follow [Conventional Commits](https://www.conventionalcommits.org/):
`feat:` for a new feature, `fix:` for a bug fix, `perf:` for a speedup,
`deprecated:` for a deprecation, `changed:` for another change to what the
crate does or requires and `docs:` for documentation, with `!` after the type
(`feat!:`) for a breaking change. Commits that do not change the published
crate (`ci:`, `test:`, `chore:`, `style:`, `build:`) are left out of the
changelog.
