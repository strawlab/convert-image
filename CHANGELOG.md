# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.5](https://github.com/strawlab/convert-image/compare/v0.1.4...v0.1.5) - 2026-12-30

### Changed
- use the 2024 edition and require Rust 1.88 and image 0.25.10

### Dependencies
- *(deps)* bump itertools from 0.14 to 0.16

### Documentation
- link to the machine-vision-formats crate from the README
- describe panic conditions for pixel format reinterpretation
- list the breaking changes planned for 0.2

### Fixed
- require a caller-provided buffer when encoding NV12 and validate its layout
- keep the last row of a color image ending at its last pixel for NV12
- exclude trailing buffer bytes from PNG, JPEG and image output
- reject incomplete YUV422 pixel pairs before conversion
- require even width and height when encoding NV12
- check packed image and NV12 plane sizes before allocation and indexing
- return a resolution error for empty Bayer images
- preserve YUV422 samples when expanding to YUV444
- return errors for invalid external image layouts
