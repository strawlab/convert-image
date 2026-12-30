# Planned breaking changes

API changes we want but which break semver, collected for a future 0.2
release. Non-breaking improvements do not belong here. Raising the minimum
supported Rust version is not considered breaking.

Each entry says what changes and why.

## Errors

- **Mark `Error` `#[non_exhaustive]`.** Without it, any new variant is a
  breaking change. This is why 0.1.5 reuses existing variants for the cases
  below.
- **A variant for a size which the pixel format cannot represent**, e.g.
  `UnsupportedSize { fmt: PixFmt, width: u32, height: u32 }`. Since 0.1.5,
  two such cases return `InvalidAllocatedBufferSize` ("invalid allocated
  buffer size"), although nothing is wrong with a buffer:
  - a YUV422 source of odd width (`yuv422_into_rgb` and `into_yuv444`). A
    UYVY group describes two pixels.
  - an NV12 destination of odd width or height (`encode_into_nv12_inner`).
    An interleaved chroma pair covers a block of 2x2 pixels.

  Version 0.1.4 accepted both. The places are marked `TODO(0.2)` in
  `src/lib.rs`.
- **A variant for a source and a destination of different width or height**
  (`convert_into` and the functions it calls), e.g. `SizeMismatch`. This also
  returns `InvalidAllocatedBufferSize`.
- **A variant for a pixel format which machine-vision-formats does not know**
  (an implementation of `PixelFormat` outside that crate). Since 0.1.5 this
  is `Error::Io` with `std::io::ErrorKind::InvalidInput`, although no
  input or output is involved.
