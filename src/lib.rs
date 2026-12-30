//! Conversion functions to convert between image formats.
//!
//! This crate contains a number of functions and helper types allow converting
//! to and from types specified in the [machine_vision_formats] crate, such as
//! the trait [machine_vision_formats::ImageData].
//!
//! Decoding packed YUV422 (UYVY) requires an even width. Conversion to
//! YUV444 preserves both luma samples and shares the pair's U and V values.
//!
//! # NV12
//!
//! [machine_vision_formats] deprecates planar NV12. Conversion to Mono8 reads
//! only the luma plane, using the source stride. It does not need chroma.
//!
//! To encode NV12, use [convert_into] with even dimensions and a caller-provided
//! buffer containing `height` luma rows followed by `height / 2` interleaved
//! UV rows, all at the destination stride. [convert_ref] and [convert_owned]
//! can pass through an existing NV12 image but cannot allocate a new one.

// TODO: Add support for Reversible Color Transform (RCT) YUV types

use bayer as wang_debayer;
use machine_vision_formats as formats;

use formats::{
    ImageBufferMutRef, ImageData, OwnedImageStride, PixFmt, PixelFormat,
    cow::CowImage,
    image_ref::{ImageRef, ImageRefMut},
    iter::{HasRowChunksExact, HasRowChunksExactMut},
    owned::OImage,
    pixel_format::{Mono8, RGB8},
};

type Result<T> = std::result::Result<T, Error>;

/// Possible errors
#[derive(thiserror::Error, Debug)]
pub enum Error {
    #[error("unimplemented pixel_format: {0:?}")]
    UnimplementedPixelFormat(PixFmt),
    #[error("unimplemented ROI width conversion")]
    UnimplementedRoiWidthConversion,
    #[error("ROI size exceeds original image")]
    RoiExceedsOriginal,
    /// The size of an image does not fit the conversion.
    ///
    /// Besides a destination which is too small, or whose width or height
    /// differs from that of the source, this is returned for a size which the
    /// pixel format cannot represent: an odd width of a YUV422 source, and an
    /// odd width or height of an NV12 destination. Version 0.2 is planned to
    /// have separate errors for these (see `docs/planned-breaking-changes.md`
    /// in the repository).
    #[error("invalid allocated buffer size")]
    InvalidAllocatedBufferSize,
    #[error("invalid allocated buffer stride")]
    InvalidAllocatedBufferStride,
    #[error("{0}")]
    Bayer(#[from] wang_debayer::BayerError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Image(#[from] image::ImageError),
    #[error("unimplemented conversion {0} -> {1}")]
    UnimplementedConversion(PixFmt, PixFmt),
}

#[inline]
fn packed_stride(width: u32, fmt: PixFmt) -> Result<usize> {
    // The bit count may exceed usize even when the byte count fits.
    usize::try_from(u64::from(width) * u64::from(fmt.bits_per_pixel()) / 8)
        .map_err(|_| Error::InvalidAllocatedBufferStride)
}

fn allocate_packed<F: PixelFormat>(width: u32, height: u32) -> Result<OImage<F>> {
    let fmt = pixel_format::<F>()?;
    let stride = packed_stride(width, fmt)?;
    // OImage checks both the total length and the maximum slice size.
    OImage::zeros(width, height, stride).ok_or(Error::InvalidAllocatedBufferSize)
}

#[allow(non_camel_case_types)]
#[allow(non_snake_case)]
#[derive(PartialEq, Eq, Debug)]
struct RGB888 {
    R: u8,
    G: u8,
    B: u8,
}

#[cfg(test)]
impl RGB888 {
    fn max_channel_distance(&self, other: &RGB888) -> i32 {
        let dr = (self.R as i32 - other.R as i32).abs();
        let dg = (self.G as i32 - other.G as i32).abs();
        let db = (self.B as i32 - other.B as i32).abs();

        let m1 = if dr > dg { dr } else { dg };

        if m1 > db { m1 } else { db }
    }

    fn distance(&self, other: &RGB888) -> i32 {
        let dr = (self.R as i32 - other.R as i32).abs();
        let dg = (self.G as i32 - other.G as i32).abs();
        let db = (self.B as i32 - other.B as i32).abs();
        dr + dg + db
    }
}

#[allow(non_camel_case_types)]
#[allow(non_snake_case)]
#[derive(PartialEq, Eq, Debug)]
struct YUV444 {
    Y: u8,
    U: u8,
    V: u8,
}

#[test]
fn test_f32_to_u8() {
    // Validate some conversion assumptions.
    assert_eq!(-1.0f32 as u8, 0u8);
    assert_eq!(-2.0f32 as u8, 0u8);
    assert_eq!(-100.0f32 as u8, 0u8);
    assert_eq!(255.0f32 as u8, 255u8);
    assert_eq!(255.1f32 as u8, 255u8);
    assert_eq!(255.8f32 as u8, 255u8);
    assert_eq!(5000.0f32 as u8, 255u8);
}

#[allow(non_snake_case)]
fn YUV444_bt601_toRGB(Y: u8, U: u8, V: u8) -> RGB888 {
    // See https://en.wikipedia.org/wiki/YCbCr
    let Y = Y as f32;
    let U = U as f32 - 128.0;
    let V = V as f32 - 128.0;

    let R = 1.0 * Y + 1.402 * V;
    let G = 1.0 * Y + -0.344136 * U + -0.714136 * V;
    let B = 1.0 * Y + 1.772 * U;

    RGB888 {
        R: R as u8,
        G: G as u8,
        B: B as u8,
    }
}

#[allow(non_snake_case)]
#[inline]
fn RGB888toYUV444_bt601_full_swing(R: u8, G: u8, B: u8) -> YUV444 {
    // See http://en.wikipedia.org/wiki/YUV and
    // https://en.wikipedia.org/wiki/YCbCr. Should we consider converting to f32
    // representation as in YUV444_bt601_toRGB above?
    let Y = RGB888toY4_bt601_full_swing(R, G, B);
    let R = R as i32;
    let G = G as i32;
    let B = B as i32;
    let U = ((-43 * R - 84 * G + 127 * B + 128) >> 8) + 128;
    let V = ((127 * R - 106 * G - 21 * B + 128) >> 8) + 128;
    YUV444 {
        Y,
        U: U as u8,
        V: V as u8,
    }
}

#[allow(non_snake_case)]
#[inline]
fn RGB888toY4_bt601_full_swing(R: u8, G: u8, B: u8) -> u8 {
    // See http://en.wikipedia.org/wiki/YUV and
    // https://en.wikipedia.org/wiki/YCbCr. Should we consider converting to f32
    // representation as in YUV444_bt601_toRGB above?
    let R = R as i32;
    let G = G as i32;
    let B = B as i32;
    let Y = (77 * R + 150 * G + 29 * B + 128) >> 8;
    Y as u8
}

/// Convert an input [image::DynamicImage] to an RGB8 image.
pub fn image_to_rgb8(
    input: image::DynamicImage,
) -> Result<impl OwnedImageStride<formats::pixel_format::RGB8>> {
    let rgb = input.to_rgb8();
    let (width, height) = rgb.dimensions();
    let stride = packed_stride(width, PixFmt::RGB8)?;
    let data = rgb.into_vec();

    OImage::new(width, height, stride, data).ok_or(Error::InvalidAllocatedBufferSize)
}

/// Copy an YUV422 input image to a pre-allocated RGB8 buffer.
fn yuv422_into_rgb(
    src_yuv422: &dyn HasRowChunksExact<formats::pixel_format::YUV422>,
    dest_rgb: &mut dyn HasRowChunksExactMut<RGB8>,
) -> Result<()> {
    if src_yuv422.width() != dest_rgb.width() || src_yuv422.height() != dest_rgb.height() {
        return Err(Error::InvalidAllocatedBufferSize);
    }

    // A UYVY group always describes two pixels.
    if !src_yuv422.width().is_multiple_of(2) {
        // TODO(0.2): a dedicated error, see docs/planned-breaking-changes.md.
        return Err(Error::InvalidAllocatedBufferSize);
    }

    // The destination must be at least this large per row.
    let min_stride = packed_stride(src_yuv422.width(), PixFmt::RGB8)?;
    if dest_rgb.stride() < min_stride {
        return Err(Error::InvalidAllocatedBufferStride);
    }

    for (src_row, dest_row) in src_yuv422
        .rowchunks_exact()
        .zip(dest_rgb.rowchunks_exact_mut())
    {
        let (dest_pixpairs, _) = dest_row.as_chunks_mut::<6>();
        let (src_pixpairs, _) = src_row.as_chunks::<4>();
        for (result_chunk, yuv422_pixpair) in dest_pixpairs.iter_mut().zip(src_pixpairs) {
            let u = yuv422_pixpair[0];
            let y1 = yuv422_pixpair[1];
            let v = yuv422_pixpair[2];
            let y2 = yuv422_pixpair[3];

            let tmp_rgb1 = YUV444_bt601_toRGB(y1, u, v);
            let tmp_rgb2 = YUV444_bt601_toRGB(y2, u, v);

            result_chunk[0] = tmp_rgb1.R;
            result_chunk[1] = tmp_rgb1.G;
            result_chunk[2] = tmp_rgb1.B;

            result_chunk[3] = tmp_rgb2.R;
            result_chunk[4] = tmp_rgb2.G;
            result_chunk[5] = tmp_rgb2.B;
        }
    }
    Ok(())
}

fn into_yuv444<FMT>(
    frame: &dyn HasRowChunksExact<FMT>,
    dest: &mut dyn HasRowChunksExactMut<machine_vision_formats::pixel_format::YUV444>,
) -> Result<()>
where
    FMT: PixelFormat,
{
    if frame.width() != dest.width() || frame.height() != dest.height() {
        return Err(Error::InvalidAllocatedBufferSize);
    }
    let w = frame.width() as usize;

    // Expand UYVY pairs directly to avoid clipping and rounding through RGB.
    if pixel_format::<FMT>()? == PixFmt::YUV422 {
        if !w.is_multiple_of(2) {
            // TODO(0.2): a dedicated error, see docs/planned-breaking-changes.md.
            return Err(Error::InvalidAllocatedBufferSize);
        }
        for (src, dst) in frame.rowchunks_exact().zip(dest.rowchunks_exact_mut()) {
            let (pairs, _) = src.as_chunks::<4>();
            let (out, _) = dst.as_chunks_mut::<6>();
            for (&[u, y0, v, y1], pixels) in pairs.iter().zip(out) {
                *pixels = [y0, u, v, y1, u, v];
            }
        }
        return Ok(());
    }

    let frame = to_rgb8_or_mono8(frame)?;

    match &frame {
        SupportedEncoding::Mono(mono) => {
            for (dest_row, src_row) in dest.rowchunks_exact_mut().zip(mono.rowchunks_exact()) {
                let (dest_pixels, _) = dest_row.as_chunks_mut::<3>();
                for (dest_pixel, src_pixel) in dest_pixels.iter_mut().zip(&src_row[..w]) {
                    let yuv = YUV444 {
                        Y: *src_pixel,
                        U: 128,
                        V: 128,
                    };
                    dest_pixel[0] = yuv.Y;
                    dest_pixel[1] = yuv.U;
                    dest_pixel[2] = yuv.V;
                }
            }
        }
        SupportedEncoding::Rgb(rgb) => {
            for (dest_row, src_row) in dest.rowchunks_exact_mut().zip(rgb.rowchunks_exact()) {
                let (dest_pixels, _) = dest_row.as_chunks_mut::<3>();
                let (src_pixels, _) = src_row.as_chunks::<3>();
                for (dest_pixel, src_pixel) in dest_pixels.iter_mut().zip(src_pixels) {
                    let yuv =
                        RGB888toYUV444_bt601_full_swing(src_pixel[0], src_pixel[1], src_pixel[2]);
                    dest_pixel[0] = yuv.Y;
                    dest_pixel[1] = yuv.U;
                    dest_pixel[2] = yuv.V;
                }
            }
        }
    };
    Ok(())
}

/// Copy an input bayer image to a pre-allocated RGB8 buffer.
fn bayer_into_rgb<FMT>(
    frame: &dyn HasRowChunksExact<FMT>,
    dest_rgb: &mut dyn HasRowChunksExactMut<RGB8>,
) -> Result<()>
where
    FMT: formats::PixelFormat,
{
    let dest_stride = dest_rgb.stride();

    // RasterMut asserts nonzero dimensions before the demosaicer can
    // report its usual resolution error.
    if frame.width() == 0 || frame.height() == 0 {
        return Err(wang_debayer::BayerError::WrongResolution.into());
    }

    if frame.stride() != frame.width() as usize {
        return Err(Error::UnimplementedRoiWidthConversion);
    }

    // The debayer code expects exactly this stride.
    let expected_stride = packed_stride(frame.width(), PixFmt::RGB8)?;
    if dest_stride != expected_stride {
        return Err(Error::InvalidAllocatedBufferStride);
    }

    let src_fmt = pixel_format::<FMT>()?;

    let cfa = match src_fmt {
        formats::pixel_format::PixFmt::BayerRG8 => wang_debayer::CFA::RGGB,
        formats::pixel_format::PixFmt::BayerGB8 => wang_debayer::CFA::GBRG,
        formats::pixel_format::PixFmt::BayerGR8 => wang_debayer::CFA::GRBG,
        formats::pixel_format::PixFmt::BayerBG8 => wang_debayer::CFA::BGGR,
        _ => {
            return Err(Error::UnimplementedPixelFormat(src_fmt));
        }
    };

    use std::io::Cursor;

    {
        let mut dst = wang_debayer::RasterMut::new(
            frame.width() as usize,
            frame.height() as usize,
            wang_debayer::RasterDepth::Depth8,
            dest_rgb.buffer_mut_ref().data,
        );

        wang_debayer::run_demosaic(
            &mut Cursor::new(&frame.image_data()),
            wang_debayer::BayerDepth::Depth8,
            cfa,
            wang_debayer::Demosaic::Cubic,
            &mut dst,
        )?;
    }
    Ok(())
}

/// Copy an input mono8 image to a pre-allocated RGB8 buffer.
///
/// This copies the mono channel to each of the R, G and B channels.
fn mono8_into_rgb8(
    src: &dyn HasRowChunksExact<formats::pixel_format::Mono8>,
    dest_rgb: &mut dyn HasRowChunksExactMut<RGB8>,
) -> Result<()> {
    let dest_stride = dest_rgb.stride();
    // The destination must be at least this large per row.
    let min_stride = packed_stride(src.width(), PixFmt::RGB8)?;
    if dest_stride < min_stride {
        return Err(Error::InvalidAllocatedBufferStride);
    }

    let w = src.width() as usize;
    for (src_row, dest_row) in src.rowchunks_exact().zip(dest_rgb.rowchunks_exact_mut()) {
        let (dest_pixels, _) = dest_row.as_chunks_mut::<3>();
        for (dest_pix, src_pix) in dest_pixels.iter_mut().zip(&src_row[..w]) {
            dest_pix[0] = *src_pix;
            dest_pix[1] = *src_pix;
            dest_pix[2] = *src_pix;
        }
    }
    Ok(())
}

/// Copy an input rgba8 image to a pre-allocated RGB8 buffer.
fn rgba_into_rgb(
    frame: &dyn HasRowChunksExact<formats::pixel_format::RGBA8>,
    dest: &mut dyn HasRowChunksExactMut<RGB8>,
) -> Result<()> {
    let dest_stride = dest.stride();

    // The destination must be at least this large per row.
    let min_stride = packed_stride(frame.width(), PixFmt::RGB8)?;
    if dest_stride < min_stride {
        return Err(Error::InvalidAllocatedBufferStride);
    }

    for (src_row, dest_row) in frame.rowchunks_exact().zip(dest.rowchunks_exact_mut()) {
        let (dest_pixels, _) = dest_row.as_chunks_mut::<3>();
        let (src_pixels, _) = src_row.as_chunks::<4>();
        for (dest_pix, src_pix) in dest_pixels.iter_mut().zip(src_pixels) {
            dest_pix[0] = src_pix[0];
            dest_pix[1] = src_pix[1];
            dest_pix[2] = src_pix[2];
            // src_pix[3] is not used.
        }
    }
    Ok(())
}

/// Convert RGB8 image data into pre-allocated Mono8 buffer.
fn rgb8_into_mono8(
    frame: &dyn HasRowChunksExact<formats::pixel_format::RGB8>,
    dest: &mut dyn HasRowChunksExactMut<Mono8>,
) -> Result<()> {
    if !(dest.height() == frame.height() && dest.width() == frame.width()) {
        return Err(Error::InvalidAllocatedBufferSize);
    }

    for (src_row, dest_row) in frame.rowchunks_exact().zip(dest.rowchunks_exact_mut()) {
        let (src_pixels, _) = src_row.as_chunks::<3>();
        let y_iter = src_pixels
            .iter()
            .map(|rgb| RGB888toY4_bt601_full_swing(rgb[0], rgb[1], rgb[2]));

        let dest_iter = dest_row.iter_mut();

        for (ydest, y) in dest_iter.zip(y_iter) {
            *ydest = y;
        }
    }

    Ok(())
}

/// Convert YUV444 image data into pre-allocated Mono8 buffer.
fn yuv444_into_mono8(
    frame: &dyn HasRowChunksExact<formats::pixel_format::YUV444>,
    dest: &mut dyn HasRowChunksExactMut<Mono8>,
) -> Result<()> {
    if !(dest.height() == frame.height() && dest.width() == frame.width()) {
        return Err(Error::InvalidAllocatedBufferSize);
    }

    for (src_row, dest_row) in frame.rowchunks_exact().zip(dest.rowchunks_exact_mut()) {
        let (src_pixels, _) = src_row.as_chunks::<3>();
        let y_iter = src_pixels.iter().map(|yuv444| yuv444[0]);

        let dest_iter = dest_row.iter_mut();

        for (ydest, y) in dest_iter.zip(y_iter) {
            *ydest = y;
        }
    }

    Ok(())
}

/// If needed, copy original image data to remove stride.
fn remove_padding<FMT>(frame: &dyn HasRowChunksExact<FMT>) -> Result<CowImage<'_, FMT>>
where
    FMT: PixelFormat,
{
    let fmt = pixel_format::<FMT>()?;
    let stride = packed_stride(frame.width(), fmt)?;
    if frame.stride() < stride {
        return Err(Error::InvalidAllocatedBufferStride);
    }
    if frame.stride() == stride {
        return Ok(CowImage::Borrowed(try_force_pixel_format_ref(frame)?));
    }
    let mut dest = allocate_packed::<FMT>(frame.width(), frame.height())?;
    for (src, dst) in frame.rowchunks_exact().zip(dest.rowchunks_exact_mut()) {
        dst.copy_from_slice(src);
    }
    Ok(CowImage::Owned(dest))
}

/// Reinterpret the owned buffer as `FMT2` without converting any pixels.
/// The dimensions and stride are preserved. For a borrowed view, see
/// [`force_pixel_format_ref`].
///
/// # Panics
///
/// Panics if `FMT2` is unknown to `machine-vision-formats` or if the stride,
/// dimensions, or buffer length are invalid for `FMT2`. For a fallible pixel
/// conversion, use [`convert_owned`].
pub fn force_pixel_format<FRAME, FMT1, FMT2>(frame: FRAME) -> impl OwnedImageStride<FMT2>
where
    FRAME: OwnedImageStride<FMT1>,
    FMT2: PixelFormat,
{
    let width = frame.width();
    let height = frame.height();
    let stride = frame.stride();
    let image_data = frame.into(); // Move the original data.

    OImage::new(width, height, stride, image_data).unwrap()
}

/// Borrow the buffer as `FMT2` without converting any pixels.
/// The dimensions and stride are preserved. For the owned equivalent, see
/// [`force_pixel_format`].
///
/// # Panics
///
/// Panics if `FMT2` is unknown to `machine-vision-formats` or if the stride,
/// dimensions, or buffer length are invalid for `FMT2`. For a fallible pixel
/// conversion, use [`convert_ref`].
pub fn force_pixel_format_ref<FMT1, FMT2>(frame: &dyn HasRowChunksExact<FMT1>) -> ImageRef<'_, FMT2>
where
    FMT2: PixelFormat,
{
    try_force_pixel_format_ref(frame).expect("invalid layout for target pixel format")
}

// PixelFormat is open to external implementations, but ImageRef constructors
// can only handle formats known to machine-vision-formats.
fn pixel_format<F: PixelFormat>() -> Result<PixFmt> {
    formats::pixel_format::pixfmt::<F>()
        .map_err(|msg| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg).into())
}

#[expect(deprecated, reason = "NV12 uses the pitch of its luma plane")]
fn check_stride<F: PixelFormat>(width: u32, stride: usize) -> Result<()> {
    let minimum = match pixel_format::<F>()? {
        PixFmt::NV12 => width as usize,
        fmt => packed_stride(width, fmt)?,
    };
    if stride < minimum {
        return Err(Error::InvalidAllocatedBufferStride);
    }
    Ok(())
}

fn try_force_pixel_format_ref<FMT1, FMT2: PixelFormat>(
    frame: &dyn HasRowChunksExact<FMT1>,
) -> Result<ImageRef<'_, FMT2>> {
    let (width, height, stride) = (frame.width(), frame.height(), frame.stride());
    check_stride::<FMT2>(width, stride)?;
    ImageRef::new(width, height, stride, frame.image_data())
        .ok_or(Error::InvalidAllocatedBufferSize)
}

fn try_force_pixel_format_ref_mut<FMT1, FMT2: PixelFormat>(
    frame: &mut dyn HasRowChunksExactMut<FMT1>,
) -> Result<ImageRefMut<'_, FMT2>> {
    let (width, height, stride) = (frame.width(), frame.height(), frame.stride());
    check_stride::<FMT2>(width, stride)?;
    ImageRefMut::new(width, height, stride, frame.buffer_mut_ref().data)
        .ok_or(Error::InvalidAllocatedBufferSize)
}

/// Force interpretation of data from frame into another pixel_format.
fn force_buffer_pixel_format_ref<FMT1, FMT2>(
    orig: ImageBufferMutRef<'_, FMT1>,
) -> ImageBufferMutRef<'_, FMT2> {
    ImageBufferMutRef::new(orig.data)
}

// Check the source before allocating based on dimensions supplied by a caller.
#[expect(deprecated, reason = "NV12 input only needs a validated luma plane")]
fn convert_new<SRC: PixelFormat, DEST: PixelFormat>(
    source: &dyn HasRowChunksExact<SRC>,
    src_fmt: PixFmt,
    dest_fmt: PixFmt,
) -> Result<OImage<DEST>> {
    if dest_fmt == PixFmt::NV12 || (src_fmt == PixFmt::NV12 && dest_fmt != PixFmt::Mono8) {
        return Err(Error::UnimplementedConversion(src_fmt, dest_fmt));
    }
    if src_fmt == PixFmt::NV12 {
        let luma = try_force_pixel_format_ref::<_, Mono8>(source)?;
        return convert_new(&luma, PixFmt::Mono8, dest_fmt);
    }
    let source = try_force_pixel_format_ref::<_, SRC>(source)?;
    let mut dest = allocate_packed::<DEST>(source.width(), source.height())?;
    convert_checked(&source, &mut dest, src_fmt, dest_fmt)?;
    Ok(dest)
}

/// Convert input, a frame implementing [`OwnedImageStride<SRC>`], into
/// an output implementing [`HasRowChunksExact<DEST>`].
///
/// The source data will be moved, not copied, into the destination if no format
/// change is required, otherwise an image with a newly allocated image buffer
/// will be returned.
///
/// This is a general purpose function which should be able to convert between
/// many types as efficiently as possible. In case no data needs to be copied,
/// no data is copied.
///
/// For a version which converts into a pre-allocated buffer, use `convert_into`
/// (which will copy the image even if the format remains unchanged).
pub fn convert_owned<OWNED, SRC, DEST>(source: OWNED) -> Result<impl HasRowChunksExact<DEST>>
where
    OWNED: OwnedImageStride<SRC>,
    SRC: PixelFormat,
    DEST: PixelFormat,
{
    let src_fmt = pixel_format::<SRC>()?;
    let dest_fmt = pixel_format::<DEST>()?;

    // If format does not change, move original data without copy.
    if src_fmt == dest_fmt {
        let width = source.width();
        let height = source.height();
        let stride = source.stride();
        check_stride::<DEST>(width, stride)?;
        let buf: Vec<u8> = source.into();
        let dest =
            OImage::new(width, height, stride, buf).ok_or(Error::InvalidAllocatedBufferSize)?;
        return Ok(CowImage::Owned(dest));
    }

    Ok(CowImage::Owned(convert_new(&source, src_fmt, dest_fmt)?))
}

/// Convert input image, a reference to a trait object implementing
/// [`HasRowChunksExact<SRC>`], into an output implementing
/// [`HasRowChunksExact<DEST>`].
///
/// The output will borrow from the source if no format change is required,
/// otherwise a newly allocated image will be returned.
///
/// This is a general purpose function which should be able to convert between
/// many types as efficiently as possible. In case no data needs to be copied,
/// no data will be copied.
///
/// For a version which converts into a pre-allocated buffer, use [convert_into]
/// (which will copy the image even if the format remains unchanged).
pub fn convert_ref<SRC, DEST>(
    source: &dyn HasRowChunksExact<SRC>,
) -> Result<impl HasRowChunksExact<DEST> + '_>
where
    SRC: PixelFormat,
    DEST: PixelFormat,
{
    let src_fmt = pixel_format::<SRC>()?;
    let dest_fmt = pixel_format::<DEST>()?;

    // If format does not change, return reference to original image without copy.
    if src_fmt == dest_fmt {
        return Ok(CowImage::Borrowed(try_force_pixel_format_ref(source)?));
    }

    Ok(CowImage::Owned(convert_new(source, src_fmt, dest_fmt)?))
}

/// Convert input image, a reference to a trait object implementing
/// [`HasRowChunksExact<SRC>`], into a mutable reference to an already allocated
///  destination frame implementing [`HasRowChunksExactMut<DEST>`].
///
/// This is a general purpose function which should be able to convert between
/// many types as efficiently as possible.
#[expect(
    deprecated,
    reason = "NV12 must still be told from the other pixel formats"
)]
pub fn convert_into<SRC, DEST>(
    source: &dyn HasRowChunksExact<SRC>,
    dest: &mut dyn HasRowChunksExactMut<DEST>,
) -> Result<()>
where
    SRC: PixelFormat,
    DEST: PixelFormat,
{
    let src_fmt = pixel_format::<SRC>()?;
    let dest_fmt = pixel_format::<DEST>()?;

    if dest.width() != source.width() || dest.height() != source.height() {
        return Err(Error::InvalidAllocatedBufferSize);
    }

    if src_fmt == PixFmt::NV12 {
        if dest_fmt != PixFmt::Mono8 {
            return Err(Error::UnimplementedConversion(src_fmt, dest_fmt));
        }
        // NV12's average bit count does not describe the rows of either plane.
        let luma = try_force_pixel_format_ref::<_, Mono8>(source)?;
        return convert_checked(&luma, dest, PixFmt::Mono8, dest_fmt);
    }

    let source = try_force_pixel_format_ref::<_, SRC>(source)?;
    convert_checked(&source, dest, src_fmt, dest_fmt)
}

#[expect(deprecated, reason = "NV12 destinations have separate plane checks")]
fn convert_checked<SRC: PixelFormat, DEST: PixelFormat>(
    source: &ImageRef<'_, SRC>,
    dest: &mut dyn HasRowChunksExactMut<DEST>,
    src_fmt: PixFmt,
    dest_fmt: PixFmt,
) -> Result<()> {
    // If format does not change, copy the data row-by-row to respect strides.
    if src_fmt == dest_fmt {
        let mut dest = try_force_pixel_format_ref_mut::<_, DEST>(dest)?;
        for (src_row, dest_row) in source.rowchunks_exact().zip(dest.rowchunks_exact_mut()) {
            dest_row.copy_from_slice(src_row);
        }
        return Ok(());
    }

    match dest_fmt {
        formats::pixel_format::PixFmt::RGB8 => {
            let mut dest_rgb = try_force_pixel_format_ref_mut(dest)?;
            // Convert to RGB8..
            match src_fmt {
                formats::pixel_format::PixFmt::BayerRG8
                | formats::pixel_format::PixFmt::BayerGB8
                | formats::pixel_format::PixFmt::BayerGR8
                | formats::pixel_format::PixFmt::BayerBG8 => {
                    // .. from bayer.
                    // The bayer code requires no padding in the input image.
                    let exact_stride = remove_padding(source)?;
                    bayer_into_rgb(&exact_stride, &mut dest_rgb)?;
                    Ok(())
                }
                formats::pixel_format::PixFmt::Mono8 => {
                    // .. from mono8.
                    let mono8 = try_force_pixel_format_ref(source)?;
                    mono8_into_rgb8(&mono8, &mut dest_rgb)?;
                    Ok(())
                }
                formats::pixel_format::PixFmt::RGBA8 => {
                    // .. from rgba8.
                    let rgba8 = try_force_pixel_format_ref(source)?;
                    rgba_into_rgb(&rgba8, &mut dest_rgb)?;
                    Ok(())
                }
                formats::pixel_format::PixFmt::YUV422 => {
                    // .. from YUV422.
                    let yuv422 = try_force_pixel_format_ref(source)?;
                    yuv422_into_rgb(&yuv422, &mut dest_rgb)?;
                    Ok(())
                }
                _ => Err(Error::UnimplementedConversion(src_fmt, dest_fmt)),
            }
        }
        formats::pixel_format::PixFmt::Mono8 => {
            let mut dest_mono8 = try_force_pixel_format_ref_mut(dest)?;

            // Convert to Mono8..
            match src_fmt {
                formats::pixel_format::PixFmt::RGB8 => {
                    // .. from RGB8.
                    let tmp = try_force_pixel_format_ref(source)?;
                    {
                        rgb8_into_mono8(&tmp, &mut dest_mono8)?;
                    }
                    Ok(())
                }
                formats::pixel_format::PixFmt::YUV444 => {
                    // .. from YUV444.
                    let yuv444 = try_force_pixel_format_ref(source)?;
                    yuv444_into_mono8(&yuv444, &mut dest_mono8)?;
                    Ok(())
                }
                formats::pixel_format::PixFmt::BayerRG8
                | formats::pixel_format::PixFmt::BayerGB8
                | formats::pixel_format::PixFmt::BayerGR8
                | formats::pixel_format::PixFmt::BayerBG8 => {
                    // .. from bayer.
                    // Convert Bayer first to RGB
                    let mut tmp_rgb = allocate_packed::<RGB8>(source.width(), source.height())?;
                    // The bayer code requires no padding in the input image.
                    let exact_stride = remove_padding(source)?;
                    bayer_into_rgb(&exact_stride, &mut tmp_rgb)?;
                    // Then to mono8
                    rgb8_into_mono8(&tmp_rgb, &mut dest_mono8)?;
                    Ok(())
                }
                _ => Err(Error::UnimplementedConversion(src_fmt, dest_fmt)),
            }
        }
        formats::pixel_format::PixFmt::YUV444 => {
            // Convert to YUV444.
            let mut dest2: ImageRefMut<'_, machine_vision_formats::pixel_format::YUV444> =
                try_force_pixel_format_ref_mut(dest)?;
            into_yuv444(source, &mut dest2)?;
            Ok(())
        }
        formats::pixel_format::PixFmt::NV12 => {
            // Convert to NV12.
            let dest_stride = dest.stride();
            check_stride::<DEST>(source.width(), dest_stride)?;
            let mut dest2 = force_buffer_pixel_format_ref(dest.buffer_mut_ref());
            encode_into_nv12_inner(source, &mut dest2, dest_stride)?;
            Ok(())
        }
        _ => Err(Error::UnimplementedConversion(src_fmt, dest_fmt)),
    }
}

/// An image which can be directly encoded as RGB8 or Mono8
///
/// This nearly supports the HasRowChunksExact trait, but we avoid it because it has a
/// type parameter specifying the pixel format, whereas we don't use that here
/// and instead explicitly represent an image with one of two possible pixel
/// formats.
enum SupportedEncoding<'a> {
    Rgb(Box<dyn HasRowChunksExact<formats::pixel_format::RGB8> + 'a>),
    Mono(Box<dyn HasRowChunksExact<formats::pixel_format::Mono8> + 'a>),
}

impl SupportedEncoding<'_> {
    #[inline]
    fn width(&self) -> u32 {
        match self {
            SupportedEncoding::Rgb(m) => m.width(),
            SupportedEncoding::Mono(m) => m.width(),
        }
    }
    #[inline]
    fn height(&self) -> u32 {
        match self {
            SupportedEncoding::Rgb(m) => m.height(),
            SupportedEncoding::Mono(m) => m.height(),
        }
    }
    #[inline]
    fn stride(&self) -> usize {
        match self {
            SupportedEncoding::Rgb(m) => m.stride(),
            SupportedEncoding::Mono(m) => m.stride(),
        }
    }
    #[inline]
    fn image_data(&self) -> &[u8] {
        match self {
            SupportedEncoding::Rgb(m) => m.image_data(),
            SupportedEncoding::Mono(m) => m.image_data(),
        }
    }
    #[inline]
    fn rowchunks_exact(&self) -> machine_vision_formats::iter::RowChunksExact<'_> {
        match self {
            SupportedEncoding::Rgb(m) => m.rowchunks_exact(),
            SupportedEncoding::Mono(m) => m.rowchunks_exact(),
        }
    }
    fn color_type(&self) -> image::ColorType {
        match self {
            Self::Mono(_) => image::ColorType::L8,
            Self::Rgb(_) => image::ColorType::Rgb8,
        }
    }

    // The image crate requires exactly the active pixels, even if a view
    // extends into the following rows of its backing buffer.
    fn packed_pixels(&self) -> Result<std::borrow::Cow<'_, [u8]>> {
        use std::borrow::Cow;
        let stride = (self.width() as usize)
            .checked_mul(self.color_type().bytes_per_pixel() as usize)
            .ok_or(Error::InvalidAllocatedBufferStride)?;
        let len = stride
            .checked_mul(self.height() as usize)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(Error::InvalidAllocatedBufferSize)?;
        if self.stride() == stride {
            return self
                .image_data()
                .get(..len)
                .map(Cow::Borrowed)
                .ok_or(Error::InvalidAllocatedBufferSize);
        }
        let mut pixels = Vec::with_capacity(len);
        for row in self.rowchunks_exact() {
            pixels.extend_from_slice(row);
        }
        Ok(Cow::Owned(pixels))
    }
}

/// If the input is Mono8, return as Mono8, otherwise, return as RGB8.
fn to_rgb8_or_mono8<FMT>(frame: &dyn HasRowChunksExact<FMT>) -> Result<SupportedEncoding<'_>>
where
    FMT: PixelFormat,
{
    if pixel_format::<FMT>()? == formats::pixel_format::PixFmt::Mono8 {
        let im = convert_ref::<_, formats::pixel_format::Mono8>(frame)?;
        Ok(SupportedEncoding::Mono(Box::new(im)))
    } else {
        let im = convert_ref::<_, formats::pixel_format::RGB8>(frame)?;
        Ok(SupportedEncoding::Rgb(Box::new(im)))
    }
}

/// Convert any type implementing [HasRowChunksExact] to an [image::DynamicImage].
pub fn frame_to_image<FMT>(frame: &dyn HasRowChunksExact<FMT>) -> Result<image::DynamicImage>
where
    FMT: PixelFormat,
{
    let frame = to_rgb8_or_mono8(frame)?;

    let coding = frame.color_type();
    let packed = frame.packed_pixels()?.into_owned();

    match coding {
        image::ColorType::L8 => {
            let imbuf: image::ImageBuffer<image::Luma<_>, _> =
                image::ImageBuffer::from_raw(frame.width(), frame.height(), packed)
                    .ok_or(Error::InvalidAllocatedBufferSize)?;
            Ok(imbuf.into())
        }
        image::ColorType::Rgb8 => {
            let imbuf: image::ImageBuffer<image::Rgb<_>, _> =
                image::ImageBuffer::from_raw(frame.width(), frame.height(), packed)
                    .ok_or(Error::InvalidAllocatedBufferSize)?;
            Ok(imbuf.into())
        }
        _ => {
            unreachable!()
        }
    }
}

/// How to encode to an image buffer
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EncoderOptions {
    /// Encode to a JPEG buffer with a quality specified from 0 to 100.
    Jpeg(u8),
    /// Encode to a PNG buffer.
    Png,
}

/// Convert any type implementing [HasRowChunksExact] to a Jpeg or Png buffer
/// using the [EncoderOptions] specified.
pub fn frame_to_encoded_buffer<FMT>(
    frame: &dyn HasRowChunksExact<FMT>,
    opts: EncoderOptions,
) -> Result<Vec<u8>>
where
    FMT: PixelFormat,
{
    let mut result = Vec::new();

    let frame = to_rgb8_or_mono8(frame)?;

    let coding = frame.color_type();
    let pixels = frame.packed_pixels()?;
    let use_frame = pixels.as_ref();

    match opts {
        EncoderOptions::Jpeg(quality) => {
            let mut encoder =
                image::codecs::jpeg::JpegEncoder::new_with_quality(&mut result, quality);
            encoder.encode(use_frame, frame.width(), frame.height(), coding.into())?;
        }
        EncoderOptions::Png => {
            use image::ImageEncoder;
            let encoder = image::codecs::png::PngEncoder::new(&mut result);
            encoder.write_image(use_frame, frame.width(), frame.height(), coding.into())?;
        }
    }
    Ok(result)
}

/// Write an image into a buffer laid out as NV12 by the caller: `height` rows
/// of luma, then `height / 2` rows of interleaved U and V, all at `dest_stride`.
#[expect(deprecated, reason = "NV12 is what hardware encoders take")]
fn encode_into_nv12_inner<FMT>(
    frame: &dyn HasRowChunksExact<FMT>,
    dest: &mut ImageBufferMutRef<formats::pixel_format::NV12>,
    dest_stride: usize,
) -> Result<()>
where
    FMT: PixelFormat,
{
    use itertools::izip;

    // Each interleaved chroma pair covers one complete 2x2 block.
    if !frame.width().is_multiple_of(2) || !frame.height().is_multiple_of(2) {
        // TODO(0.2): a dedicated error, see docs/planned-breaking-changes.md.
        return Err(Error::InvalidAllocatedBufferSize);
    }
    // Check support through the same conversion path even if there are no
    // planes to write. A zero pitch cannot be used for chunking.
    if frame.width() == 0 || frame.height() == 0 {
        return to_rgb8_or_mono8(frame).map(|_| ());
    }
    let (width, height) = (frame.width() as usize, frame.height() as usize);
    if dest_stride < width {
        return Err(Error::InvalidAllocatedBufferStride);
    }
    // Full luma pitch, then chroma rows without requiring final padding.
    let luma_size = height
        .checked_mul(dest_stride)
        .ok_or(Error::InvalidAllocatedBufferSize)?;
    let (nv12_luma, nv12_chroma) = dest
        .data
        .split_at_mut_checked(luma_size)
        .ok_or(Error::InvalidAllocatedBufferSize)?;
    let chroma_size = (height / 2 - 1)
        .checked_mul(dest_stride)
        .and_then(|offset| offset.checked_add(width))
        .ok_or(Error::InvalidAllocatedBufferSize)?;
    let nv12_chroma = nv12_chroma
        .get_mut(..chroma_size)
        .ok_or(Error::InvalidAllocatedBufferSize)?;
    let frame = to_rgb8_or_mono8(frame)?;

    match &frame {
        SupportedEncoding::Mono(frame) => {
            for (dst, src) in nv12_luma
                .chunks_exact_mut(dest_stride)
                .zip(frame.rowchunks_exact())
            {
                dst[..width].copy_from_slice(src);
            }
            for row in nv12_chroma.chunks_mut(dest_stride) {
                row[..width].fill(128);
            }
        }
        SupportedEncoding::Rgb(frame) => {
            // Allocate temporary storage for full-res chroma planes.
            // TODO: eliminate this or make it much smaller (e.g. two rows).
            let mut u_plane_full: Vec<u8> = vec![0; nv12_luma.len()];
            let mut v_plane_full: Vec<u8> = vec![0; nv12_luma.len()];

            for (src_row, dest_row, udest_row, vdest_row) in izip![
                frame.rowchunks_exact(),
                nv12_luma.chunks_exact_mut(dest_stride),
                u_plane_full.chunks_exact_mut(dest_stride),
                v_plane_full.chunks_exact_mut(dest_stride),
            ] {
                let (src_pixels, _) = src_row.as_chunks::<3>();
                let yuv_iter = src_pixels
                    .iter()
                    .map(|rgb| RGB888toYUV444_bt601_full_swing(rgb[0], rgb[1], rgb[2]));

                let dest_iter = dest_row[..width].iter_mut();

                for (ydest, udest, vdest, yuv) in izip![dest_iter, udest_row, vdest_row, yuv_iter] {
                    *ydest = yuv.Y;
                    *udest = yuv.U;
                    *vdest = yuv.V;
                }
            }

            // Now downsample the full-res chroma planes.
            let half_stride = dest_stride; // This is not half because the two channels are interleaved.
            for y in 0..(height / 2) {
                for x in 0..(width / 2) {
                    let u_sum: u16 = u_plane_full[dest_stride * 2 * y + 2 * x] as u16
                        + u_plane_full[dest_stride * 2 * y + 2 * x + 1] as u16
                        + u_plane_full[dest_stride * (2 * y + 1) + 2 * x] as u16
                        + u_plane_full[dest_stride * (2 * y + 1) + 2 * x + 1] as u16;
                    let v_sum: u16 = v_plane_full[dest_stride * 2 * y + 2 * x] as u16
                        + v_plane_full[dest_stride * 2 * y + 2 * x + 1] as u16
                        + v_plane_full[dest_stride * (2 * y + 1) + 2 * x] as u16
                        + v_plane_full[dest_stride * (2 * y + 1) + 2 * x + 1] as u16;

                    nv12_chroma[(half_stride * y) + 2 * x] = (u_sum / 4) as u8;
                    nv12_chroma[(half_stride * y) + 2 * x + 1] = (v_sum / 4) as u8;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::*;
    use formats::{ImageBuffer, ImageBufferRef, Stride};

    /// An RoiImage maintains a reference to the original image but views a
    /// subregion of the original data.
    struct RoiImage<'a, F> {
        data: &'a [u8],
        w: u32,
        h: u32,
        stride: usize,
        fmt: std::marker::PhantomData<F>,
    }

    impl<'a, F> RoiImage<'a, F>
    where
        F: PixelFormat,
    {
        /// Create a new `RoiImage` referencing the original `frame`.
        fn new(
            frame: &'a dyn HasRowChunksExact<F>,
            w: u32,
            h: u32,
            x: u32,
            y: u32,
        ) -> Result<RoiImage<'a, F>> {
            let stride = frame.stride();
            let fmt = machine_vision_formats::pixel_format::pixfmt::<F>().unwrap();
            let col_offset = x as usize * fmt.bits_per_pixel() as usize / 8;
            if col_offset >= stride {
                return Err(Error::RoiExceedsOriginal);
            }
            let offset = y as usize * stride + col_offset;
            Ok(RoiImage {
                data: &frame.image_data()[offset..],
                w,
                h,
                stride,
                fmt: std::marker::PhantomData,
            })
        }
    }

    impl<F> Stride for RoiImage<'_, F> {
        fn stride(&self) -> usize {
            self.stride
        }
    }

    impl<F> ImageData<F> for RoiImage<'_, F> {
        fn width(&self) -> u32 {
            self.w
        }
        fn height(&self) -> u32 {
            self.h
        }
        fn buffer_ref(&self) -> ImageBufferRef<'_, F> {
            let image_data = self.data;
            ImageBufferRef::new(image_data)
        }
        fn buffer(self) -> ImageBuffer<F> {
            let copied = self.data.to_vec();
            ImageBuffer::new(copied)
        }
    }

    fn imstr<F>(frame: &dyn HasRowChunksExact<F>) -> String
    where
        F: PixelFormat,
    {
        let fmt = machine_vision_formats::pixel_format::pixfmt::<F>().unwrap();
        let bytes_per_pixel = fmt.bits_per_pixel() as usize / 8;

        frame
            .rowchunks_exact()
            .map(|row| {
                let image_row = &row[..frame.width() as usize * bytes_per_pixel];
                image_row
                    .chunks_exact(fmt.bits_per_pixel() as usize / 8)
                    .map(|x| format!("{:?}", x))
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn check_roi_mono8() {
        // Create an image where stride is larger than width.
        const STRIDE: usize = 10;
        const W: u32 = 8;
        const H: u32 = 6;
        // Create buffer with value of `255` everywhere.
        let mut image_data = vec![255; H as usize * STRIDE];
        // Set the image part of the buffer to `col*H + row`.
        for row in 0..H as usize {
            let start_idx = row * STRIDE;
            for col in 0..W as usize {
                image_data[start_idx + col] = (row * W as usize + col) as u8;
            }
        }
        let frame: OImage<formats::pixel_format::Mono8> =
            OImage::new(W, H, STRIDE, image_data).unwrap();
        println!("frame: {:?}", frame.image_data());
        println!("frame: \n{}", imstr(&frame));
        let roi = RoiImage::new(&frame, 6, 2, 1, 1).unwrap();
        println!("roi: {:?}", roi.image_data());
        println!("roi: \n{}", imstr(&roi));
        let small = super::remove_padding(&roi).unwrap();
        println!("small: {:?}", small.image_data());
        println!("small: \n{}", imstr(&small));
        assert_eq!(
            small.image_data(),
            &[9, 10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 22]
        );
    }

    #[test]
    fn check_roi_rgb8() {
        // Create an image where stride is larger than width.
        const STRIDE: usize = 30;
        const W: u32 = 8;
        const H: u32 = 6;
        // Create buffer with value of `255` everywhere.
        let mut image_data = vec![255; H as usize * STRIDE];
        for row in 0..H as usize {
            let start_idx = row * STRIDE;
            for col in 0..W as usize {
                let col_offset = col * 3;
                image_data[start_idx + col_offset] = ((row * W as usize + col) * 3) as u8;
                image_data[start_idx + col_offset + 1] = ((row * W as usize + col) * 3) as u8 + 1;
                image_data[start_idx + col_offset + 2] = ((row * W as usize + col) * 3) as u8 + 2;
            }
        }
        let frame: OImage<formats::pixel_format::RGB8> =
            OImage::new(W, H, STRIDE, image_data).unwrap();
        println!("frame: {:?}", frame.image_data());
        println!("frame: \n{}", imstr(&frame));
        let roi = RoiImage::new(&frame, 6, 2, 1, 1).unwrap();
        println!("roi: {:?}", roi.image_data());
        println!("roi: \n{}", imstr(&roi));
        let small = super::remove_padding(&roi).unwrap();
        println!("small: {:?}", small.image_data());
        println!("small: \n{}", imstr(&small));
        assert_eq!(
            small.image_data(),
            &[
                27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 51, 52, 53,
                54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68
            ]
        );
    }
    #[test]
    fn check_stride_conversion_to_image() {
        // Create an image where stride is larger than width.
        const STRIDE: usize = 6;
        const W: u32 = 4;
        const H: u32 = 2;
        // Create buffer with value of `42` everywhere.
        let mut image_data = vec![42; H as usize * STRIDE];
        // Set the image part of the buffer to `0`.
        for row in 0..H as usize {
            let start_idx = row * STRIDE;
            for col in 0..W as usize {
                image_data[start_idx + col] = 0;
            }
        }
        let frame: OImage<formats::pixel_format::Mono8> =
            OImage::new(W, H, STRIDE, image_data).unwrap();
        let buf = frame_to_encoded_buffer(&frame, EncoderOptions::Png).unwrap();

        // Decode the BMP data into an image.
        let im2 = image::load_from_memory_with_format(&buf, image::ImageFormat::Png).unwrap();

        let im2gray = im2.into_luma8();
        assert_eq!(im2gray.width(), W);
        assert_eq!(im2gray.height(), H);
        for row in 0..H {
            for col in 0..W {
                let pixel = im2gray.get_pixel(col, row);
                assert_eq!(pixel.0[0], 0, "at pixel {},{}", col, row);
            }
        }
    }

    #[test]
    fn check_bayer_conversion_to_jpg() {
        // Create an image where stride is larger than width.
        const STRIDE: usize = 6;
        const W: u32 = 4;
        const H: u32 = 4;
        // Create buffer with value of `42` everywhere.
        let mut image_data = vec![42; H as usize * STRIDE];
        // Set the image part of the buffer to `0`.
        for row in 0..H as usize {
            let start_idx = row * STRIDE;
            for col in 0..W as usize {
                image_data[start_idx + col] = 0;
            }
        }
        let frame: OImage<formats::pixel_format::BayerRG8> =
            OImage::new(W, H, STRIDE, image_data).unwrap();
        frame_to_encoded_buffer(&frame, EncoderOptions::Jpeg(100)).unwrap();
    }

    #[test]
    fn prevent_unnecessary_copy_mono8() {
        let frame: OImage<formats::pixel_format::Mono8> =
            OImage::new(10, 10, 10, vec![42; 100]).unwrap();
        // `im2` has only a reference to original data.
        let im2 = convert_ref::<_, formats::pixel_format::Mono8>(&frame).unwrap();
        // Confirm the data are correct.
        assert_eq!(im2.image_data(), frame.image_data());

        // A copy would have equal contents but a different address.
        assert!(std::ptr::eq(im2.image_data(), frame.image_data()));
    }

    #[test]
    fn prevent_unnecessary_copy_rgb8() {
        let frame: OImage<formats::pixel_format::RGB8> =
            OImage::new(10, 10, 30, vec![42; 300]).unwrap();
        // `im2` has only a reference to original data.
        let im2 = convert_ref::<_, formats::pixel_format::RGB8>(&frame).unwrap();
        // Confirm the data are correct.
        assert_eq!(im2.image_data(), frame.image_data());

        // A copy would have equal contents but a different address.
        assert!(std::ptr::eq(im2.image_data(), frame.image_data()));
    }

    #[test]
    fn test_rgb_yuv_roundtrip() {
        // Related: reversible color transforms (e.g. YCoCg):
        // https://stackoverflow.com/questions/10566668/lossless-rgb-to-ycbcr-transformation
        let black_rgb = RGB888 { R: 0, G: 0, B: 0 };
        let black_yuv = RGB888toYUV444_bt601_full_swing(black_rgb.R, black_rgb.G, black_rgb.B);
        let black_rgb2 = YUV444_bt601_toRGB(black_yuv.Y, black_yuv.U, black_yuv.V);
        assert_eq!(black_rgb, black_rgb2);

        let white_rgb = RGB888 {
            R: 255,
            G: 255,
            B: 255,
        };
        let white_yuv = RGB888toYUV444_bt601_full_swing(white_rgb.R, white_rgb.G, white_rgb.B);
        let white_rgb2 = YUV444_bt601_toRGB(white_yuv.Y, white_yuv.U, white_yuv.V);
        assert_eq!(white_rgb, white_rgb2);

        // Sample the color cube under Miri to keep interpreter time bounded.
        let step = if cfg!(miri) { 63 } else { 1 };
        for r in (0..255).step_by(step) {
            for g in (0..255).step_by(step) {
                for b in (0..255).step_by(step) {
                    let expected = RGB888 { R: r, G: g, B: b };
                    let yuv = RGB888toYUV444_bt601_full_swing(expected.R, expected.G, expected.B);
                    let actual = YUV444_bt601_toRGB(yuv.Y, yuv.U, yuv.V);
                    assert!(
                        actual.distance(&expected) <= 7,
                        "expected: {:?}, actual: {:?}",
                        expected,
                        actual
                    );
                    assert!(
                        actual.max_channel_distance(&expected) <= 4,
                        "expected: {:?}, actual: {:?}",
                        expected,
                        actual
                    );
                }
            }
        }
    }

    #[test]
    // Test MONO8->RGB8
    fn test_mono8_rgb8() -> Result<()> {
        let orig: OImage<formats::pixel_format::Mono8> =
            OImage::new(256, 1, 256, (0u8..=255u8).collect()).unwrap();
        let rgb = convert_ref::<_, formats::pixel_format::RGB8>(&orig)?;
        let (rgb_pixels, _) = rgb.image_data().as_chunks::<3>();
        for (i, rgb_pix) in rgb_pixels.iter().enumerate() {
            assert_eq!(i, rgb_pix[0] as usize);
            assert_eq!(i, rgb_pix[1] as usize);
            assert_eq!(i, rgb_pix[2] as usize);
        }
        Ok(())
    }

    #[test]
    fn test_mono8_rgb_roundtrip() -> Result<()> {
        let orig: OImage<formats::pixel_format::Mono8> =
            OImage::new(256, 1, 256, (0u8..=255u8).collect()).unwrap();
        let rgb = convert_ref::<_, formats::pixel_format::RGB8>(&orig)?;
        let actual = convert_ref::<_, formats::pixel_format::Mono8>(&rgb)?;
        assert_eq!(orig.image_data(), actual.image_data());
        Ok(())
    }

    /// The destination of an NV12 conversion: 4x4 pixels in a buffer laid out
    /// with a stride of 6, every byte of it 0xEE.
    #[expect(deprecated, reason = "NV12 is what hardware encoders take")]
    fn nv12_4x4(
        buf: &mut [u8],
    ) -> formats::image_ref::ImageRefMut<'_, formats::pixel_format::NV12> {
        buf.fill(0xEE);
        formats::image_ref::ImageRefMut::new(4, 4, 6, buf).unwrap()
    }

    #[test]
    fn test_mono8_into_nv12() -> Result<()> {
        let orig: OImage<formats::pixel_format::Mono8> =
            OImage::new(4, 4, 4, (0u8..16u8).collect()).unwrap();
        // 4 rows of luma and 2 rows of chroma.
        let mut buf = [0u8; 6 * 6];
        convert_into(&orig, &mut nv12_4x4(&mut buf))?;
        #[rustfmt::skip]
        let expected = [
            0, 1, 2, 3, 0xEE, 0xEE,
            4, 5, 6, 7, 0xEE, 0xEE,
            8, 9, 10, 11, 0xEE, 0xEE,
            12, 13, 14, 15, 0xEE, 0xEE,
            128, 128, 128, 128, 0xEE, 0xEE,
            128, 128, 128, 128, 0xEE, 0xEE,
        ];
        assert_eq!(buf, expected);
        Ok(())
    }

    #[test]
    fn test_rgb8_into_nv12() -> Result<()> {
        // Red in the left half, blue in the right half.
        let mut rgb = Vec::new();
        for _row in 0..4 {
            rgb.extend_from_slice(&[255, 0, 0, 255, 0, 0, 0, 0, 255, 0, 0, 255]);
        }
        let orig: OImage<formats::pixel_format::RGB8> = OImage::new(4, 4, 12, rgb).unwrap();
        let red = RGB888toYUV444_bt601_full_swing(255, 0, 0);
        let blue = RGB888toYUV444_bt601_full_swing(0, 0, 255);

        let mut buf = [0u8; 6 * 6];
        convert_into(&orig, &mut nv12_4x4(&mut buf))?;
        let luma_row = [red.Y, red.Y, blue.Y, blue.Y, 0xEE, 0xEE];
        let chroma_row = [red.U, red.V, blue.U, blue.V, 0xEE, 0xEE];
        let (rows, _) = buf.as_chunks::<6>();
        for (row_num, row) in rows.iter().enumerate() {
            let expected = if row_num < 4 { luma_row } else { chroma_row };
            assert_eq!(*row, expected, "row {row_num}");
        }
        Ok(())
    }

    /// The buffer of a source image may end at its last pixel, without the
    /// padding of the last row. That row was once left out.
    #[test]
    fn test_rgb8_ending_at_the_last_pixel_into_nv12() -> Result<()> {
        // 4x4 pixels, all white, with a stride of 16 and 4 bytes of padding.
        const STRIDE: usize = 16;
        let mut rgb = vec![0u8; STRIDE * 3 + 12];
        for row in rgb.chunks_mut(STRIDE) {
            row[..12].fill(255);
        }
        let orig: OImage<formats::pixel_format::RGB8> = OImage::new(4, 4, STRIDE, rgb).unwrap();
        let white = RGB888toYUV444_bt601_full_swing(255, 255, 255);

        let mut buf = [0u8; 6 * 6];
        convert_into(&orig, &mut nv12_4x4(&mut buf))?;
        let (rows, _) = buf.as_chunks::<6>();
        for (row_num, row) in rows.iter().take(4).enumerate() {
            assert_eq!(row[..4], [white.Y; 4], "luma row {row_num}");
        }
        for (row_num, row) in rows.iter().skip(4).enumerate() {
            assert_eq!(
                row[..4],
                [white.U, white.V, white.U, white.V],
                "chroma row {row_num}"
            );
        }
        Ok(())
    }

    /// The buffer size check of machine-vision-formats does not cover the
    /// chroma plane, so it has to be done here.
    #[test]
    #[expect(deprecated, reason = "NV12 is what hardware encoders take")]
    fn test_nv12_destination_too_small() {
        let orig: OImage<formats::pixel_format::Mono8> =
            OImage::new(4, 4, 4, vec![0u8; 16]).unwrap();

        // One byte short of 4 rows of luma and 2 rows of chroma.
        let mut buf = [0u8; 4 * 6 - 1];
        let mut dest =
            formats::image_ref::ImageRefMut::<formats::pixel_format::NV12>::new(4, 4, 4, &mut buf)
                .unwrap();
        assert!(matches!(
            convert_into(&orig, &mut dest),
            Err(Error::InvalidAllocatedBufferSize)
        ));
    }

    #[test]
    #[expect(deprecated, reason = "NV12 is named to check that it is refused")]
    fn test_unsupported_nv12_conversions_are_errors() {
        use formats::pixel_format::{Mono8, NV12};

        let mono: OImage<Mono8> = OImage::new(4, 4, 4, vec![0u8; 16]).unwrap();
        // A new NV12 image.
        assert!(matches!(
            convert_ref::<_, NV12>(&mono),
            Err(Error::UnimplementedConversion(PixFmt::Mono8, PixFmt::NV12))
        ));
        assert!(matches!(
            convert_owned::<_, _, NV12>(mono.clone()),
            Err(Error::UnimplementedConversion(PixFmt::Mono8, PixFmt::NV12))
        ));

        // NV12 as the source.
        let nv12: OImage<NV12> = OImage::new(4, 4, 6, vec![0u8; 6 * 6]).unwrap();
        let mut dest: OImage<RGB8> = OImage::zeros(4, 4, 12).unwrap();
        assert!(matches!(
            convert_into(&nv12, &mut dest),
            Err(Error::UnimplementedConversion(PixFmt::NV12, PixFmt::RGB8))
        ));
        let mut buf = [0u8; 6 * 6];
        assert!(matches!(
            convert_into(&nv12, &mut nv12_4x4(&mut buf)),
            Err(Error::UnimplementedConversion(PixFmt::NV12, PixFmt::NV12))
        ));
    }

    #[test]
    #[expect(deprecated, reason = "exercise empty NV12 destinations")]
    fn empty_nv12_writes_nothing() -> Result<()> {
        for (w, h) in [(0, 0), (0, 2), (2, 0)] {
            let src = OImage::<RGB8>::zeros(w, h, w as usize * 3).unwrap();
            let mut buf = [77; 4];
            let mut dest =
                ImageRefMut::<formats::pixel_format::NV12>::new(w, h, w as usize, &mut buf)
                    .unwrap();
            convert_into(&src, &mut dest)?;
            assert_eq!(buf, [77; 4]);
        }
        Ok(())
    }

    #[test]
    #[expect(deprecated, reason = "check the NV12 destination path")]
    fn empty_nv12_rejects_unsupported_input() {
        use formats::pixel_format::{Mono32f, NV12};
        for n in [0, 2] {
            let frame = OImage::<Mono32f>::zeros(n, n, 4 * n as usize).unwrap();
            let mut out = OImage::<NV12>::new(n, n, n as usize, vec![77; 6]).unwrap();
            assert!(matches!(
                convert_into(&frame, &mut out),
                Err(Error::UnimplementedConversion(PixFmt::Mono32f, _))
            ));
            assert_eq!(out.image_data(), &[77; 6]);
        }
    }

    #[test]
    #[expect(deprecated, reason = "NV12 luma is a supported input")]
    fn nv12_to_mono8_reads_only_luma() -> Result<()> {
        for stride in [4, 6] {
            let src = OImage::<formats::pixel_format::NV12>::new(
                4,
                4,
                stride,
                (0..(stride * 6) as u8).collect(),
            )
            .unwrap();
            let expected: Vec<_> = (0..4)
                .flat_map(|y| (0..4).map(move |x| (y * stride + x) as u8))
                .collect();
            let mut buf = [0xee; 19];
            let mut dst = ImageRefMut::<Mono8>::new(4, 4, 5, &mut buf).unwrap();
            convert_into(&src, &mut dst)?;
            for (row, pixels) in buf.chunks(5).zip(expected.as_chunks::<4>().0) {
                assert_eq!(&row[..4], pixels);
                assert!(row[4..].iter().all(|&b| b == 0xee));
            }
            assert_eq!(convert_ref::<_, Mono8>(&src)?.image_data(), expected);
            assert_eq!(convert_owned::<_, _, Mono8>(src)?.image_data(), expected);
        }
        Ok(())
    }

    #[test]
    // Test MONO8->YUV444->MONO8.
    fn test_mono8_yuv_roundtrip() -> Result<()> {
        let orig: OImage<formats::pixel_format::Mono8> =
            OImage::new(256, 1, 256, (0u8..=255u8).collect()).unwrap();
        let yuv = convert_ref::<_, formats::pixel_format::YUV444>(&orig)?;
        let actual = convert_ref::<_, formats::pixel_format::Mono8>(&yuv)?;
        assert_eq!(orig.image_data(), actual.image_data());
        Ok(())
    }

    #[test]
    fn encoders_ignore_trailing_bytes() -> Result<()> {
        fn check<F: PixelFormat>(stride: usize) -> Result<()> {
            let pixels = vec![42; 2 * stride];
            let mut backing = pixels.clone();
            backing.push(99);
            let exact = ImageRef::<F>::new(2, 2, stride, &pixels).unwrap();
            let view = ImageRef::<F>::new(2, 2, stride, &backing).unwrap();
            assert_eq!(frame_to_image(&view)?.as_bytes(), pixels);
            for opts in [EncoderOptions::Png, EncoderOptions::Jpeg(90)] {
                assert_eq!(
                    frame_to_encoded_buffer(&view, opts)?,
                    frame_to_encoded_buffer(&exact, opts)?
                );
            }
            Ok(())
        }
        check::<Mono8>(2)?;
        check::<RGB8>(6)
    }

    #[test]
    fn yuv422_requires_complete_pairs() -> Result<()> {
        use formats::pixel_format::YUV422;
        let odd = OImage::<YUV422>::zeros(3, 1, 6).unwrap();
        let mut dest = OImage::<RGB8>::new(3, 1, 9, vec![77; 9]).unwrap();
        assert!(matches!(
            convert_into(&odd, &mut dest),
            Err(Error::InvalidAllocatedBufferSize)
        ));
        assert_eq!(dest.image_data(), &[77; 9]);

        let pair = OImage::<YUV422>::new(2, 1, 4, vec![128, 10, 128, 20]).unwrap();
        let rgb = convert_ref::<_, RGB8>(&pair)?;
        assert_eq!(rgb.image_data(), &[10, 10, 10, 20, 20, 20]);
        Ok(())
    }

    #[test]
    #[expect(deprecated, reason = "exercise NV12 chroma block boundaries")]
    fn nv12_rejects_partial_chroma_blocks() {
        for (w, h) in [(3, 2), (2, 3), (3, 3)] {
            let rgb = OImage::<RGB8>::zeros(w, h, w as usize * 3).unwrap();
            let mono = OImage::<Mono8>::zeros(w, h, w as usize).unwrap();
            let mut buf = [77; 24];
            let mut dest =
                ImageRefMut::<formats::pixel_format::NV12>::new(w, h, 4, &mut buf).unwrap();
            assert!(matches!(
                convert_into(&rgb, &mut dest),
                Err(Error::InvalidAllocatedBufferSize)
            ));
            assert!(matches!(
                convert_into(&mono, &mut dest),
                Err(Error::InvalidAllocatedBufferSize)
            ));
            assert_eq!(buf, [77; 24]);
        }
    }

    #[test]
    fn checked_image_sizes() {
        assert_eq!(packed_stride(1 << 29, PixFmt::RGB8).unwrap(), 3 << 29);
        assert!(matches!(
            allocate_packed::<RGB8>(u32::MAX, u32::MAX),
            Err(Error::InvalidAllocatedBufferSize | Error::InvalidAllocatedBufferStride)
        ));
    }

    #[test]
    #[expect(deprecated, reason = "check NV12 plane bounds")]
    fn nv12_plane_sizes() -> Result<()> {
        let src = OImage::<Mono8>::zeros(2, 2, 2).unwrap();
        let mut buf = [77; 10];
        let mut dest = ImageBufferMutRef::new(&mut buf);
        assert!(matches!(
            encode_into_nv12_inner(&src, &mut dest, usize::MAX),
            Err(Error::InvalidAllocatedBufferSize)
        ));
        assert!(matches!(
            encode_into_nv12_inner(&src, &mut dest, usize::MAX / 2 + 1),
            Err(Error::InvalidAllocatedBufferSize)
        ));
        // Two full luma rows and one chroma row without final padding.
        let mut view = ImageRefMut::<formats::pixel_format::NV12>::new(2, 2, 4, &mut buf).unwrap();
        convert_into(&src, &mut view)?;
        assert_eq!(buf, [0, 0, 77, 77, 0, 0, 77, 77, 128, 128]);
        Ok(())
    }

    #[test]
    fn empty_bayer_returns_wrong_resolution() {
        use formats::pixel_format::BayerRG8;
        for (w, h) in [(0, 0), (0, 4), (4, 0)] {
            let frame = OImage::<BayerRG8>::zeros(w, h, w as usize).unwrap();
            assert!(matches!(
                convert_ref::<_, RGB8>(&frame),
                Err(Error::Bayer(wang_debayer::BayerError::WrongResolution))
            ));
            assert!(matches!(
                convert_ref::<_, Mono8>(&frame),
                Err(Error::Bayer(wang_debayer::BayerError::WrongResolution))
            ));
        }
    }

    #[test]
    fn yuv422_to_yuv444_preserves_samples_and_padding() -> Result<()> {
        use formats::pixel_format::{YUV422, YUV444};
        let src =
            ImageRef::<YUV422>::new(2, 2, 5, &[100, 100, 150, 180, 77, 255, 0, 128, 255]).unwrap();
        let mut data = [42; 13];
        let mut dst = ImageRefMut::<YUV444>::new(2, 2, 7, &mut data).unwrap();
        convert_into(&src, &mut dst)?;
        assert_eq!(
            data,
            [100, 100, 150, 180, 100, 150, 42, 0, 255, 128, 255, 255, 128]
        );

        let odd = OImage::<YUV422>::zeros(3, 1, 6).unwrap();
        assert!(matches!(
            convert_ref::<_, YUV444>(&odd),
            Err(Error::InvalidAllocatedBufferSize)
        ));
        Ok(())
    }

    // External implementations can report layouts that the built-in
    // constructors would reject.
    struct External<F> {
        stride: usize,
        data: Vec<u8>,
        fmt: std::marker::PhantomData<F>,
    }

    impl<F> External<F> {
        fn new(stride: usize, len: usize) -> Self {
            Self {
                stride,
                data: vec![77; len],
                fmt: std::marker::PhantomData,
            }
        }
    }

    impl<F> Stride for External<F> {
        fn stride(&self) -> usize {
            self.stride
        }
    }

    impl<F: PixelFormat> ImageData<F> for External<F> {
        fn width(&self) -> u32 {
            3
        }
        fn height(&self) -> u32 {
            2
        }
        fn buffer_ref(&self) -> ImageBufferRef<'_, F> {
            ImageBufferRef::new(&self.data)
        }
        fn buffer(self) -> ImageBuffer<F> {
            ImageBuffer::new(self.data)
        }
    }

    impl<F: PixelFormat> formats::ImageMutData<F> for External<F> {
        fn buffer_mut_ref(&mut self) -> ImageBufferMutRef<'_, F> {
            ImageBufferMutRef::new(&mut self.data)
        }
    }

    impl<F> From<External<F>> for Vec<u8> {
        fn from(frame: External<F>) -> Self {
            frame.data
        }
    }

    #[test]
    fn invalid_external_sources_return_errors() {
        let short = External::<Mono8>::new(2, 6);
        assert!(matches!(
            convert_ref::<_, RGB8>(&short),
            Err(Error::InvalidAllocatedBufferStride)
        ));
        assert!(matches!(
            convert_ref::<_, Mono8>(&short),
            Err(Error::InvalidAllocatedBufferStride)
        ));
        assert!(matches!(
            frame_to_image(&short),
            Err(Error::InvalidAllocatedBufferStride)
        ));
        assert!(matches!(
            convert_owned::<_, _, RGB8>(short),
            Err(Error::InvalidAllocatedBufferStride)
        ));
        let mut dest = OImage::<Mono8>::zeros(3, 2, 3).unwrap();
        for stride in [3, usize::MAX] {
            let truncated = External::<Mono8>::new(stride, 5);
            assert!(matches!(
                convert_into(&truncated, &mut dest),
                Err(Error::InvalidAllocatedBufferSize)
            ));
            assert_eq!(dest.image_data(), &[0; 6]);
        }
    }

    #[test]
    fn invalid_external_destinations_are_untouched() {
        let src = OImage::<Mono8>::zeros(3, 2, 3).unwrap();
        let mut short = External::<Mono8>::new(2, 6);
        assert!(matches!(
            convert_into(&src, &mut short),
            Err(Error::InvalidAllocatedBufferStride)
        ));
        assert_eq!(short.data, [77; 6]);
        let mut truncated = External::<formats::pixel_format::YUV444>::new(9, 17);
        assert!(matches!(
            convert_into(&src, &mut truncated),
            Err(Error::InvalidAllocatedBufferSize)
        ));
        assert_eq!(truncated.data, [77; 17]);
    }

    #[test]
    fn unknown_external_format_returns_invalid_input() {
        #[derive(Clone)]
        struct Unknown;
        impl PixelFormat for Unknown {}
        let src = External::<Unknown>::new(3, 6);
        assert!(matches!(convert_ref::<_, RGB8>(&src),
            Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::InvalidInput));
    }
}
