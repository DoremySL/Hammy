//! 公用帧预处理：黑帧纯色剔除、黑边裁剪、缩放、同点位去重。

use std::collections::HashMap;
use std::io::Cursor;

use base64::Engine;
use jpeg_encoder::{ColorType, SamplingFactor};
use log::debug;
use zune_jpeg::JpegDecoder;

use crate::phash::{dhash_gray, ncc, resample_gray, resample_hamming};
use crate::types::Frame;

pub type RawFrame = (f64, Vec<u8>, i64);
type SignedFrame = (f64, Vec<u8>, i64, u64, Vec<u8>);

pub const BAR_PIXEL: u8 = 20;
pub const BLACK_FRAME: f64 = 0.99;
pub const FLAT_SPAN: u32 = 2;
pub const FLAT_COVER: f64 = 0.99;
pub const BAR_RATIO: f64 = 0.99;
pub const BAR_MAX_TRIM: f64 = 0.45;
pub const JPEG_QUALITY: u8 = 95;
const _DEDUP_DHASH_MAX: u32 = 20;
const _DEDUP_NCC_MIN: f64 = 0.80;

#[inline]
fn pil_luma(r: u8, g: u8, b: u8) -> u8 {
    let v = (r as u32 * 19595 + g as u32 * 38470 + b as u32 * 7471 + 0x8000) >> 16;
    v as u8
}

/// 解码 JPEG 为 (像素, 宽, 高, 灰度标记)。
fn decode_any(jpeg: &[u8]) -> Option<(Vec<u8>, usize, usize, bool)> {
    let mut decoder = JpegDecoder::new(Cursor::new(jpeg));
    let pix = decoder.decode().ok()?;
    let info = decoder.info()?;
    let (w, h) = (info.width as usize, info.height as usize);
    if w == 0 || h == 0 {
        return None;
    }
    let comps = info.components;
    let is_luma = match pix.len() {
        l if l == w * h && comps == 1 => true,
        l if l == w * h * 3 => false,
        _ => return None,
    };
    Some((pix, w, h, is_luma))
}

/// 扫描四边黑边并返回裁剪框 (left, top, right, bottom)。
fn trim_bars(gray: &[u8], w: usize, h: usize) -> (usize, usize, usize, usize) {
    let row_thr = w as f64 * BAR_RATIO;
    let col_thr = h as f64 * BAR_RATIO;
    let max_y = h as f64 * BAR_MAX_TRIM;
    let max_x = w as f64 * BAR_MAX_TRIM;

    let row_is_dark = |y: usize| -> bool {
        let dark = gray[y * w..(y + 1) * w]
            .iter()
            .filter(|&&v| v < BAR_PIXEL)
            .count();
        dark as f64 >= row_thr
    };
    let col_is_dark = |x: usize| -> bool {
        let dark = (0..h).filter(|&y| gray[y * w + x] < BAR_PIXEL).count();
        dark as f64 >= col_thr
    };

    let mut top = 0usize;
    while (top as f64) < max_y && row_is_dark(top) {
        top += 1;
    }
    let mut bottom = h;
    while ((h - bottom) as f64) < max_y && row_is_dark(bottom - 1) {
        bottom -= 1;
    }
    let mut left = 0usize;
    while (left as f64) < max_x && col_is_dark(left) {
        left += 1;
    }
    let mut right = w;
    while ((w - right) as f64) < max_x && col_is_dark(right - 1) {
        right -= 1;
    }
    (left, top, right, bottom)
}

/// 按长边上限计算等比缩小尺寸（PIL thumbnail 舍入口径）。
fn fit_size(w: usize, h: usize, max_side: usize) -> (usize, usize) {
    let aspect = w as f64 / h as f64;
    if 1.0 >= aspect {
        ((round_half_up(max_side as f64 * aspect) as usize).max(1), max_side)
    } else {
        (max_side, (round_half_up(max_side as f64 / aspect) as usize).max(1))
    }
}

/// 单帧预处理并返回 (JPEG, dhash, 32×32 灰度签名)。
pub fn preprocess_frame_signature(
    jpeg: &[u8],
    max_side: Option<u32>,
) -> Option<(Vec<u8>, u64, Vec<u8>)> {
    let (pix, w, h, is_luma) = decode_any(jpeg)?;
    let wh = w * h;
    let gray: std::borrow::Cow<[u8]> = if is_luma {
        std::borrow::Cow::Borrowed(&pix)
    } else {
        std::borrow::Cow::Owned(
            pix.as_chunks::<3>()
                .0
                .iter()
                .map(|c| pil_luma(c[0], c[1], c[2]))
                .collect(),
        )
    };
    let mut hist = [0u32; 256];
    for &v in gray.iter() {
        hist[v as usize] += 1;
    }
    let dark_total: u32 = hist[..BAR_PIXEL as usize].iter().sum();
    if dark_total as f64 >= wh as f64 * BLACK_FRAME {
        return None;
    }
    let mut peak = 0usize;
    for i in 1..256 {
        if hist[i] > hist[peak] {
            peak = i;
        }
    }
    let lo = peak.saturating_sub(FLAT_SPAN as usize);
    let hi = 256usize.min(peak + FLAT_SPAN as usize + 1);
    let flat_total: u32 = hist[lo..hi].iter().sum();
    if flat_total as f64 >= wh as f64 * FLAT_COVER {
        return None;
    }

    let (left, top, right, bottom) = trim_bars(&gray, w, h);
    let cropped = !(left == 0 && top == 0 && right == w && bottom == h);
    let cw = right.saturating_sub(left);
    let ch = bottom.saturating_sub(top);
    if cw == 0 || ch == 0 {
        return None;
    }
    let need_resize = max_side.is_some_and(|ms| cw.max(ch) > ms as usize);

    let (out, content) = if !cropped && !need_resize {
        (jpeg.to_vec(), gray.into_owned())
    } else {
        let channels = if is_luma { 1 } else { 3 };
        let src_pix: std::borrow::Cow<[u8]> = if cropped {
            let mut crop = Vec::with_capacity(cw * ch * channels);
            for y in top..bottom {
                let row_start = (y * w + left) * channels;
                crop.extend_from_slice(&pix[row_start..row_start + cw * channels]);
            }
            std::borrow::Cow::Owned(crop)
        } else {
            std::borrow::Cow::Borrowed(&pix)
        };
        let (enc_pix, ew, eh) = if let Some(ms) = max_side.filter(|_| need_resize) {
            let (nw, nh) = fit_size(cw, ch, ms as usize);
            (
                std::borrow::Cow::Owned(resample_hamming(&src_pix, cw, ch, nw, nh, channels)),
                nw,
                nh,
            )
        } else {
            (src_pix, cw, ch)
        };
        let mut buf = Cursor::new(Vec::new());
        let mut enc = jpeg_encoder::Encoder::new(&mut buf, JPEG_QUALITY);
        enc.set_sampling_factor(SamplingFactor::F_1_1);
        let color = if is_luma { ColorType::Luma } else { ColorType::Rgb };
        enc.encode(&enc_pix, ew as u16, eh as u16, color).ok()?;
        let content = if cropped {
            let mut gray_crop = Vec::with_capacity(cw * ch);
            for y in top..bottom {
                gray_crop.extend_from_slice(&gray[y * w + left..y * w + right]);
            }
            gray_crop
        } else {
            gray.into_owned()
        };
        (buf.into_inner(), content)
    };

    let dhash_in = resample_gray(&content, cw, ch, 9, 8);
    let dhash = dhash_gray(&dhash_in);
    let sig = resample_gray(&content, cw, ch, 32, 32);
    Some((out, dhash, sig))
}

/// 同点位相似帧去重并编码为 Frame。
fn _dedup_point_frames(items: Vec<SignedFrame>) -> Vec<Frame> {
    let total = items.len();
    let mut kept: Vec<Frame> = Vec::new();
    let mut by_point: HashMap<i64, Vec<(u64, Vec<u8>)>> = HashMap::new();
    for (ts, jpeg, pi, dh, sig) in items {
        let dup = by_point.get(&pi).is_some_and(|prev| {
            prev.iter().any(|(h, s)| {
                (dh ^ h).count_ones() <= _DEDUP_DHASH_MAX && ncc(&sig, s) >= _DEDUP_NCC_MIN
            })
        });
        if dup {
            continue;
        }
        by_point.entry(pi).or_default().push((dh, sig));
        kept.push(Frame {
            ts,
            b64: base64::engine::general_purpose::STANDARD.encode(&jpeg),
            point_index: pi,
        });
    }
    if kept.len() != total {
        debug!("同点位相似去重: {total} -> {}", kept.len());
    }
    kept
}

/// 批量帧预处理：滤帧、裁边、缩放、同点位去重。
pub fn preprocess_frames(frames: Vec<RawFrame>, max_side: Option<u32>) -> Vec<Frame> {
    const _PREPROCESS_CONCURRENCY: usize = 3;
    let mut items: Vec<SignedFrame> = Vec::with_capacity(frames.len());
    let n = frames.len();
    if n < 2 {
        items.extend(frames.iter().filter_map(|f| signature_one(f, max_side)));
    } else {
        let workers = _PREPROCESS_CONCURRENCY.min(n);
        let chunk = n.div_ceil(workers);
        let outs: Vec<Vec<SignedFrame>> = std::thread::scope(|s| {
            let handles: Vec<_> = frames
                .chunks(chunk)
                .map(|c| {
                    s.spawn(move || {
                        c.iter()
                            .filter_map(|f| signature_one(f, max_side))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        items.extend(outs.into_iter().flatten());
    }
    _dedup_point_frames(items)
}

fn signature_one(f: &RawFrame, max_side: Option<u32>) -> Option<SignedFrame> {
    let (done, dh, sig) = preprocess_frame_signature(&f.1, max_side)?;
    Some((f.0, done, f.2, dh, sig))
}

/// 缩略图等比缩小并编码为 JPEG（quality=80）。
pub fn thumbnail_jpeg(jpeg: &[u8], max_side: u32) -> Option<Vec<u8>> {
    let mut decoder = JpegDecoder::new(Cursor::new(jpeg));
    decoder.decode_headers().ok()?;
    let meta = decoder.info()?;
    let (w, h) = (meta.width as usize, meta.height as usize);
    if w == 0 || h == 0 {
        return None;
    }
    let max_side = max_side as usize;
    if max_side >= w && max_side >= h {
        return Some(jpeg.to_vec());
    }
    let pix = decoder.decode().ok()?;
    let comps = meta.components;
    let is_luma = match pix.len() {
        l if l == w * h && comps == 1 => true,
        l if l == w * h * 3 => false,
        _ => return None,
    };
    let rgb: Vec<u8> = if is_luma {
        pix.iter().flat_map(|&v| [v, v, v]).collect()
    } else {
        pix
    };
    let (nx, ny) = fit_size(w, h, max_side);
    let resized = if nx == w && ny == h {
        rgb
    } else {
        resize_bilinear(&rgb, w, h, nx, ny)
    };
    let mut buf = Cursor::new(Vec::new());
    let enc = jpeg_encoder::Encoder::new(&mut buf, 80);
    enc.encode(&resized, nx as u16, ny as u16, ColorType::Rgb)
        .ok()?;
    Some(buf.into_inner())
}

fn round_half_up(f: f64) -> f64 {
    (f + 0.5).floor()
}

fn resize_bilinear(src: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    let mut out = vec![0u8; nw * nh * 3];
    let sx = w as f64 / nw as f64;
    let sy = h as f64 / nh as f64;
    for y in 0..nh {
        let fy = ((y as f64 + 0.5) * sy - 0.5).max(0.0);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let dy = fy - y0 as f64;
        for x in 0..nw {
            let fx = ((x as f64 + 0.5) * sx - 0.5).max(0.0);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let dx = fx - x0 as f64;
            let i00 = (y0 * w + x0) * 3;
            let i01 = (y0 * w + x1) * 3;
            let i10 = (y1 * w + x0) * 3;
            let i11 = (y1 * w + x1) * 3;
            for c in 0..3 {
                let a = src[i00 + c] as f64 * (1.0 - dx) + src[i01 + c] as f64 * dx;
                let b = src[i10 + c] as f64 * (1.0 - dx) + src[i11 + c] as f64 * dx;
                let v = a * (1.0 - dy) + b * dy;
                out[(y * nw + x) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_rgb(px: &[u8], w: u16, h: u16, quality: u8) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        let enc = jpeg_encoder::Encoder::new(&mut buf, quality);
        enc.encode(px, w, h, ColorType::Rgb).unwrap();
        buf.into_inner()
    }

    fn solid(w: u16, h: u16, rgb: [u8; 3]) -> Vec<u8> {
        let mut px = Vec::with_capacity(w as usize * h as usize * 3);
        for _ in 0..(w as usize * h as usize) {
            px.extend_from_slice(&rgb);
        }
        encode_rgb(&px, w, h, 90)
    }

    fn noise_px(w: u16, h: u16, seed: u32) -> Vec<u8> {
        let mut px = Vec::with_capacity(w as usize * h as usize * 3);
        for i in 0..(w as usize * h as usize) {
            let v = ((i as u32 * 37 + seed) % 200 + 30) as u8;
            px.extend_from_slice(&[v, v.wrapping_add(7), v.wrapping_add(13)]);
        }
        px
    }

    fn noise(w: u16, h: u16, seed: u32) -> Vec<u8> {
        encode_rgb(&noise_px(w, h, seed), w, h, 95)
    }

    #[test]
    fn black_frame_dropped() {
        assert!(preprocess_frame_signature(&solid(64, 64, [0, 0, 0]), None).is_none());
    }

    #[test]
    fn solid_color_frame_dropped() {
        for rgb in [[255u8, 255, 255], [255, 0, 0], [128, 128, 128]] {
            assert!(preprocess_frame_signature(&solid(64, 36, rgb), None).is_none());
        }
    }

    #[test]
    fn nearly_solid_frame_kept() {
        let (w, h) = (320u16, 180u16);
        let mut px = vec![80u8; w as usize * h as usize * 3];
        for y in 0..90 {
            for x in 0..w as usize {
                let i = (y * w as usize + x) * 3;
                px[i] = 250;
                px[i + 1] = 250;
                px[i + 2] = 250;
            }
        }
        let jpg = encode_rgb(&px, w, h, 95);
        assert!(preprocess_frame_signature(&jpg, None).is_some());
    }

    #[test]
    fn bad_frame_dropped() {
        assert!(preprocess_frame_signature(b"not a jpeg", None).is_none());
        assert!(preprocess_frame_signature(b"", None).is_none());
    }

    #[test]
    fn bars_trimmed() {
        let (w, h) = (64u16, 64u16);
        let mut px = vec![0u8; w as usize * h as usize * 3];
        for y in 10..54 {
            for x in 0..w as usize {
                let i = (y * w as usize + x) * 3;
                px[i] = 200;
                px[i + 1] = 200;
                px[i + 2] = 200;
            }
        }
        let jpg = encode_rgb(&px, w, h, 92);
        let (out, _, sig) = preprocess_frame_signature(&jpg, None).unwrap();
        let mut dec = JpegDecoder::new(Cursor::new(&out[..]));
        let _ = dec.decode().unwrap();
        let meta = dec.info().unwrap();
        assert!(meta.height <= h - 16 && meta.height >= h - 24);
        assert_eq!(meta.width, w);
        assert_eq!(sig.len(), 32 * 32);
    }

    #[test]
    fn pillarbox_crop_keeps_full_max_side() {
        let (w, h) = (1195u16, 672u16);
        let mut px = vec![0u8; w as usize * h as usize * 3];
        let content = noise_px(378, 672, 9);
        for y in 0..h as usize {
            let src = &content[y * 378 * 3..(y + 1) * 378 * 3];
            let dst = &mut px[(y * w as usize + 408) * 3..(y * w as usize + 408 + 378) * 3];
            dst.copy_from_slice(src);
        }
        let (out, _, _) = preprocess_frame_signature(&encode_rgb(&px, w, h, 95), Some(672)).unwrap();
        let mut dec = JpegDecoder::new(Cursor::new(&out[..]));
        let _ = dec.decode().unwrap();
        let meta = dec.info().unwrap();
        assert_eq!(meta.height, 672);
        assert!((370..=386).contains(&meta.width));
    }

    #[test]
    fn oversize_clean_frame_resized() {
        let (out, _, _) = preprocess_frame_signature(&noise(1195, 672, 5), Some(672)).unwrap();
        let mut dec = JpegDecoder::new(Cursor::new(&out[..]));
        let _ = dec.decode().unwrap();
        let meta = dec.info().unwrap();
        assert_eq!(meta.width, 672);
        assert_eq!(meta.height, 378);
    }

    #[test]
    fn clean_frame_no_reencode() {
        let raw = noise(64, 64, 0);
        let (out, _, _) = preprocess_frame_signature(&raw, Some(672)).unwrap();
        assert_eq!(out, raw);
    }

    #[test]
    fn idempotent() {
        let (w, h) = (672u16, 378u16);
        let mut px = noise_px(w, h, 1);
        for y in 0..95 {
            for x in 0..w as usize {
                let i = (y * w as usize + x) * 3;
                px[i] = 0;
                px[i + 1] = 0;
                px[i + 2] = 0;
            }
        }
        for y in 283..h as usize {
            for x in 0..w as usize {
                let i = (y * w as usize + x) * 3;
                px[i] = 0;
                px[i + 1] = 0;
                px[i + 2] = 0;
            }
        }
        let jpg = encode_rgb(&px, w, h, 92);
        let (once, _, _) = preprocess_frame_signature(&jpg, Some(672)).unwrap();
        let (twice, _, _) = preprocess_frame_signature(&once, Some(672)).unwrap();
        assert_eq!(once, twice);
    }

    #[test]
    fn signature_hashes_after_crop() {
        let plain = preprocess_frame_signature(&noise(320, 112, 2), None);
        let (w, h) = (320u16, 240u16);
        let mut px = vec![0u8; w as usize * h as usize * 3];
        let content = noise_px(320, 112, 2);
        for y in 64..176 {
            for x in 0..320usize {
                let si = ((y - 64) * 320 + x) * 3;
                let di = (y * 320 + x) * 3;
                px[di..di + 3].copy_from_slice(&content[si..si + 3]);
            }
        }
        let boxed = preprocess_frame_signature(&encode_rgb(&px, w, h, 95), None);
        let (_, _, p_sig) = plain.unwrap();
        let (_, _, b_sig) = boxed.unwrap();
        assert!(ncc(&p_sig, &b_sig) >= 0.98);
    }

    #[test]
    fn dedup_same_point_similar_dropped_cross_point_kept() {
        let sig = vec![10u8; 1024];
        let items = vec![
            (0.0, b"a".to_vec(), 0, 0u64, sig.clone()),
            (1.0, b"b".to_vec(), 0, 0, sig.clone()),
            (2.0, b"c".to_vec(), 1, 0, sig),
        ];
        let out = _dedup_point_frames(items);
        assert_eq!(out.iter().map(|f| f.ts).collect::<Vec<_>>(), vec![0.0, 2.0]);
    }

    #[test]
    fn dedup_dhash_prefilter_keeps_distinct() {
        let sig = vec![10u8; 1024];
        let items = vec![
            (0.0, b"a".to_vec(), 0, 0u64, sig.clone()),
            (1.0, b"b".to_vec(), 0, u64::MAX, sig),
        ];
        assert_eq!(_dedup_point_frames(items).len(), 2);
    }

    #[test]
    fn preprocess_frames_dedups_identical_same_point() {
        let a = noise(320, 180, 3);
        let (w, h) = (320u16, 180u16);
        let mut px_b = Vec::with_capacity(w as usize * h as usize * 3);
        for y in 0..h as usize {
            for x in 0..w as usize {
                let v = if (x / 40 + y / 30) % 2 == 0 { 220u8 } else { 40u8 };
                px_b.extend_from_slice(&[v, v, v]);
            }
        }
        let b = encode_rgb(&px_b, w, h, 95);
        let frames = vec![
            (0.0, a.clone(), 0),
            (1.0, a.clone(), 0),
            (2.0, b, 0),
            (3.0, a, 1),
        ];
        let out = preprocess_frames(frames, None);
        assert_eq!(
            out.iter().map(|f| f.ts).collect::<Vec<_>>(),
            vec![0.0, 2.0, 3.0]
        );
    }

    #[test]
    fn thumbnail_small_passthrough_original_bytes() {
        let jpg = solid(64, 48, [120, 130, 140]);
        let out = thumbnail_jpeg(&jpg, 320).unwrap();
        assert_eq!(out, jpg);
        assert!(thumbnail_jpeg(b"not a jpeg", 320).is_none());
    }

    #[test]
    fn thumbnail_downscale_semantics_unchanged() {
        let jpg = solid(640, 480, [150, 150, 150]);
        let out = thumbnail_jpeg(&jpg, 320).unwrap();
        let mut dec = JpegDecoder::new(Cursor::new(&out[..]));
        let _ = dec.decode().unwrap();
        let meta = dec.info().unwrap();
        assert_eq!(meta.width, 320);
        assert_eq!(meta.height, 240);
    }
}
