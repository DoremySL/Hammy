//! 公用帧预处理：黑帧纯色剔除、黑边裁剪、同点位去重、重编码（Python `batch_rename/preprocess.py` 对位）。

use std::collections::HashMap;
use std::io::Cursor;

use base64::Engine;
use jpeg_encoder::{ColorType, SamplingFactor};
use log::debug;
use zune_jpeg::JpegDecoder;

use crate::phash::{dhash_gray, ncc, resample_gray};
use crate::types::Frame;

/// 像素值低于此视为黑
pub const BAR_PIXEL: u8 = 20;
/// 全帧黑像素占比 ≥ 此值 → 黑帧
pub const BLACK_FRAME: f64 = 0.99;
/// 直方图峰值 ± 此 bin 内覆盖占比 ≥ FLAT_COVER → 纯色帧
pub const FLAT_SPAN: u32 = 2;
pub const FLAT_COVER: f64 = 0.99;
/// 行/列黑像素占比 ≥ 此值计为黑边
pub const BAR_RATIO: f64 = 0.99;
/// 每条边最多裁掉的比例
pub const BAR_MAX_TRIM: f64 = 0.45;
/// 重编码质量（无裁剪时原图直接复用，不经此路径）
pub const JPEG_QUALITY: u8 = 95;
/// 同点位去重：dhash 汉明距离上限 / NCC 下限
const _DEDUP_DHASH_MAX: u32 = 20;
const _DEDUP_NCC_MIN: f64 = 0.80;

/// PIL `convert("L")` 的定点灰度公式（RGB → u8）。
#[inline]
fn pil_luma(r: u8, g: u8, b: u8) -> u8 {
    let v = (r as u32 * 19595 + g as u32 * 38470 + b as u32 * 7471 + 0x8000) >> 16;
    v as u8
}

/// 解码 JPEG → (像素缓冲, 宽, 高, 灰度标记)。坏图返回 None。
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

/// 单帧签名化预处理：黑帧/纯色帧剔除 + 四边黑边裁剪 → `(输出 JPEG, dhash, 32×32 灰度签名)`（Python 对位 `preprocess_frame_signature`）。
pub fn preprocess_frame_signature(jpeg: &[u8]) -> Option<(Vec<u8>, u64, Vec<u8>)> {
    let (pix, w, h, is_luma) = decode_any(jpeg)?;
    let wh = w * h;
    // 灰度缓冲（RGB 现算 PIL 定点公式；灰度 JPEG 直接用原缓冲）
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
    // 一遍扫描：256 bin 直方图 + 行/列黑像素计数
    let mut hist = [0u32; 256];
    let mut rows_dark = vec![0usize; h];
    let mut cols_dark = vec![0usize; w];
    for (y, row) in gray.chunks_exact(w).enumerate() {
        for (x, &v) in row.iter().enumerate() {
            hist[v as usize] += 1;
            if v < BAR_PIXEL {
                rows_dark[y] += 1;
                cols_dark[x] += 1;
            }
        }
    }
    // 黑帧：灰度 < BAR_PIXEL 占比 ≥ 0.99（Python histogram()[:BAR_PIXEL] 求和）
    let dark_total: usize = rows_dark.iter().sum();
    if dark_total as f64 >= wh as f64 * BLACK_FRAME {
        return None;
    }
    // 纯色帧：峰值 bin ± FLAT_SPAN 覆盖 ≥ 0.99（Python max(range(256), key=hist) 平局取低 bin）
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
    let max_trim_h = h as f64 * BAR_MAX_TRIM;
    let max_trim_w = w as f64 * BAR_MAX_TRIM;
    let bar_rows = w as f64 * BAR_RATIO;
    let bar_cols = h as f64 * BAR_RATIO;
    let mut top: usize = 0;
    while (top as f64) < max_trim_h && (rows_dark[top] as f64) >= bar_rows {
        top += 1;
    }
    let mut bottom: usize = h;
    while ((h - bottom) as f64) < max_trim_h && (rows_dark[bottom - 1] as f64) >= bar_rows {
        bottom -= 1;
    }
    let mut left: usize = 0;
    while (left as f64) < max_trim_w && (cols_dark[left] as f64) >= bar_cols {
        left += 1;
    }
    let mut right: usize = w;
    while ((w - right) as f64) < max_trim_w && (cols_dark[right - 1] as f64) >= bar_cols {
        right -= 1;
    }
    let cropped = !(left == 0 && top == 0 && right == w && bottom == h);
    let (out, content, cw, ch) = if cropped {
        let cw = right.saturating_sub(left);
        let ch = bottom.saturating_sub(top);
        if cw == 0 || ch == 0 {
            return None;
        }
        let mut buf = Cursor::new(Vec::new());
        let mut enc = jpeg_encoder::Encoder::new(&mut buf, JPEG_QUALITY);
        enc.set_sampling_factor(SamplingFactor::F_1_1);
        if is_luma {
            // PIL 对 L 模式原样保存为灰度 JPEG
            let mut crop = Vec::with_capacity(cw * ch);
            for y in top..bottom {
                crop.extend_from_slice(&pix[y * w + left..y * w + right]);
            }
            enc.encode(&crop, cw as u16, ch as u16, ColorType::Luma)
                .ok()?;
        } else {
            // 裁剪取色复用已解码像素（Python 对位 im.crop；RGB 重编码）
            let mut crop = Vec::with_capacity(cw * ch * 3);
            for y in top..bottom {
                let row = &pix[y * w * 3..(y + 1) * w * 3];
                for x in left..right {
                    crop.extend_from_slice(&row[x * 3..x * 3 + 3]);
                }
            }
            enc.encode(&crop, cw as u16, ch as u16, ColorType::Rgb)
                .ok()?;
        }
        // 裁剪后灰度提取为连续缓冲（行主序 cw×ch）
        let mut gray_crop = Vec::with_capacity(cw * ch);
        for y in top..bottom {
            gray_crop.extend_from_slice(&gray[y * w + left..y * w + right]);
        }
        (buf.into_inner(), gray_crop, cw, ch)
    } else {
        // 无裁剪：原图直接复用（Python 同样跳过重编码）
        (jpeg.to_vec(), gray.into_owned(), w, h)
    };
    // 指纹签名基于裁剪后灰度：dhash 用 9×8，NCC 用 32×32
    let dhash_in = resample_gray(&content, cw, ch, 9, 8);
    let dhash = dhash_gray(&dhash_in);
    let sig = resample_gray(&content, cw, ch, 32, 32);
    Some((out, dhash, sig))
}

/// 同点位相似帧去重：dhash 汉明 ≤ 上限且 NCC ≥ 下限仅保留首个（Python 对位 `_dedup_point_frames`）。
fn _dedup_point_frames(items: Vec<(Frame, u64, Vec<u8>)>) -> Vec<Frame> {
    let total = items.len();
    let mut kept: Vec<(Frame, u64, Vec<u8>)> = Vec::new();
    let mut by_point: HashMap<i64, Vec<(u64, Vec<u8>)>> = HashMap::new();
    for (frame, dh, sig) in items {
        let dup = by_point.get(&frame.point_index).is_some_and(|prev| {
            prev.iter().any(|(h, s)| {
                (dh ^ h).count_ones() <= _DEDUP_DHASH_MAX && ncc(&sig, s) >= _DEDUP_NCC_MIN
            })
        });
        if dup {
            continue;
        }
        by_point
            .entry(frame.point_index)
            .or_default()
            .push((dh, sig.clone()));
        kept.push((frame, dh, sig));
    }
    if kept.len() != total {
        debug!("同点位相似去重: {total} -> {}", kept.len());
    }
    kept.into_iter().map(|(f, _, _)| f).collect()
}

/// 批量预处理：逐帧签名化（分片并行）→ 同点位去重（顺序敏感，单线程）；Python 对位 `preprocess_frames`。
pub fn preprocess_frames(frames: Vec<Frame>) -> Vec<Frame> {
    const _PREPROCESS_CONCURRENCY: usize = 3;
    let mut items: Vec<(Frame, u64, Vec<u8>)> = Vec::with_capacity(frames.len());
    let n = frames.len();
    if n < 2 {
        items.extend(frames.iter().filter_map(signature_one));
    } else {
        let workers = _PREPROCESS_CONCURRENCY.min(n);
        let chunk = n.div_ceil(workers);
        let outs: Vec<Vec<(Frame, u64, Vec<u8>)>> = std::thread::scope(|s| {
            let handles: Vec<_> = frames
                .chunks(chunk)
                .map(|c| s.spawn(|| c.iter().filter_map(signature_one).collect::<Vec<_>>()))
                .collect();
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        items.extend(outs.into_iter().flatten());
    }
    _dedup_point_frames(items)
}

/// 单帧：b64 解码 → 签名化预处理 →（新 JPEG, dhash, sig）。
fn signature_one(f: &Frame) -> Option<(Frame, u64, Vec<u8>)> {
    let Ok(raw) = base64::engine::general_purpose::STANDARD.decode(&f.b64) else {
        return None;
    };
    let (done, dh, sig) = preprocess_frame_signature(&raw)?;
    Some((
        Frame {
            b64: base64::engine::general_purpose::STANDARD.encode(&done),
            ..f.clone()
        },
        dh,
        sig,
    ))
}

/// PIL `thumbnail((max_side, max_side), BILINEAR)` + `save(JPEG, quality=80)` 对位；坏图返回 None。
pub fn thumbnail_jpeg(jpeg: &[u8], max_side: u32) -> Option<Vec<u8>> {
    let mut decoder = JpegDecoder::new(Cursor::new(jpeg));
    decoder.decode_headers().ok()?;
    let meta = decoder.info()?;
    let (w, h) = (meta.width as usize, meta.height as usize);
    if w == 0 || h == 0 {
        return None;
    }
    let max_side = max_side as usize;
    // PIL: 仅缩小；两维均 ≤ max_side 时原样复用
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
    let aspect = w as f64 / h as f64;
    let (nx, ny) = if 1.0 >= aspect {
        (round_half_up(max_side as f64 * aspect) as usize, max_side)
    } else {
        (max_side, round_half_up(max_side as f64 / aspect) as usize)
    };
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

/// PIL `_img_round`（floor(f + 0.5)）。
fn round_half_up(f: f64) -> f64 {
    (f + 0.5).floor()
}

/// 双线性缩放（缩略图路径；中心映射 + 4 采样点，历史实现保持不变）。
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

    /// 噪声像素（直方图分散，不触发纯色剔除）。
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
        assert!(preprocess_frame_signature(&solid(64, 64, [0, 0, 0])).is_none());
    }

    #[test]
    fn solid_color_frame_dropped() {
        for rgb in [[255u8, 255, 255], [255, 0, 0], [128, 128, 128]] {
            assert!(
                preprocess_frame_signature(&solid(64, 36, rgb)).is_none(),
                "solid {rgb:?} 应被剔除"
            );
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
        assert!(preprocess_frame_signature(&jpg).is_some());
    }

    #[test]
    fn bad_frame_dropped() {
        assert!(preprocess_frame_signature(b"not a jpeg").is_none());
        assert!(preprocess_frame_signature(b"").is_none());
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
        let (out, _, sig) = preprocess_frame_signature(&jpg).unwrap();
        let mut dec = JpegDecoder::new(Cursor::new(&out[..]));
        let _ = dec.decode().unwrap();
        let meta = dec.info().unwrap();
        assert!(
            meta.height <= h - 16 && meta.height >= h - 24,
            "h: {}",
            meta.height
        );
        assert_eq!(meta.width, w);
        assert_eq!(sig.len(), 32 * 32);
    }

    #[test]
    fn clean_frame_no_reencode() {
        let raw = noise(64, 64, 0);
        let (out, _, _) = preprocess_frame_signature(&raw).unwrap();
        assert_eq!(out, raw);
    }

    #[test]
    fn idempotent() {
        let (w, h) = (672u16, 378u16);
        let mut px = noise_px(w, h, 1);
        let (w, h) = (672u16, 378u16);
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
        let (once, _, _) = preprocess_frame_signature(&jpg).unwrap();
        let (twice, _, _) = preprocess_frame_signature(&once).unwrap();
        assert_eq!(once, twice);
    }

    #[test]
    fn signature_hashes_after_crop() {
        // 内容带对齐 16px（JPEG MCU 边界），保证两路灰度一致
        let plain = preprocess_frame_signature(&noise(320, 112, 2));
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
        let boxed = preprocess_frame_signature(&encode_rgb(&px, w, h, 95));
        let (_, _, p_sig) = plain.unwrap();
        let (_, _, b_sig) = boxed.unwrap();
        assert!(ncc(&p_sig, &b_sig) >= 0.98, "ncc: {}", ncc(&p_sig, &b_sig));
    }

    #[test]
    fn dedup_same_point_similar_dropped_cross_point_kept() {
        let f = |ts: f64, pi: i64| Frame {
            ts,
            b64: String::new(),
            point_index: pi,
        };
        let sig = vec![10u8; 1024];
        let items = vec![
            (f(0.0, 0), 0u64, sig.clone()),
            (f(1.0, 0), 0, sig.clone()),
            (f(2.0, 1), 0, sig),
        ];
        let out = _dedup_point_frames(items);
        assert_eq!(out.iter().map(|f| f.ts).collect::<Vec<_>>(), vec![0.0, 2.0]);
    }

    #[test]
    fn dedup_dhash_prefilter_keeps_distinct() {
        let f = |ts: f64, pi: i64| Frame {
            ts,
            b64: String::new(),
            point_index: pi,
        };
        let sig = vec![10u8; 1024];
        let items = vec![(f(0.0, 0), 0u64, sig.clone()), (f(1.0, 0), u64::MAX, sig)];
        assert_eq!(_dedup_point_frames(items).len(), 2);
    }

    #[test]
    fn preprocess_frames_dedups_identical_same_point() {
        let a = noise(320, 180, 3);
        let b = noise(320, 180, 4);
        let frame = |ts: f64, pi: i64, jpg: &[u8]| Frame {
            ts,
            b64: base64::engine::general_purpose::STANDARD.encode(jpg),
            point_index: pi,
        };
        let frames = vec![
            frame(0.0, 0, &a),
            frame(1.0, 0, &a),
            frame(2.0, 0, &b),
            frame(3.0, 1, &a),
        ];
        let out = preprocess_frames(frames);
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
