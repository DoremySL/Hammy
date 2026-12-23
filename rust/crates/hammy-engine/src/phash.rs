//! 感知哈希、灰度相关性与图像重采样。

/// 9x8 灰度行内相邻列差 → 64 位哈希。
pub fn dhash_gray(b: &[u8]) -> u64 {
    let mut h = 0u64;
    for row in 0..8 {
        let o = row * 9;
        for col in 0..8 {
            if b[o + col] > b[o + col + 1] {
                h |= 1 << (row * 8 + col);
            }
        }
    }
    h
}

/// 灰度签名归一化互相关（NCC）。
pub fn ncc(a: &[u8], b: &[u8]) -> f64 {
    let ma = a.iter().map(|v| *v as f64).sum::<f64>() / a.len() as f64;
    let mb = b.iter().map(|v| *v as f64).sum::<f64>() / b.len() as f64;
    let mut num = 0.0f64;
    let mut da = 0.0f64;
    let mut db = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let dx = *x as f64 - ma;
        let dy = *y as f64 - mb;
        num += dx * dy;
        da += dx * dx;
        db += dy * dy;
    }
    if da <= 0.0 || db <= 0.0 {
        return if a == b { 1.0 } else { 0.0 };
    }
    num / (da * db).sqrt()
}

#[derive(Clone, Copy)]
enum Filter {
    Box,
    Hamming,
}

impl Filter {
    fn support(self) -> f64 {
        match self {
            Filter::Box => 0.5,
            Filter::Hamming => 1.0,
        }
    }

    fn eval(self, x: f64) -> f64 {
        match self {
            Filter::Box => {
                if x > -0.5 && x <= 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
            Filter::Hamming => {
                let x = x.abs();
                if x == 0.0 {
                    1.0
                } else if x >= 1.0 {
                    0.0
                } else {
                    let t = x * std::f64::consts::PI;
                    t.sin() / t * (0.54 + 0.46 * t.cos())
                }
            }
        }
    }
}

/// 灰度 BOX 重采样（PIL `Image.BOX` 对位）。
pub fn resample_gray(src: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    resample_image(src, w, h, nw, nh, 1, Filter::Box)
}

/// 多通道 HAMMING 重采样（PIL `Image.HAMMING` 对位）。
pub fn resample_hamming(
    src: &[u8],
    w: usize,
    h: usize,
    nw: usize,
    nh: usize,
    channels: usize,
) -> Vec<u8> {
    resample_image(src, w, h, nw, nh, channels, Filter::Hamming)
}

fn resample_image(
    src: &[u8],
    w: usize,
    h: usize,
    nw: usize,
    nh: usize,
    channels: usize,
    filter: Filter,
) -> Vec<u8> {
    if w == 0 || h == 0 || nw == 0 || nh == 0 || channels == 0 {
        return Vec::new();
    }
    if w == nw && h == nh {
        return src.to_vec();
    }
    if h > w * 100 && nh < h {
        let v = resample_vertical(src, w, h, nh, channels, filter);
        return resample_horizontal(&v, w, nh, nw, channels, filter);
    }
    let tmp = resample_horizontal(src, w, h, nw, channels, filter);
    resample_vertical(&tmp, nw, h, nh, channels, filter)
}

const PRECISION_BITS: i32 = 22;
const COEF_ONE: f64 = 4194304.0;
const ROUND_INIT: i32 = 1 << 21;

fn compute_coeffs(in_len: usize, out_len: usize, filter: Filter) -> Vec<(usize, Vec<i32>)> {
    let scale = in_len as f64 / out_len as f64;
    let filterscale = scale.max(1.0);
    let support = filter.support() * filterscale;
    let inv_filterscale = 1.0 / filterscale;
    let mut out = Vec::with_capacity(out_len);
    for xx in 0..out_len {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as isize).max(0);
        let xmax = ((center + support + 0.5) as isize).min(in_len as isize);
        let cnt = (xmax - xmin).max(0) as usize;
        let mut wts = Vec::with_capacity(cnt);
        let mut ww = 0.0f64;
        for x in 0..cnt {
            let w = filter.eval((x as f64 + xmin as f64 - center + 0.5) * inv_filterscale);
            wts.push(w);
            ww += w;
        }
        if ww != 0.0 {
            for w in &mut wts {
                *w /= ww;
            }
        }
        let ks = wts
            .iter()
            .map(|&w| {
                if w < 0.0 {
                    (-0.5 + w * COEF_ONE) as i32
                } else {
                    (0.5 + w * COEF_ONE) as i32
                }
            })
            .collect();
        out.push((xmin as usize, ks));
    }
    out
}

#[inline]
fn clip8(ss: i32) -> u8 {
    (ss >> PRECISION_BITS).clamp(0, 255) as u8
}

fn resample_horizontal(
    src: &[u8],
    w: usize,
    h: usize,
    nw: usize,
    channels: usize,
    filter: Filter,
) -> Vec<u8> {
    if w == nw {
        return src.to_vec();
    }
    let coeffs = compute_coeffs(w, nw, filter);
    let mut out = vec![0u8; nw * h * channels];
    let in_stride = w * channels;
    let out_stride = nw * channels;
    if channels == 1 {
        for y in 0..h {
            let line = &src[y * in_stride..(y + 1) * in_stride];
            let dst = &mut out[y * out_stride..(y + 1) * out_stride];
            for (xx, (xmin, ks)) in coeffs.iter().enumerate() {
                let mut ss: i32 = ROUND_INIT;
                for (i, &c) in ks.iter().enumerate() {
                    ss += line[xmin + i] as i32 * c;
                }
                dst[xx] = clip8(ss);
            }
        }
    } else {
        for y in 0..h {
            let line = &src[y * in_stride..(y + 1) * in_stride];
            let dst = &mut out[y * out_stride..(y + 1) * out_stride];
            for (xx, (xmin, ks)) in coeffs.iter().enumerate() {
                let mut ss = [ROUND_INIT; 3];
                for (i, &c) in ks.iter().enumerate() {
                    let p = (xmin + i) * channels;
                    for ch in 0..channels {
                        ss[ch] += line[p + ch] as i32 * c;
                    }
                }
                let q = xx * channels;
                for ch in 0..channels {
                    dst[q + ch] = clip8(ss[ch]);
                }
            }
        }
    }
    out
}

fn resample_vertical(
    src: &[u8],
    w: usize,
    h: usize,
    nh: usize,
    channels: usize,
    filter: Filter,
) -> Vec<u8> {
    if h == nh {
        return src.to_vec();
    }
    let coeffs = compute_coeffs(h, nh, filter);
    let stride = w * channels;
    let mut out = vec![0u8; stride * nh];
    for (yy, (ymin, ks)) in coeffs.iter().enumerate() {
        let dst = &mut out[yy * stride..(yy + 1) * stride];
        for col in 0..stride {
            let mut ss: i32 = ROUND_INIT;
            for (i, &c) in ks.iter().enumerate() {
                ss += src[(ymin + i) * stride + col] as i32 * c;
            }
            dst[col] = clip8(ss);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dhash_gradient_and_flat() {
        let mut asc = Vec::with_capacity(72);
        for _row in 0..8 {
            for col in 0..9 {
                asc.push((col * 10) as u8);
            }
        }
        assert_eq!(dhash_gray(&asc), 0);
        let desc: Vec<u8> = asc.iter().map(|v| 80 - v).collect();
        assert_eq!(dhash_gray(&desc), u64::MAX);
    }

    #[test]
    fn dhash_bit_layout() {
        let mut b = vec![0u8; 72];
        b[9 + 2] = 5;
        assert_eq!(dhash_gray(&b), 1 << 10);
    }

    #[test]
    fn ncc_identical_and_inverse() {
        let a: Vec<u8> = (0..1024).map(|i| if i % 2 == 0 { 0 } else { 1 }).collect();
        assert!((ncc(&a, &a) - 1.0).abs() < 1e-12);
        let inv: Vec<u8> = (0..1024).map(|i| if i % 2 == 0 { 1 } else { 0 }).collect();
        assert!((ncc(&a, &inv) - (-1.0)).abs() < 1e-12);
    }

    #[test]
    fn ncc_zero_variance() {
        let a = vec![10u8; 1024];
        assert_eq!(ncc(&a, &a), 1.0);
        let b = vec![20u8; 1024];
        assert_eq!(ncc(&a, &b), 0.0);
    }

    #[test]
    fn resample_identity() {
        let src: Vec<u8> = (0..16).collect();
        assert_eq!(resample_gray(&src, 4, 4, 4, 4), src);
    }

    fn synth(w: usize, h: usize) -> Vec<u8> {
        (0..h)
            .flat_map(|y| (0..w).map(move |x| ((x * 31 + y * 17 + (x * y) % 97) % 256) as u8))
            .collect()
    }

    #[test]
    fn resample_box_pil_reference() {
        use md5::{Digest, Md5};
        let cases: &[((usize, usize, usize, usize), &str, [u8; 12])] = &[
            (
                (64, 48, 32, 32),
                "b51b5babafb69d38abebe3e32224fe80",
                [25, 88, 151, 214, 85, 84, 147, 210, 81, 80, 143, 206],
            ),
            (
                (10, 4, 9, 8),
                "bde67cbe29dfa292efc913edb047b90a",
                [0, 31, 62, 93, 140, 186, 217, 248, 23, 0, 31, 62],
            ),
            (
                (1920, 1080, 9, 8),
                "5a26d22501cae41af9a6f732ecfa10af",
                [128, 127, 128, 127, 127, 127, 127, 127, 127, 127, 128, 127],
            ),
            (
                (5, 600, 32, 32),
                "b35865877277de5791c91ec0c2b2db09",
                [113, 113, 113, 113, 113, 113, 112, 112, 112, 112, 112, 112],
            ),
            (
                (1195, 672, 672, 378),
                "076f7162bd00fce000b6bfdcc49db9af",
                [25, 88, 135, 182, 181, 52, 99, 147, 210, 81, 80, 127],
            ),
        ];
        for &((w, h, nw, nh), md5_hex, head) in cases {
            let src = synth(w, h);
            let out = resample_gray(&src, w, h, nw, nh);
            assert_eq!(out[..12], head, "BOX {w}x{h}→{nw}x{nh} head");
            let mut md = Md5::new();
            md.update(&out);
            assert_eq!(format!("{:x}", md.finalize()), md5_hex, "BOX {w}x{h}→{nw}x{nh}");
        }
    }

    #[test]
    fn resample_hamming_pil_reference() {
        use md5::{Digest, Md5};
        let cases: &[((usize, usize, usize, usize), &str, [u8; 12])] = &[
            (
                (64, 48, 32, 32),
                "66c3e17049a5feb6a2b4db931e26bd8e",
                [22, 83, 146, 206, 110, 77, 140, 200, 104, 72, 134, 194],
            ),
            (
                (10, 4, 9, 8),
                "587fdbed1093caf47654fe0f79762256",
                [1, 33, 67, 102, 140, 177, 212, 246, 28, 2, 34, 68],
            ),
            (
                (1920, 1080, 9, 8),
                "34efa777d4bf1a8c2d5e2910fc751f9e",
                [128, 127, 128, 127, 127, 127, 127, 127, 127, 127, 128, 127],
            ),
            (
                (5, 600, 32, 32),
                "b360d0322a69c76eead0c8cb57982f79",
                [125, 125, 125, 125, 125, 125, 126, 127, 127, 127, 127, 128],
            ),
            (
                (1195, 672, 672, 378),
                "6a3e690839addf53979c30c73d37455b",
                [21, 76, 131, 187, 185, 51, 99, 155, 206, 98, 67, 122],
            ),
        ];
        for &((w, h, nw, nh), md5_hex, head) in cases {
            let src = synth(w, h);
            let out = resample_hamming(&src, w, h, nw, nh, 1);
            assert_eq!(out[..12], head, "HAMMING {w}x{h}→{nw}x{nh} head");
            let mut md = Md5::new();
            md.update(&out);
            assert_eq!(
                format!("{:x}", md.finalize()),
                md5_hex,
                "HAMMING {w}x{h}→{nw}x{nh}"
            );
        }
    }

    #[test]
    fn resample_gray_orientation() {
        let src = vec![0u8; 6]
            .into_iter()
            .chain(vec![255u8; 6])
            .collect::<Vec<u8>>();
        let out = resample_gray(&src, 6, 2, 3, 2);
        assert!(out[..3].iter().all(|&v| v < 128));
        assert!(out[3..].iter().all(|&v| v > 128));
        let src_t = vec![vec![0u8, 255]; 6].concat();
        let out_t = resample_gray(&src_t, 2, 6, 2, 3);
        for row in 0..3 {
            assert!(out_t[row * 2] < 128);
            assert!(out_t[row * 2 + 1] > 128);
        }
    }
}
