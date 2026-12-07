//! 感知哈希与灰度相关性（Python `batch_rename/phash.py` 对位）。

/// 9x8 灰度行内相邻列差 → 64 位哈希。输入为行主序 72 字节灰度。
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

/// 灰度签名归一化互相关（NCC）。零方差时：字节全等 → 1.0，否则 0.0。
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

/// PIL `Image.resize((nw, nh), BILINEAR)` 逐字节对位（L 模式 8bpc）：行主序进出。
pub fn resample_gray(src: &[u8], w: usize, h: usize, nw: usize, nh: usize) -> Vec<u8> {
    if w == 0 || h == 0 || nw == 0 || nh == 0 {
        return Vec::new();
    }
    if w == nw && h == nh {
        return src.to_vec();
    }
    // Python 层高瘦图两步：先纵向后横向
    if h > w * 100 && nh < h {
        let v = resample_pass(src, w, h, nh, false);
        return resample_pass(&v, w, nh, nw, true);
    }
    // C 层：横向先行 → 纵向
    let tmp = resample_pass(src, w, h, nw, true);
    resample_pass(&tmp, nw, h, nh, false)
}

const PRECISION_BITS: i32 = 22; // PIL Resample.c：32 - 8 - 2
const COEF_ONE: f64 = 4194304.0; // 1 << PRECISION_BITS
const ROUND_INIT: i32 = 1 << 21; // ss0 舍入起始项

/// PIL `bilinear_filter`：三角核 max(0, 1 - |x|)。
fn bilinear_kernel(x: f64) -> f64 {
    let x = if x < 0.0 { -x } else { x };
    if x < 1.0 { 1.0 - x } else { 0.0 }
}

/// PIL `precompute_coeffs` + `normalize_coeffs_8bpc` 对位：`(xmin, INT32 系数表)`。
fn bilinear_coeffs(in_len: usize, out_len: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = in_len as f64 / out_len as f64;
    let filterscale = scale.max(1.0); // BILINEAR support = 1.0
    let support = filterscale;
    let inv_filterscale = 1.0 / filterscale; // 逐位对位：先取倒数再乘
    let mut out = Vec::with_capacity(out_len);
    for xx in 0..out_len {
        let center = (xx as f64 + 0.5) * scale;
        // C (int) 强转向零截断（= 四舍五入），非 ceil/floor
        let mut xmin = (center - support + 0.5) as isize;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as isize;
        if xmax > in_len as isize {
            xmax = in_len as isize;
        }
        let cnt = xmax - xmin;
        let mut wts: Vec<f64> = Vec::with_capacity(cnt.max(0) as usize);
        let mut ww = 0.0f64;
        for x in 0..cnt {
            let w = bilinear_kernel((x as f64 + xmin as f64 - center + 0.5) * inv_filterscale);
            wts.push(w);
            ww += w;
        }
        if ww != 0.0 {
            for w in &mut wts {
                *w /= ww;
            }
        }
        // normalize_coeffs_8bpc 定点化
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

/// PIL `clip8` 对位：右移后钳位。
fn clip8(ss: i32) -> u8 {
    let v = ss >> PRECISION_BITS;
    v.clamp(0, 255) as u8
}

/// 单轴重采样（PIL `ImagingResample{Horizontal,Vertical}_8bpc` 对位）：行主序进出。
fn resample_pass(src: &[u8], w: usize, h: usize, out_len: usize, horizontal: bool) -> Vec<u8> {
    let (in_len, other_len) = if horizontal { (w, h) } else { (h, w) };
    let coeffs = bilinear_coeffs(in_len, out_len);
    let mut out = vec![0u8; out_len * other_len];
    if horizontal {
        for y in 0..h {
            let line = &src[y * w..(y + 1) * w];
            for xx in 0..out_len {
                let (xmin, ks) = &coeffs[xx];
                let mut ss: i32 = ROUND_INIT;
                for (i, &c) in ks.iter().enumerate() {
                    ss += line[xmin + i] as i32 * c;
                }
                out[y * out_len + xx] = clip8(ss);
            }
        }
    } else {
        for yy in 0..out_len {
            let (ymin, ks) = &coeffs[yy];
            for xx in 0..w {
                let mut ss: i32 = ROUND_INIT;
                for (i, &c) in ks.iter().enumerate() {
                    ss += src[(ymin + i) * w + xx] as i32 * c;
                }
                out[yy * w + xx] = clip8(ss);
            }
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

    #[test]
    fn resample_upscale_two_by_two() {
        let src = vec![
            0u8, 0, 200, 200, 0, 0, 200, 200, 100, 100, 100, 100, 100, 100, 100, 100,
        ];
        let out = resample_gray(&src, 4, 4, 8, 8);
        assert_eq!(out.len(), 64);
        let tl: u32 = out[0..4].iter().map(|v| *v as u32).sum();
        let tr: u32 = out[4..8].iter().map(|v| *v as u32).sum();
        assert!(tl < tr);
    }

    #[test]
    fn resample_downscale_triangle_weights() {
        // 三角滤波非盒均值；断言只锁单调与量级
        let src = vec![0u8, 0, 200, 200];
        let out = resample_gray(&src, 4, 1, 2, 1);
        assert_eq!(out.len(), 2);
        assert!(out[0] < 60 && out[1] > 140, "out: {out:?}");
        assert!(out[0] < out[1]);
    }

    /// Python 真值脚本同式合成图：`(x*31 + y*17 + x*y%97) % 256`。
    fn synth(w: usize, h: usize) -> Vec<u8> {
        (0..h)
            .flat_map(|y| (0..w).map(move |x| ((x * 31 + y * 17 + (x * y) % 97) % 256) as u8))
            .collect()
    }

    /// PIL 12.2.0 真值（md5 + 前 12 字节；python -c 生成）。
    #[test]
    fn resample_gray_pil_reference() {
        use md5::{Digest, Md5};
        let cases: &[((usize, usize, usize, usize), &str, [u8; 12])] = &[
            (
                (64, 48, 32, 32),
                "33227676622078955113c0f2d4c28587",
                [29, 85, 148, 199, 109, 80, 143, 194, 104, 75, 138, 189],
            ),
            (
                (10, 4, 9, 8),
                "ca696b0867fc897c0bba710861a782dc",
                [4, 38, 72, 106, 140, 173, 207, 241, 54, 8, 43, 77],
            ),
            (
                (1920, 1080, 9, 8),
                "1c00c661f9b97780ff4e2d8d3a52b7d2",
                [128, 127, 128, 127, 127, 127, 127, 127, 127, 127, 127, 127],
            ),
            // 600 > 5*100：Python 层两步路径（先纵向后横向）
            (
                (5, 600, 32, 32),
                "0410aec78c91aa8cba9f409b04df7398",
                [120, 120, 120, 120, 121, 123, 124, 125, 126, 127, 128, 130],
            ),
        ];
        for &((w, h, nw, nh), md5_hex, head) in cases {
            let src = synth(w, h);
            let out = resample_gray(&src, w, h, nw, nh);
            assert_eq!(out[..12], head, "{w}x{h}→{nw}x{nh} 前 12 字节");
            let mut md = Md5::new();
            md.update(&out);
            assert_eq!(
                format!("{:x}", md.finalize()),
                md5_hex,
                "{w}x{h}→{nw}x{nh} md5"
            );
        }
    }

    /// 行主序语义锁定：非方形输入下宽/高不得互换。
    #[test]
    fn resample_gray_orientation() {
        // 6×2：上行全 0，下行全 255 → 上暗下亮
        let src = vec![0u8; 6]
            .into_iter()
            .chain(vec![255u8; 6])
            .collect::<Vec<u8>>();
        let out = resample_gray(&src, 6, 2, 3, 2);
        assert!(out[..3].iter().all(|&v| v < 128), "上排应暗: {out:?}");
        assert!(out[3..].iter().all(|&v| v > 128), "下排应亮: {out:?}");
        // 2×6：左列全 0，右列全 255 → 左暗右亮
        let src_t = vec![vec![0u8, 255]; 6].concat();
        let out_t = resample_gray(&src_t, 2, 6, 2, 3);
        for row in 0..3 {
            assert!(out_t[row * 2] < 128, "第 {row} 行左列应暗: {out_t:?}");
            assert!(out_t[row * 2 + 1] > 128, "第 {row} 行右列应亮: {out_t:?}");
        }
    }
}
