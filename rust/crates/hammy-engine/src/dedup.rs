//! 简易视频去重：大小分组 + 中尾部分哈希 → 移入 _duplicates/ 子目录。

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;

use fancy_regex::Regex;
use log::{info, warn};
use serde::Serialize;

pub use crate::env::DUPLICATES_DIR;
use crate::failed::move_with_companion;
use crate::naming::path_stem;
use crate::utils::{normcase_normpath, partial_file_md5, path_exists, path_stat};

const _CHUNK: usize = 1024 * 1024;
const _SUB_SUFFIXES: [&str; 2] = [".srt", ".zh.srt"];

// ═══ 部分哈希 ══════════════════════════════════════════════════

/// 读取文件中段与尾段各 _CHUNK 字节计算 MD5，失败返回 None。
pub fn partial_hash(path: &str) -> Option<String> {
    partial_file_md5(path, _CHUNK, None, true).ok()
}

// ═══ 保留排序 ══════════════════════════════════════════════════

fn copy_markers_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)[（(\[]\d{1,3}[)）\]]|副本|拷贝|(?:^|[\s_-])(?:copy|dup)(?=$|[\s_\d-])|_\d{1,3}$",
        )
        .expect("static pattern infallible")
    })
}

fn has_companion_sub(path: &str) -> bool {
    let p = Path::new(path);
    let parent = p.parent().unwrap_or(Path::new(""));
    let stem = path_stem(p);
    _SUB_SUFFIXES
        .iter()
        .any(|suf| path_exists(parent.join(format!("{stem}{suf}"))))
}

/// 文件与命名保留优先级排序键（越小越优先）。
pub fn file_keep_key(path: &str) -> (u8, usize, usize, usize, String) {
    let norm = normcase_normpath(path);
    let pp = Path::new(&norm);
    let stem = path_stem(pp);
    let markers = copy_markers_re()
        .find_iter(&stem)
        .filter_map(Result::ok)
        .count();
    (
        u8::from(!has_companion_sub(path)),
        markers,
        pp.components().count(),
        stem.chars().count(),
        norm,
    )
}

// ═══ 查找重复 ══════════════════════════════════════════════════

/// 去重分组结果。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DupGroup {
    pub keeps: Vec<String>,
    pub remove: Vec<String>,
    pub size: u64,
}

/// 查找内容重复分组（使用预收集文件大小跳过重复 stat）。
pub fn find_duplicates_with_sizes(
    paths: &[String],
    preferred: Option<&HashSet<String>>,
    sizes: Option<&HashMap<String, u64>>,
) -> Vec<DupGroup> {
    let empty = HashSet::new();
    let pref = preferred.unwrap_or(&empty);

    let mut size_order: Vec<u64> = Vec::new();
    let mut by_size: HashMap<u64, Vec<String>> = HashMap::new();
    for p in paths {
        let size = match sizes.and_then(|m| m.get(p).copied()) {
            Some(s) => s,
            None => match path_stat(p) {
                Ok(st) => st.len(),
                Err(_) => continue,
            },
        };
        if !by_size.contains_key(&size) {
            size_order.push(size);
        }
        by_size.entry(size).or_default().push(p.clone());
    }

    let mut candidates: Vec<(u64, String)> = Vec::new();
    for size in size_order {
        let same_size = &by_size[&size];
        if same_size.len() < 2 {
            continue;
        }
        for p in same_size {
            candidates.push((size, p.clone()));
        }
    }
    if candidates.is_empty() {
        return Vec::new();
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8)
        .min(candidates.len());
    let chunk = candidates.len().div_ceil(workers);
    let digests: Vec<Option<String>> = std::thread::scope(|s| {
        let handles: Vec<_> = candidates
            .chunks(chunk)
            .map(|slice| {
                s.spawn(move || {
                    slice
                        .iter()
                        .map(|(size, p)| partial_file_md5(p, _CHUNK, Some(*size), true).ok())
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut out = Vec::with_capacity(candidates.len());
        for h in handles {
            match h.join() {
                Ok(v) => out.extend(v),
                Err(e) => std::panic::resume_unwind(e),
            }
        }
        out
    });

    let mut key_order: Vec<(u64, String)> = Vec::new();
    let mut by_key: HashMap<(u64, String), Vec<String>> = HashMap::new();
    for ((size, p), digest) in candidates.into_iter().zip(digests) {
        let Some(digest) = digest else { continue };
        let k = (size, digest);
        if !by_key.contains_key(&k) {
            key_order.push(k.clone());
        }
        by_key.entry(k).or_default().push(p);
    }

    let mut groups: Vec<DupGroup> = Vec::new();
    for k in key_order {
        let size = k.0;
        let Some(dup) = by_key.remove(&k) else {
            continue;
        };
        if dup.len() < 2 {
            continue;
        }
        let mut keyed: Vec<((u8, usize, usize, usize, String), String)> = dup
            .into_iter()
            .map(|p| (file_keep_key(&p), p))
            .collect();
        keyed.sort_by(|a, b| a.0.cmp(&b.0));

        let prefers_any = keyed.iter().any(|(key, _)| pref.contains(&key.4));
        let (keeps, remove) = if prefers_any {
            let mut keep_v = Vec::new();
            let mut remove_v = Vec::new();
            for (key, p) in keyed {
                if pref.contains(&key.4) {
                    keep_v.push(p);
                } else {
                    remove_v.push(p);
                }
            }
            (keep_v, remove_v)
        } else {
            let mut sorted: Vec<String> = keyed.into_iter().map(|(_, p)| p).collect();
            let first = sorted.remove(0);
            let rem = sorted.into_iter().filter(|p| p != &first).collect();
            (vec![first], rem)
        };
        groups.push(DupGroup {
            keeps,
            remove,
            size,
        });
    }
    groups
}

/// 查找内容重复分组：preferred（normcase 已处理集合）内成员全保留，无已处理成员时按排序保留第一个。
pub fn find_duplicates(paths: &[String], preferred: Option<&HashSet<String>>) -> Vec<DupGroup> {
    find_duplicates_with_sizes(paths, preferred, None)
}

// ═══ 执行移动 ══════════════════════════════════════════════════

/// 将判定为重复的文件移入其所在目录的 _duplicates/ 子目录。
pub fn move_to_duplicates(remove_paths: &[String]) -> (Vec<String>, Vec<String>) {
    let mut moved: Vec<String> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    for full_path in remove_paths {
        let (ok, dest, err) = move_with_companion(full_path, DUPLICATES_DIR);
        if !ok {
            warn!("无法移动重复文件 {full_path}: {err}");
            errors.push(full_path.clone());
            continue;
        }
        moved.push(full_path.clone());
        let (parent_name, file_name) = dest
            .map(|d| {
                (
                    d.parent()
                        .and_then(|p| p.file_name())
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default(),
                    d.file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default(),
                )
            })
            .unwrap_or_default();
        info!("已移除重复文件: {parent_name}/{file_name}");
    }
    (moved, errors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    struct TempRoot(tempfile::TempDir);

    impl TempRoot {
        fn new() -> Self {
            Self(tempfile::tempdir().unwrap())
        }
        fn root(&self) -> String {
            self.0.path().to_string_lossy().to_string()
        }
        fn write(&self, name: &str, content: &[u8]) -> String {
            let p = self.0.path().join(name);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, content).unwrap();
            p.to_string_lossy().to_string()
        }
    }

    #[test]
    fn partial_hash_cases() {
        let t = TempRoot::new();
        let a = t.write("a.mp4", &b"hello world".repeat(100));
        let b = t.write("b.mp4", &b"hello world".repeat(100));
        let c = t.write("c.mp4", &b"goodbye world".repeat(100));
        let tiny1 = t.write("t1.mp4", b"tiny");
        let tiny2 = t.write("t2.mp4", b"tiny");
        assert_eq!(partial_hash(&a), partial_hash(&b));
        assert_ne!(partial_hash(&a), partial_hash(&c));
        assert_eq!(partial_hash(&tiny1), partial_hash(&tiny2));
        assert!(partial_hash(&format!("{}/nope.mp4", t.root())).is_none());

        let m = 1024 * 1024;
        let mut ca = vec![b'A'; m];
        ca.extend(vec![b'M'; m]);
        ca.extend(vec![b'T'; m]);
        let mut cb = vec![b'B'; m];
        cb.extend(vec![b'M'; m]);
        cb.extend(vec![b'T'; m]);
        let mut cc = vec![b'A'; m];
        cc.extend(vec![b'X'; m]);
        cc.extend(vec![b'T'; m]);
        let mut cd = vec![b'A'; m];
        cd.extend(vec![b'M'; m]);
        cd.extend(vec![b'Z'; m]);
        let ha = t.write("big_a.mp4", &ca);
        let hb = t.write("big_b.mp4", &cb);
        let hc = t.write("big_c.mp4", &cc);
        let hd = t.write("big_d.mp4", &cd);
        assert_eq!(partial_hash(&ha), partial_hash(&hb));
        assert_ne!(partial_hash(&ha), partial_hash(&hc));
        assert_ne!(partial_hash(&ha), partial_hash(&hd));
    }

    #[test]
    fn find_duplicates_grouping() {
        assert!(find_duplicates(&[], None).is_empty());
        let t = TempRoot::new();
        let a1 = t.write("a1.mp4", &b"group one content".repeat(40));
        let a2 = t.write("sub/a2.mp4", &b"group one content".repeat(40));
        let a3 = t.write("a3.mp4", &b"group one content".repeat(40));
        let b1 = t.write("b1.mp4", &b"group two different".repeat(40));
        let b2 = t.write("b2.mp4", &b"group two different".repeat(40));
        let uniq = t.write("uniq.mp4", b"short");
        let same_size_diff = t.write("diff.mp4", &b"XXXX".repeat(100));
        let same_size_diff2 = t.write("diff2.mp4", &b"YYYY".repeat(100));

        let groups = find_duplicates(&[a1, a2, a3, b1, b2, uniq, same_size_diff, same_size_diff2], None);
        assert_eq!(groups.len(), 2);
        let mut remove_counts: Vec<usize> = groups.iter().map(|g| g.remove.len()).collect();
        remove_counts.sort();
        assert_eq!(remove_counts, vec![1, 2]);
    }

    #[test]
    fn keep_selection_rules() {
        let t = TempRoot::new();
        let deep = t.write("x/y/z/deep.mp4", &b"dup1".repeat(50));
        let shallow = t.write("top.mp4", &b"dup1".repeat(50));
        let g1 = find_duplicates(&[deep.clone(), shallow.clone()], None);
        assert_eq!((&g1[0].keeps, &g1[0].remove), (&vec![shallow], &vec![deep]));

        let long_orig = t.write("a very long original name.mp4", &b"dup2".repeat(50));
        let copy1 = t.write("x (1).mp4", &b"dup2".repeat(50));
        let g2 = find_duplicates(&[copy1.clone(), long_orig.clone()], None);
        assert_eq!((&g2[0].keeps, &g2[0].remove), (&vec![long_orig], &vec![copy1]));

        // 跨目录：无副本标记优先于目录字典序
        let copy_a = t.write("a/video (1).mp4", &b"dup3".repeat(50));
        let orig_z = t.write("z/video.mp4", &b"dup3".repeat(50));
        let g3 = find_duplicates(&[copy_a.clone(), orig_z.clone()], None);
        assert_eq!((&g3[0].keeps, &g3[0].remove), (&vec![orig_z], &vec![copy_a]));

        // 伴随字幕优先保留
        let bare = t.write("bare.mp4", &b"dup4".repeat(50));
        let subbed = t.write("z/very_long_name_1.mp4", &b"dup4".repeat(50));
        t.write("z/very_long_name_1.zh.srt", b"1\n00:00:00,000 --> 00:00:01,000\nhi\n");
        let g4 = find_duplicates(&[bare.clone(), subbed.clone()], None);
        assert_eq!((&g4[0].keeps, &g4[0].remove), (&vec![subbed], &vec![bare]));

        // 扩展副本标记不误伤 copyright
        let orig_cr = t.write("copyright_notice.mp4", &b"dup5".repeat(50));
        let c1 = t.write("video 拷贝.mp4", &b"dup5".repeat(50));
        let c2 = t.write("video_1.mp4", &b"dup5".repeat(50));
        let g5 = find_duplicates(&[c1.clone(), c2.clone(), orig_cr.clone()], None);
        assert_eq!(g5[0].keeps, vec![orig_cr]);
        let rem_set: HashSet<&String> = g5[0].remove.iter().collect();
        assert_eq!(rem_set, [&c1, &c2].into_iter().collect());
    }

    #[test]
    fn find_duplicates_uses_presupplied_sizes() {
        let t = TempRoot::new();
        let a = t.write("a.mp4", &b"same".repeat(50));
        let b = t.write("b.mp4", &b"same".repeat(50));
        let sizes: HashMap<String, u64> = [(a.clone(), 200), (b.clone(), 200)].into_iter().collect();
        let g = find_duplicates_with_sizes(&[a, b], None, Some(&sizes));
        assert_eq!(g.len(), 1);
    }

    #[test]
    fn prefer_processed_rules() {
        let t = TempRoot::new();
        let pend = t.write("x.mp4", &b"dup3".repeat(50));
        let proc = t.write("a very long processed name.mp4", &b"dup3".repeat(50));
        let pref: HashSet<String> = [normcase_normpath(&proc)].into_iter().collect();
        let g = find_duplicates(&[pend.clone(), proc.clone()], Some(&pref));
        assert_eq!((&g[0].keeps, &g[0].remove), (&vec![proc.clone()], &vec![pend.clone()]));

        let all_pref: HashSet<String> = [normcase_normpath(&pend), normcase_normpath(&proc)]
            .into_iter()
            .collect();
        let g2 = find_duplicates(&[pend, proc], Some(&all_pref));
        assert_eq!(g2[0].keeps.len(), 2);
        assert!(g2[0].remove.is_empty());
    }

    #[test]
    fn move_to_duplicates_moves_all_companions() {
        let t = TempRoot::new();
        let keep = t.write("keep.mp4", &b"data".repeat(100));
        let dup = t.write("dup.mp4", &b"data".repeat(100));
        for suf in [".nfo", ".srt", ".zh.srt", "-poster.jpg"] {
            t.write(&format!("dup{suf}"), b"x");
        }
        let (moved, errors) = move_to_duplicates(std::slice::from_ref(&dup));
        assert_eq!(moved, vec![dup.clone()]);
        assert!(errors.is_empty());
        assert!(Path::new(&keep).exists());
        for suf in [".mp4", ".nfo", ".srt", ".zh.srt", "-poster.jpg"] {
            assert!(!t.0.path().join(format!("dup{suf}")).exists());
            assert!(t.0.path().join(DUPLICATES_DIR).join(format!("dup{suf}")).exists());
        }

        let dup2 = t.write("dup.mp4", &b"data2".repeat(100));
        let (moved2, errors2) = move_to_duplicates(std::slice::from_ref(&dup2));
        assert_eq!(moved2, vec![dup2]);
        assert!(errors2.is_empty());
        assert!(t.0.path().join(DUPLICATES_DIR).join("dup_1.mp4").exists());

        let ghost = format!("{}/ghost.mp4", t.root());
        let (moved3, errors3) = move_to_duplicates(&[ghost]);
        assert!(moved3.is_empty());
        assert_eq!(errors3.len(), 1);
    }
}
