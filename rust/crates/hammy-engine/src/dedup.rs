//! 简易视频去重：大小分组 + 头尾部分哈希 → 移入 _duplicates/ 子目录（Python `batch_rename/dedup.py` 对位）。

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use fancy_regex::Regex;
use log::{info, warn};
use serde::Serialize;

pub use crate::env::DUPLICATES_DIR;
use crate::failed::move_with_companion;
use crate::utils::{normcase_normpath, partial_file_md5, path_stat};

/// 头 / 尾各读取的字节数
const _CHUNK: usize = 1024 * 1024;

// ═══ 部分哈希 ══════════════════════════════════════════════════

/// 读取文件头尾各 _CHUNK 字节计算 MD5，失败返回 None。
pub fn partial_hash(path: &str) -> Option<String> {
    partial_file_md5(path, _CHUNK, None).ok()
}

// ═══ 查找重复 ══════════════════════════════════════════════════

/// 副本标记："(1)" 一类计数后缀、"副本/copy" 字样
fn copy_markers_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)[（(\[]\d{1,3}[)）\]]|副本|copy").expect("static pattern infallible")
    })
}

/// Python 对位 `_norm = normcase(normpath(p))`。
fn _norm(path: &str) -> String {
    normcase_normpath(path)
}

/// Python 对位 `_dedup_sort_key` 前三段（p 已 norm）：(目录, 副本标记数, stem 长度)。
fn _dedup_sort_key_parts(p: &str) -> (String, usize, usize) {
    // os.path.splitext(os.path.basename(p))[0]
    let basename = splitext_stem(p);
    let marker_count = copy_markers_re()
        .find_iter(&basename)
        .filter_map(Result::ok)
        .count();
    let dirname = match std::path::Path::new(p).parent() {
        Some(d) if d.as_os_str().is_empty() => String::new(),
        Some(d) => d.to_string_lossy().to_string(),
        None => String::new(),
    };
    (dirname, marker_count, basename.chars().count())
}

/// os.path.splitext stem 语义（genericpath._splitext，忽略前导点）；与 `naming::path_stem`（pathlib 语义）在前导点名字上分叉。
fn splitext_stem(path: &str) -> String {
    let chars: Vec<char> = path.chars().collect();
    // os.path.basename：最后一个 / 或 \ 之后
    let start = chars
        .iter()
        .rposition(|c| *c == '/' || *c == '\\')
        .map_or(0, |i| i + 1);
    match chars.iter().rposition(|c| *c == '.') {
        // dotIndex > sepIndex（basename 内即 dot 存在于末组件）
        Some(d) if d >= start => {
            let mut i = start;
            while i < d {
                if chars[i] != '.' {
                    return chars[start..d].iter().collect();
                }
                i += 1;
            }
            chars[start..].iter().collect()
        }
        _ => chars[start..].iter().collect(),
    }
}

/// 去重分组结果（Python 对位 dict：键序 keeps→remove→size，B 层数据契约）。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DupGroup {
    pub keeps: Vec<String>,
    pub remove: Vec<String>,
    pub size: u64,
}

/// 查找内容重复分组：preferred（normcase 已处理集合）内成员全保留，无已处理成员时按排序保留第一个。
pub fn find_duplicates(paths: &[String], preferred: Option<&HashSet<String>>) -> Vec<DupGroup> {
    let empty = HashSet::new();
    let pref = preferred.unwrap_or(&empty);
    // 1) 按文件大小分组（大小不同必然不重复）
    // Python dict 插入序 = 首现序，用 order Vec + HashMap 复刻（分组顺序可观察）
    let mut size_order: Vec<u64> = Vec::new();
    let mut by_size: HashMap<u64, Vec<String>> = HashMap::new();
    for p in paths {
        let Ok(st) = path_stat(p) else { continue };
        let size = st.len();
        if !by_size.contains_key(&size) {
            size_order.push(size);
        }
        by_size.entry(size).or_default().push(p.clone());
    }

    let mut groups: Vec<DupGroup> = Vec::new();
    for size in size_order {
        let same_size = &by_size[&size];
        if same_size.len() < 2 {
            continue;
        }
        // 2) 同大小内再按部分哈希分组
        let mut hash_order: Vec<String> = Vec::new();
        let mut by_hash: HashMap<String, Vec<String>> = HashMap::new();
        for p in same_size {
            let Some(digest) = partial_file_md5(p, _CHUNK, Some(size)).ok() else {
                continue; // 无法读取 → 跳过，不参与判重
            };
            if !by_hash.contains_key(&digest) {
                hash_order.push(digest.clone());
            }
            by_hash.entry(digest).or_default().push(p.clone());
        }

        for digest in hash_order {
            let Some(dup) = by_hash.remove(&digest) else {
                continue;
            };
            if dup.len() < 2 {
                continue;
            }
            let mut keyed: Vec<((String, usize, usize), String, String)> = dup
                .into_iter()
                .map(|p| {
                    let norm = _norm(&p);
                    let key = _dedup_sort_key_parts(&norm);
                    (key, norm, p)
                })
                .collect();
            // 排序键末位是 normcase 路径（唯一），全序无平局，稳定性不影响结果
            keyed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let prefers_any = keyed.iter().any(|(_, norm, _)| pref.contains(norm));
            let keeps: Vec<String>;
            let remove: Vec<String>;
            if prefers_any {
                let mut keep_v = Vec::new();
                let mut remove_v = Vec::new();
                for (_, norm, p) in keyed {
                    if pref.contains(&norm) {
                        keep_v.push(p);
                    } else {
                        remove_v.push(p);
                    }
                }
                keeps = keep_v;
                remove = remove_v;
            } else {
                let mut sorted: Vec<String> = keyed.into_iter().map(|(_, _, p)| p).collect();
                let first = sorted.remove(0);
                // Python 对位 `p not in keeps`：按原始字符串值比较
                remove = sorted
                    .into_iter()
                    .filter(|p| p.as_str() != first.as_str())
                    .collect();
                keeps = vec![first];
            }
            groups.push(DupGroup {
                keeps,
                remove,
                size,
            });
        }
    }
    groups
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
    use std::path::Path;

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

        let mid = vec![b'M'; 1024 * 1024];
        let mut ca = vec![b'A'; 1024 * 1024];
        ca.extend(&mid);
        ca.extend(vec![b'A'; 1024 * 1024]);
        let mut cb = vec![b'A'; 1024 * 1024];
        cb.extend(&mid);
        cb.extend(vec![b'Z'; 1024 * 1024]);
        let ha = t.write("big_a.mp4", &ca);
        let hb = t.write("big_b.mp4", &cb);
        assert_ne!(partial_hash(&ha), partial_hash(&hb));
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
    fn keep_selection_prefers_original_and_shortest_path() {
        let t = TempRoot::new();
        let deep = t.write("x/y/z/deep.mp4", &b"dup1".repeat(50));
        let shallow = t.write("top.mp4", &b"dup1".repeat(50));
        let g1 = find_duplicates(&[deep.clone(), shallow.clone()], None);
        assert_eq!((&g1[0].keeps, &g1[0].remove), (&vec![shallow], &vec![deep]));

        let long_orig = t.write("a very long original name.mp4", &b"dup2".repeat(50));
        let copy1 = t.write("x (1).mp4", &b"dup2".repeat(50));
        let g2 = find_duplicates(&[copy1.clone(), long_orig.clone()], None);
        assert_eq!((&g2[0].keeps, &g2[0].remove), (&vec![long_orig], &vec![copy1]));
    }

    #[test]
    fn prefer_processed_rules() {
        let t = TempRoot::new();
        let pend = t.write("x.mp4", &b"dup3".repeat(50));
        let proc = t.write("a very long processed name.mp4", &b"dup3".repeat(50));
        let pref: HashSet<String> = [_norm(&proc)].into_iter().collect();
        let g = find_duplicates(&[pend.clone(), proc.clone()], Some(&pref));
        assert_eq!((&g[0].keeps, &g[0].remove), (&vec![proc.clone()], &vec![pend.clone()]));

        // 全部已处理 → 全部保留，不删任何文件
        let all_pref: HashSet<String> = [_norm(&pend), _norm(&proc)].into_iter().collect();
        let g2 = find_duplicates(&[pend, proc], Some(&all_pref));
        assert_eq!(g2[0].keeps.len(), 2);
        assert!(g2[0].remove.is_empty());
    }

    #[test]
    fn move_to_duplicates_lifecycle() {
        let t = TempRoot::new();
        let keep = t.write("keep.mp4", &b"data".repeat(100));
        let dup = t.write("dup.mp4", &b"data".repeat(100));
        let (moved, errors) = move_to_duplicates(std::slice::from_ref(&dup));
        assert_eq!(moved, vec![dup.clone()]);
        assert!(errors.is_empty());
        assert!(!Path::new(&dup).exists());
        assert!(Path::new(&keep).exists());
        assert!(t.0.path().join(DUPLICATES_DIR).join("dup.mp4").exists());

        // 同名冲突自动追加 _1 后缀
        let dup2 = t.write("dup.mp4", &b"data2".repeat(100));
        let (moved2, errors2) = move_to_duplicates(std::slice::from_ref(&dup2));
        assert_eq!(moved2, vec![dup2]);
        assert!(errors2.is_empty());
        assert!(t.0.path().join(DUPLICATES_DIR).join("dup_1.mp4").exists());

        // 不存在的文件上报错误
        let ghost = format!("{}/ghost.mp4", t.root());
        let (moved3, errors3) = move_to_duplicates(&[ghost]);
        assert!(moved3.is_empty());
        assert_eq!(errors3.len(), 1);
    }
}
