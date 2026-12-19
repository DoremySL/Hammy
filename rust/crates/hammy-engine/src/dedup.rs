//! 简易视频去重：大小分组 + 头尾部分哈希 → 移入 _duplicates/ 子目录（Python `batch_rename/dedup.py` 对位）。

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::OnceLock;

use fancy_regex::Regex;
use log::{info, warn};
use md5::{Digest, Md5};
use serde::Serialize;

use crate::failed::move_with_companion;
use crate::utils::{normcase_normpath, path_stat, to_long_path};

/// 头 / 尾各读取的字节数
const _CHUNK: u64 = 1024 * 1024;

/// 去重移动目标子目录名（与 _failed 平级，扫描时一并跳过）
pub const DUPLICATES_DIR: &str = "_duplicates";

// ═══ 部分哈希 ══════════════════════════════════════════════════

/// 读取文件头尾各 _CHUNK 字节计算 MD5，失败返回 None。
pub fn partial_hash(path: &str) -> Option<String> {
    let size = path_stat(path).ok()?.len();
    let mut f = File::open(to_long_path(path)).ok()?;
    let mut h = Md5::new();
    if size <= _CHUNK * 2 {
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).ok()?; // 小文件：全量
        h.update(&buf);
    } else {
        let mut buf = vec![0u8; _CHUNK as usize];
        f.read_exact(&mut buf).ok()?; // 头
        h.update(&buf);
        f.seek(SeekFrom::Start(size - _CHUNK)).ok()?;
        f.read_exact(&mut buf).ok()?; // 尾
        h.update(&buf);
    }
    Some(
        h.finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>(),
    )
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
            let Some(digest) = partial_hash(p) else {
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

    use std::fs;

    // ═══ TestDedup（Python tests/test_dedup.py 直译）═══

    /// Rust 侧语义锁定：splitext_stem == os.path.splitext(basename)[0]
    #[test]
    fn splitext_stem_python_semantics() {
        assert_eq!(splitext_stem("C:\\v\\video.mp4"), "video");
        assert_eq!(splitext_stem("C:\\v\\a.b.c.mp4"), "a.b.c");
        assert_eq!(splitext_stem("C:\\v\\.hidden.mp4"), ".hidden");
        assert_eq!(splitext_stem("C:\\v\\.hidden"), ".hidden");
        assert_eq!(splitext_stem("C:\\v\\..mp4"), "..mp4");
        assert_eq!(splitext_stem("C:\\v\\..mp4.copy"), "..mp4");
        assert_eq!(splitext_stem("C:\\v\\video."), "video");
        assert_eq!(splitext_stem("C:\\v\\video"), "video");
        assert_eq!(splitext_stem("C:\\v\\..copy"), "..copy");
        assert_eq!(splitext_stem("no_sep.mp4"), "no_sep");
        assert_eq!(splitext_stem("C:\\v\\"), "");
    }

    #[test]
    fn partial_hash_same_content_same_hash() {
        let t = TempRoot::new();
        let a = t.write("a.mp4", &b"hello world".repeat(100));
        let b = t.write("b.mp4", &b"hello world".repeat(100));
        assert_eq!(partial_hash(&a), partial_hash(&b));
    }

    #[test]
    fn partial_hash_different_content_different_hash() {
        let t = TempRoot::new();
        let a = t.write("a.mp4", &b"hello world".repeat(100));
        let b = t.write("b.mp4", &b"goodbye world".repeat(100));
        assert_ne!(partial_hash(&a), partial_hash(&b));
    }

    #[test]
    fn partial_hash_small_file_full_read() {
        let t = TempRoot::new();
        let a = t.write("a.mp4", b"tiny");
        let b = t.write("b.mp4", b"tiny");
        assert_eq!(partial_hash(&a), partial_hash(&b));
    }

    #[test]
    fn partial_hash_head_tail_distinction() {
        let t = TempRoot::new();
        let mut content_a = vec![b'A'; 1024 * 1024];
        content_a.extend(vec![b'M'; 1024 * 1024]);
        content_a.extend(vec![b'A'; 1024 * 1024]);
        let mut content_b = vec![b'A'; 1024 * 1024];
        content_b.extend(vec![b'M'; 1024 * 1024]);
        content_b.extend(vec![b'Z'; 1024 * 1024]);
        let a = t.write("a.mp4", &content_a);
        let b = t.write("b.mp4", &content_b);
        assert_eq!(fs::read(&a).unwrap().len(), 3 * 1024 * 1024);
        assert_ne!(partial_hash(&a), partial_hash(&b));
    }

    #[test]
    fn partial_hash_nonexistent_returns_none() {
        let t = TempRoot::new();
        assert!(partial_hash(&format!("{}/nope.mp4", t.root())).is_none());
    }

    #[test]
    fn find_duplicates_detects_identical() {
        let t = TempRoot::new();
        let a = t.write("a.mp4", &b"same content here".repeat(50));
        let b = t.write("sub/b.mp4", &b"same content here".repeat(50));
        let groups = find_duplicates(&[a.clone(), b.clone()], None);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].remove.len(), 1);
        let mut all_paths = groups[0].keeps.clone();
        all_paths.extend(groups[0].remove.iter().cloned());
        all_paths.sort();
        let mut expect = vec![a, b];
        expect.sort();
        assert_eq!(all_paths, expect);
    }

    #[test]
    fn different_size_not_grouped() {
        let t = TempRoot::new();
        let a = t.write("a.mp4", b"short");
        let b = t.write("b.mp4", b"this is a longer content");
        assert_eq!(find_duplicates(&[a, b], None), Vec::<DupGroup>::new());
    }

    #[test]
    fn same_size_different_content() {
        let t = TempRoot::new();
        let a = t.write("a.mp4", &b"AAAA".repeat(100));
        let b = t.write("b.mp4", &b"BBBB".repeat(100));
        assert_eq!(find_duplicates(&[a, b], None), Vec::<DupGroup>::new());
    }

    #[test]
    fn keeps_shortest_path() {
        let t = TempRoot::new();
        let deep = t.write("x/y/z/deep.mp4", &b"dup content".repeat(50));
        let shallow = t.write("top.mp4", &b"dup content".repeat(50));
        let groups = find_duplicates(&[deep.clone(), shallow.clone()], None);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].keeps, vec![shallow]);
        assert_eq!(groups[0].remove, vec![deep]);
    }

    #[test]
    fn same_dir_keeps_original() {
        // 同目录：无副本标记的原版优先（" (1)" 在纯字典序里反而排前面）
        let t = TempRoot::new();
        let orig = t.write("video.mp4", &b"dup content".repeat(50));
        let copy1 = t.write("video (1).mp4", &b"dup content".repeat(50));
        let groups = find_duplicates(&[copy1.clone(), orig.clone()], None);
        assert_eq!(groups[0].keeps, vec![orig]);
        assert_eq!(groups[0].remove, vec![copy1]);
    }

    #[test]
    fn marker_beats_length() {
        let t = TempRoot::new();
        let long_orig = t.write("a very long original name.mp4", &b"dup content".repeat(50));
        let copy1 = t.write("x (1).mp4", &b"dup content".repeat(50));
        let groups = find_duplicates(&[copy1.clone(), long_orig.clone()], None);
        assert_eq!(groups[0].keeps, vec![long_orig]);
        assert_eq!(groups[0].remove, vec![copy1]);
    }

    #[test]
    fn prefers_processed() {
        let t = TempRoot::new();
        let pend = t.write("video.mp4", &b"dup content".repeat(50));
        let proc = t.write("20260907-1200_标题.mp4", &b"dup content".repeat(50));
        let pref: HashSet<String> = [_norm(&proc)].into_iter().collect();
        let groups = find_duplicates(&[pend.clone(), proc.clone()], Some(&pref));
        assert_eq!(groups[0].keeps, vec![proc]);
        assert_eq!(groups[0].remove, vec![pend]);
    }

    #[test]
    fn all_processed_all_kept() {
        let t = TempRoot::new();
        let a = t.write("a.mp4", &b"dup content".repeat(50));
        let b = t.write("b.mp4", &b"dup content".repeat(50));
        let pref: HashSet<String> = [_norm(&a), _norm(&b)].into_iter().collect();
        let groups = find_duplicates(&[a.clone(), b.clone()], Some(&pref));
        let mut keeps = groups[0].keeps.clone();
        keeps.sort();
        let mut expect = vec![a, b];
        expect.sort();
        assert_eq!(keeps, expect);
        assert_eq!(groups[0].remove, Vec::<String>::new());
    }

    #[test]
    fn processed_beats_sort_key() {
        let t = TempRoot::new();
        let pend = t.write("x.mp4", &b"dup content".repeat(50));
        let proc = t.write(
            "a very long processed name here.mp4",
            &b"dup content".repeat(50),
        );
        let pref: HashSet<String> = [_norm(&proc)].into_iter().collect();
        let groups = find_duplicates(&[pend.clone(), proc.clone()], Some(&pref));
        assert_eq!(groups[0].keeps, vec![proc]);
        assert_eq!(groups[0].remove, vec![pend]);
    }

    #[test]
    fn multiple_groups() {
        let t = TempRoot::new();
        let a1 = t.write("a1.mp4", &b"group one content".repeat(40));
        let a2 = t.write("a2.mp4", &b"group one content".repeat(40));
        let b1 = t.write("b1.mp4", &b"group two different".repeat(40));
        let b2 = t.write("b2.mp4", &b"group two different".repeat(40));
        let groups = find_duplicates(&[a1, a2, b1, b2], None);
        assert_eq!(groups.len(), 2);
    }

    #[test]
    fn triple() {
        let t = TempRoot::new();
        let a = t.write("a.mp4", &b"triple".repeat(100));
        let b = t.write("b.mp4", &b"triple".repeat(100));
        let c = t.write("c.mp4", &b"triple".repeat(100));
        let groups = find_duplicates(&[a, b, c], None);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].remove.len(), 2);
    }

    #[test]
    fn empty_input() {
        assert_eq!(find_duplicates(&[], None), Vec::<DupGroup>::new());
    }

    // ═══ move_to_duplicates ═══

    #[test]
    fn move_creates_duplicates_dir() {
        let t = TempRoot::new();
        let a = t.write("keep.mp4", &b"data".repeat(100));
        let b = t.write("dup.mp4", &b"data".repeat(100));
        let (moved, errors) = move_to_duplicates(std::slice::from_ref(&b));
        assert_eq!(moved, vec![b.clone()]);
        assert_eq!(errors, Vec::<String>::new());
        assert!(!Path::new(&b).exists());
        assert!(t.0.path().join(DUPLICATES_DIR).join("dup.mp4").exists());
        assert!(Path::new(&a).exists());
    }

    #[test]
    fn move_handles_name_collision() {
        let t = TempRoot::new();
        let b1 = t.write("a/dup.mp4", &b"data one".repeat(100));
        let b2 = t.write("b/dup.mp4", &b"data two".repeat(100));
        // 两个同名文件，移到同一个 _duplicates（此处分别在各自父目录，不冲突）
        let (moved, errors) = move_to_duplicates(&[b1, b2]);
        assert_eq!(moved.len(), 2);
        assert_eq!(errors, Vec::<String>::new());
    }

    #[test]
    fn move_same_dir_collision_appends_suffix() {
        let t = TempRoot::new();
        let _a = t.write("clip.mp4", &b"same".repeat(100));
        let b = t.write("clip copy.mp4", &b"same".repeat(100));
        let dup_dir = t.0.path().join(DUPLICATES_DIR);
        fs::create_dir_all(&dup_dir).unwrap();
        fs::write(dup_dir.join("clip copy.mp4"), b"pre-existing").unwrap();
        let (moved, _errors) = move_to_duplicates(std::slice::from_ref(&b));
        assert_eq!(moved, vec![b]);
        assert!(dup_dir.join("clip copy_1.mp4").exists());
    }

    #[test]
    fn move_nonexistent_reported_as_error() {
        let t = TempRoot::new();
        let ghost = format!("{}/ghost.mp4", t.root());
        let (moved, errors) = move_to_duplicates(&[ghost]);
        assert_eq!(moved, Vec::<String>::new());
        assert_eq!(errors.len(), 1);
    }

    // ═══ 集成：_duplicates 目录被扫描排除 ═══

    #[test]
    fn collector_skips_duplicates_dir() {
        let t = TempRoot::new();
        t.write("ok.mp4", b"video");
        t.write(&format!("{DUPLICATES_DIR}/dup.mp4"), b"video");
        let result = crate::collector::VideoCollector::collect(&[t.root()]);
        let names: Vec<String> = result
            .iter()
            .map(|p| {
                Path::new(p)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .to_string()
            })
            .collect();
        assert_eq!(names, vec!["ok.mp4".to_string()]);
    }
}
