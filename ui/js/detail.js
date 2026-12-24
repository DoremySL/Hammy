/* ════════════════════════════════════════════════════════════
   详情
   ════════════════════════════════════════════════════════════ */
let _detailSeq = 0;
let _detailCtx = { vid: null, processed: false };

$('#detail').addEventListener('click', e => {
  const ch = e.target.closest('.chip');
  if (!ch) return;
  if (ch.hasAttribute('data-tag')) {
    onTagClick(ch.dataset.tag);
  } else if (ch.hasAttribute('data-tagger-tag')) {
    if (_detailCtx.processed) onTagClick(ch.dataset.zh || ch.dataset.taggerTag);
    else onTaggerTagClick(ch.dataset.taggerTag);
  }
});
$('#detail').addEventListener('contextmenu', e => {
  const ch = e.target.closest('.chip');
  if (!ch) return;
  if (ch.hasAttribute('data-tag')) {
    const tag = ch.dataset.tag;
    showChipMenu(e, tag, { onDelete: () => deleteProcessedTag(_detailCtx.vid, tag) });
  } else if (ch.hasAttribute('data-tagger-tag')) {
    const mapped = !!ch.dataset.zh;
    const vid = _detailCtx.vid, group = ch.dataset.group, name = ch.dataset.taggerTag;
    showChipMenu(e, name,
      { webSearch: true, edit: mapped, asRelated: !mapped,
        group: mapped ? '' : 'Hammy-tagger-G',
        onDelete: () => deleteTaggerTag(vid, group, name) });
  }
});

const PROCESSED_TAGGER_GROUPS = ['ip_tags', 'character_tags']; // Hammy-tagger 分组

function _normTagKey(s) {
  return String(s || '').trim().toLowerCase();
}

function _taggerChip(t, group, extraClass, zhOnly) {
  // data-tagger-tag=英文映射键；data-group=所属段；data-zh=库中文名；data-tip=词条描述
  const label = zhOnly ? (t.zh || t.name) : (t.zh ? `${t.zh} / ${t.name}` : t.name);
  const score = zhOnly ? '' :
    ` <small>${t.score != null ? (t.score * 100).toFixed(0) : '—'}%</small>`;
  return `<button class="chip${extraClass ? ' ' + extraClass : ''}" data-tagger-tag="${esc(t.name)}" data-group="${group}"${t.zh ? ` data-zh="${esc(t.zh)}"` : ''}${t.desc ? ` data-tip="${esc(t.desc)}"` : ''}>${esc(label)}${score}</button>`;
}

function _mergeProcessedTags(v, tagger) {
  const seen = new Set();
  const out = [];
  for (const raw of v.tags || []) {
    const label = String(raw || '').trim();
    const key = _normTagKey(label);
    if (!key || seen.has(key)) continue;
    seen.add(key);
    out.push({ llm: label });
  }
  if (tagger && tagger.ok) {
    for (const group of PROCESSED_TAGGER_GROUPS) {
      for (const t of tagger[group] || []) {
        const name = String(t.name || '').trim();
        const zh = String(t.zh || '').trim();
        const keys = [_normTagKey(name), _normTagKey(zh)].filter(Boolean);
        if (!keys.length || keys.some(k => seen.has(k))) continue;
        keys.forEach(k => seen.add(k));
        out.push({ tag: t, group });
      }
    }
  }
  return out;
}

function _renderProcessedDetail(v, tagger) {
  _detailCtx = { vid: v.id, processed: true };
  const d = $('#detail');
  const chips = _mergeProcessedTags(v, tagger).map(it => it.llm != null
    ? `<button class="chip" data-tag="${esc(it.llm)}">${esc(it.llm)}</button>`
    : _taggerChip(it.tag, it.group, 'tagger', true)).join('');
  d.innerHTML = `
    <div class="row">
      <div class="chips">${chips || '<span class="filemeta">无标签</span>'}</div>
    </div>
    <div class="row">
      <div class="plot">${esc(v.plot || '—')}</div>
    </div>`;
  if (state.primaryId === v.id && state.selected.size === 1) {
    const si = $('#selectedInfo');
    if (si) {
      const txt = v.path || '';
      si.hidden = false;
      si.textContent = txt;
      si.dataset.tip = txt;
    }
  }
}

function showDetail(v, quiet) {
  if (v.status === 'pending' && (state.transcribeEnabled || state.taggerEnabled)) {
    showPendingDetail(v, quiet);
    return;
  }
  const seq = ++_detailSeq;
  if (!quiet) switchTab('detail');
  _renderProcessedDetail(v, null);
  if (state.taggerEnabled) {
    apiCall('get_tagger_tags', v.id).then(r => {
      if (seq !== _detailSeq || state.primaryId !== v.id || state.selected.size !== 1) return;
      if (r && r.ok && ((r.ip_tags && r.ip_tags.length) || (r.character_tags && r.character_tags.length))) {
        _renderProcessedDetail(v, r);
      }
    }).catch(() => {});
  }
}

async function showPendingDetail(v, quiet) {
  const seq = ++_detailSeq;
  if (!quiet) switchTab('detail');
  const d = $('#detail');
  d.innerHTML = '<div class="empty">加载中…</div>';

  let tagger = null, transcript = null;
  const [p, w] = await Promise.all([
    state.taggerEnabled ? apiCall('get_tagger_tags', v.id).catch(() => null) : null,
    state.transcribeEnabled ? apiCall('get_transcribe_transcript', v.id).catch(() => null) : null,
  ]);
  if (seq !== _detailSeq) return;
  tagger = p; transcript = w;

  const taggerDone = !!(tagger && tagger.ok);
  const showTagger = taggerDone &&
    ((tagger.character_tags && tagger.character_tags.length)
     || (tagger.ip_tags && tagger.ip_tags.length)
     || (tagger.general_tags && tagger.general_tags.length));
  const hasTranscript = transcript && transcript.ok && transcript.text;

  if (!showTagger && !hasTranscript) {
    const hints = [];
    if (state.taggerEnabled && !taggerDone) hints.push('右键「生成辅助分类标签」');
    if (state.transcribeEnabled) hints.push('右键「语音转写」');
    d.innerHTML = `<div class="empty">该视频暂无分析数据` +
      (hints.length ? `<br/><span style="font-size:11px;color:var(--faint)">${hints.join(' / ')}</span>` : '') +
      `</div>`;
    return;
  }

  let html = '';
  if (showTagger) {
    const merged = [
      ...(tagger.ip_tags || []).map(t => _taggerChip(t, 'ip_tags')),
      ...(tagger.character_tags || []).map(t => _taggerChip(t, 'character_tags')),
    ].join('') || '<span class="filemeta">未识别到角色 / IP</span>';
    html += `
    <div class="row">
      <h4>角色 / IP 标签</h4>
      <div class="chips">${merged}</div>
    </div>`;
    const genTags = (tagger.general_tags || []).map(t => _taggerChip(t, 'general_tags')).join('');
    if (genTags) {
      html += `
    <div class="row">
      <h4>General 标签</h4>
      <div class="chips">${genTags}</div>
    </div>`;
    }
  }
  if (hasTranscript) {
    const lang = transcript.language ? ` <small style="color:var(--faint)">(${esc(transcript.language)})</small>` : '';
    html += `
    <div class="row">
      <h4>语音转写${lang}</h4>
      <div class="transcript-box">${esc(transcript.text)}</div>
    </div>`;
  }
  _detailCtx = { vid: v.id, processed: false };
  d.innerHTML = html;
}

async function deleteProcessedTag(vid, tag) {
  const r = await callApi('delete_history_tag', vid, tag);
  if (!r || !r.ok) { toast('删除失败: ' + ((r && r.error) || '未知错误'), 'err'); return; }
  const v = findVideoById(vid);
  if (v) v.tags = (v.tags || []).filter(t => String(t).trim() !== tag);
  if (state.search && state.view === 'processed'
      && (state.searchMode === 'tags' || state.searchMode === 'all')) {
    refreshGridData();
  }
  if (v && state.primaryId === vid && state.selected.size === 1) {
    renderDetailForSelection(v);
  }
  toast(`已删除: ${tag}`, 'ok');
}

async function webSearchTag(name) {
  try {
    const r = await apiCall('open_bing_search', name);
    if (!r || !r.ok) toast('打开浏览器失败: ' + ((r && r.error) || '未知错误'), 'err');
  } catch (e) {
    toast('打开浏览器失败: ' + ((e && e.message) || e), 'err');
  }
}

function onTagClick(tag) {
  setDropdownValue($('#searchMode'), 'tags');
  expandSearch();
  $('#searchInput').value = tag;
  $('#searchInput').placeholder = '空格分隔多关键词';
  state.search = tag;
  state.searchMode = 'tags';
  $('#searchInput').focus();
  if (state.view !== 'processed') {
    switchView('processed');
  } else {
    renderGrid();
  }
}

function onTaggerTagClick(name) {
  setDropdownValue($('#searchMode'), 'tagger');
  expandSearch();
  $('#searchInput').value = name;
  $('#searchInput').placeholder = '空格分隔多关键词';
  state.search = name;
  state.searchMode = 'tagger';
  $('#searchInput').focus();
  if (state.view !== 'pending') {
    switchView('pending');
  } else {
    renderGrid();
  }
}

/* ════════════════════════════════════════════════════════════
   搜索栏交互
   ════════════════════════════════════════════════════════════ */
/* 搜索模式按视图启停：标签/标题/简介仅已处理视图；角色/IP/泛化 仅待处理视图且启用 tagger */
function syncSearchModes() {
  const dd = $('#searchMode');
  if (!dd) return;
  const inProcessed = state.view === 'processed';
  const showTagger = state.view === 'pending' && state.taggerEnabled;
  ['tags', 'title', 'plot'].forEach(m => setDropdownDisabled(dd, m, !inProcessed));
  setDropdownDisabled(dd, 'tagger', !showTagger);
  const mode = state.searchMode || 'all';
  const ok = mode === 'all' || mode === 'filename'
    || (inProcessed && ['tags', 'title', 'plot'].includes(mode))
    || (showTagger && mode === 'tagger');
  if (!ok) {
    state.searchMode = 'all';
    setDropdownValue(dd, 'all');
  }
}

function expandSearch() {
  const w = $('#searchWidget');
  if (!w) return;
  w.classList.add('open');
  const inp = $('#searchInput');
  if (!inp || document.activeElement === inp) return;
  inp.focus();
  if (document.activeElement !== inp) requestAnimationFrame(() => inp.focus());
}
function collapseSearch(force) {
  const w = $('#searchWidget');
  if (!w) return;
  const inp = $('#searchInput');
  if (!force && inp && inp.value) return;
  w.classList.remove('open');
}
$('#btn-search-toggle').addEventListener('click', (e) => {
  e.stopPropagation();
  if ($('#searchWidget').classList.contains('open')) collapseSearch(true);
  else expandSearch();
});
document.addEventListener('click', (e) => {
  if (!$('#searchWidget').classList.contains('open')) return;
  if (e.target.closest('#searchWidget')) return;
  collapseSearch();
});
document.addEventListener('keydown', (e) => {
  if (e.key !== 'Escape' || !$('#searchWidget').classList.contains('open')) return;
  if (document.querySelector('dialog[open]')) return;
  collapseSearch(true);
});
initDropdown($('#searchMode'), val => {
  state.searchMode = val;
  renderGrid();
});
let _searchTimer;
$('#searchInput').addEventListener('input', e => {
  clearTimeout(_searchTimer);
  _searchTimer = setTimeout(() => {
    state.search = e.target.value;
    renderGrid();
  }, 150);
});
$('#searchInput').addEventListener('focus', () => {
  $('#searchInput').placeholder = '空格分隔多关键词';
});
$('#searchInput').addEventListener('blur', () => {
  if (!$('#searchInput').value) $('#searchInput').placeholder = '搜索…';
});
$('#btn-clear-search').addEventListener('click', () => {
  clearTimeout(_searchTimer);
  state.search = '';
  $('#searchInput').value = '';
  $('#searchInput').placeholder = '空格分隔多关键词';
  renderGrid();
  $('#searchInput').focus();
});
