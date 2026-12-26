/* ════════════════════════════════════════════════════════════
   列表加载
   ════════════════════════════════════════════════════════════ */
function loadFromResult(result, preserveScroll) {
  if (result.error) { toast('扫描出错: ' + result.error, 'err', true); return; }
  state.pending = result.pending || [];
  state.processed = result.processed || [];
  state.failed = result.failed || [];
  state.stream = result.stream || [];
  state.roots = result.roots || [];
  state.adhoc_files = result.adhoc_files || [];
  if (preserveScroll) {
    if (state.sourceFilter && !state.roots.includes(state.sourceFilter)
        && !state.adhoc_files.includes(state.sourceFilter)) state.sourceFilter = null;
  } else {
    state.sourceFilter = null;
    state.search = '';
    $('#searchInput').value = '';
  }
  const allIds = new Set([...state.pending, ...state.processed, ...state.failed].map(x => x.id));
  state.selected = new Set([...state.selected].filter(id => allIds.has(id)));
  if (state.selAnchor && !allIds.has(state.selAnchor)) state.selAnchor = null;
  if (state.primaryId && !allIds.has(state.primaryId)) state.primaryId = null;
  for (const id of [...state.thumbCache.keys()]) {
    if (!allIds.has(id)) state.thumbCache.delete(id);
  }
  renderSources();
  if (!state.hasAutoSwitched) {
    const total = state.pending.length + state.processed.length + state.failed.length;
    if (total > 0) {
      state.hasAutoSwitched = true;
      if (state.pending.length) state.view = 'pending';
      else if (state.processed.length) state.view = 'processed';
      else state.view = 'failed';
      $$('.pill.clickable[data-view]').forEach(p => {
        const on = p.dataset.view === state.view;
        p.classList.toggle('active', on);
        p.setAttribute('aria-pressed', String(on));
      });
    }
  }
  if (preserveScroll) refreshGridData();
  else renderGrid();
  updateStats();
  updateSelectedInfo();
  refreshTaggerBadges();
}

async function refreshTaggerBadges() {
  if (!state.taggerEnabled) return;
  try {
    const [ids, cats, names] = await Promise.all([
      apiCall('get_tagger_tagged_ids'),
      apiCall('get_tagger_category_ids'),
      apiCall('get_tagger_all_tags'),
    ]);
    if (ids) state.taggerTaggedIds = new Set(ids);
    if (cats) state.taggerCategories = cats;
    if (names) state.taggerTagNames = names;
    if (state.sortBy === 'type_real' || state.sortBy === 'type_anime'
        || (state.search && state.searchMode === 'tagger')) {
      refreshGridData();
    } else {
      _patchVisibleBadges();
    }
  } catch (e) {}
}

async function refreshTranscribeBadges() {
  if (!state.transcribeEnabled) return;
  try {
    const ids = await apiCall('get_transcribe_transcribed_ids');
    if (ids) state.transcribeTranscribedIds = new Set(ids);
    _patchVisibleBadges();
  } catch (e) {}
}

function _patchVisibleBadges() {
  for (const [, card] of _cardMap) {
    const v = card._video;
    if (!v) continue;
    const thumb = card.querySelector('.thumb');
    if (!thumb) continue;
    const inner = _cardBadgesInner(v);
    let box = thumb.querySelector('.badges');
    if (!inner) {
      if (box) box.remove();
    } else if (box) {
      if (box.innerHTML !== inner) box.innerHTML = inner;
    } else {
      box = document.createElement('div');
      box.className = 'badges';
      box.innerHTML = inner;
      thumb.appendChild(box);
    }
  }
}

function currentList() {
  let list;
  if (state.view === 'processed') list = state.processed;
  else if (state.view === 'failed') list = state.failed;
  else list = state.pending;
  if (state.search) {
    const kws = state.search.toLowerCase().split(/\s+/).filter(Boolean);
    if (kws.length) {
      const mode = state.searchMode || 'all';
      list = list.filter(v => {
        if (mode === 'tags') {
          const tags = [
            ...(v.tags || []),
            ...((state.taggerTagNames && state.taggerTagNames[v.id]) || []),
          ].map(t => String(t).toLowerCase());
          return kws.every(k => tags.includes(k));
        }
        if (mode === 'tagger') {
          /* 按角色/IP 标签名（含中文）子串匹配 */
          const names = (state.taggerTagNames[v.id] || []).map(n => (n || '').toLowerCase());
          return names.length > 0 && kws.every(k => names.some(n => n.includes(k)));
        }
        let hay;
        if (mode === 'filename') {
          hay = (v.name || '').toLowerCase();
        } else if (mode === 'title') {
          hay = (v.title || '').toLowerCase();
        } else if (mode === 'plot') {
          hay = (v.plot || '').toLowerCase();
        } else {
          if (state.view === 'processed') {
            hay = ((v.title || '') + ' ' + (v.plot || '') + ' ' + ((v.tags || []).join(' ')) + ' ' + (v.name || '')).toLowerCase();
          } else {
            hay = (v.name || '').toLowerCase();
          }
        }
        return kws.every(k => hay.includes(k));
      });
    }
  }
  if (state.sourceFilter) {
    const sf = state.sourceFilter.toLowerCase().replace(/[\\/]+$/, '');
    list = list.filter(v => {
      const vp = (v.path || '').toLowerCase();
      return vp === sf || vp.startsWith(sf + '\\') || vp.startsWith(sf + '/');
    });
  }
  return _applySort(list);
}

/* ════════════════════════════════════════════════════════════
   排序
   ════════════════════════════════════════════════════════════ */
const _NAME_CMP = new Intl.Collator('zh-CN', { numeric: true, sensitivity: 'base' });

const _dirOf = v => {
  const p = v.path || v.name || '';
  return p.slice(0, p.length - (v.name || '').length);
};

function _markDirBands(list) {
  let band = 0, prev = null;
  for (const v of list) {
    const d = _dirOf(v);
    if (d !== prev) { band = 1 - band; prev = d; }
    v._dirBand = band;
  }
}

function _sortCmp(mode) {
  switch (mode) {
    case 'dir':
      return (a, b) => _NAME_CMP.compare(_dirOf(a), _dirOf(b))
        || _NAME_CMP.compare(a.name, b.name);
    case 'name_asc':       return (a, b) => _NAME_CMP.compare(a.name, b.name);
    case 'name_desc':      return (a, b) => _NAME_CMP.compare(b.name, a.name);
    case 'mtime_desc':     return (a, b) => (b.mtime || 0) - (a.mtime || 0);
    case 'mtime_asc':      return (a, b) => (a.mtime || 0) - (b.mtime || 0);
    case 'size_desc':      return (a, b) => (b.size || 0) - (a.size || 0);
    case 'size_asc':       return (a, b) => (a.size || 0) - (b.size || 0);
    case 'duration_desc':  return (a, b) => (b.duration || 0) - (a.duration || 0);
    case 'duration_asc':   return (a, b) => (a.duration || 0) - (b.duration || 0);
    case 'processed_desc': return (a, b) => (b.processed_at || 0) - (a.processed_at || 0);
    default:               return null;
  }
}

function _taggerCat(v) {
  const c = state.taggerCategories[v.id];
  return (c === 'unk' && state.taggerTaggedIds.has(v.id)) ? 'acg' : c;
}

function _typeRank(v, realFirst) {
  const order = realFirst ? { real: 0, unk: 1, cos: 2, acg: 3, '3d': 4, '2d': 5 }
                          : { '2d': 0, '3d': 1, acg: 2, cos: 3, unk: 4, real: 5 };
  const c = _taggerCat(v);
  return (c && order[c] !== undefined) ? order[c] : 6;  // 未分类垫底
}

function _applySort(list) {
  const mode = state.sortBy || 'default';
  if (mode === 'default' || list.length < 2) return list;
  const arr = list.slice();
  if (mode === 'type_real' || mode === 'type_anime') {
    const realFirst = mode === 'type_real';
    arr.sort((a, b) => _typeRank(a, realFirst) - _typeRank(b, realFirst)
      || _NAME_CMP.compare(a.name, b.name));
  } else {
    const cmp = _sortCmp(mode);
    if (!cmp) return list;
    arr.sort((a, b) => cmp(a, b) || _NAME_CMP.compare(a.name, b.name));
    if (mode === 'dir') _markDirBands(arr);
  }
  return arr;
}

function _sortDim(mode) {
  if (!mode || mode === 'default') return 'default';
  if (mode === 'type_real' || mode === 'type_anime') return 'type';
  return mode.split('_')[0];
}

function _sortLabelFor(mode) {
  switch (mode) {
    case 'name_asc':       return '文件名 ↑';
    case 'name_desc':      return '文件名 ↓';
    case 'dir':            return '目录分组';
    case 'mtime_desc':     return '修改时间 ↓';
    case 'mtime_asc':      return '修改时间 ↑';
    case 'size_desc':      return '文件大小 ↓';
    case 'size_asc':       return '文件大小 ↑';
    case 'duration_desc':  return '视频时长 ↓';
    case 'duration_asc':   return '视频时长 ↑';
    case 'processed_desc': return '处理时间 ↓';
    case 'type_real':      return '类型：非二次元优先';
    case 'type_anime':     return '类型：二次元优先';
    default:               return '默认顺序';
  }
}

const _SORT_DEFAULT_MODE = {
  name: 'name_asc', mtime: 'mtime_desc', size: 'size_desc',
  duration: 'duration_desc', processed: 'processed_desc', type: 'type_real',
  dir: 'dir',
};

function _toggleSortMode(dim, cur) {
  if (dim === 'type') return cur === 'type_real' ? 'type_anime' : 'type_real';
  if (dim === 'dir') return 'dir';
  return cur === dim + '_asc' ? dim + '_desc' : dim + '_asc';
}

function syncSortLabel() {
  const dd = $('#sortSel');
  if (!dd) return;
  const dim = _sortDim(state.sortBy);
  dd.querySelectorAll('.dd-opt').forEach(o =>
    o.classList.toggle('active', o.dataset.value === dim));
  dd.querySelector('.dd-label').textContent = _sortLabelFor(state.sortBy);
}

function updateSortDropdown() {
  const dd = $('#sortSel');
  if (!dd) return;
  const showType = !!state.taggerEnabled && state.view === 'pending';
  const showProcessed = state.view === 'processed';
  dd.querySelectorAll('.dd-opt').forEach(o => {
    const v = o.dataset.value;
    let hidden = false;
    if (v === 'type') hidden = !showType;
    else if (v === 'duration' || v === 'processed') hidden = !showProcessed;
    o.style.display = hidden ? 'none' : '';
  });
  const curOpt = dd.querySelector(`.dd-opt[data-value="${_sortDim(state.sortBy)}"]`);
  if (!curOpt || curOpt.style.display === 'none') {
    state.sortBy = 'default';
  }
  syncSortLabel();
}

/* ════════════════════════════════════════════════════════════
   虚拟滚动引擎
   ════════════════════════════════════════════════════════════ */
const _VS_BUFFER_ROWS = 5;
const _VS_GAP = 14;
const _VS_MIN_COL = 170;
const _VS_META_H = 54;

let _vsList = [];
let _vsCols = 1;
let _vsRowH = 100;
let _vsStartRow = -1;
let _vsEndRow = -1;
let _thumbLoader = null;
let _scrollRAF = null;
let _cardMap = new Map();
let _layoutDirty = true;
let _lastWrapW = 0;

function _calcLayout() {
  const wrap = $('#gridWrap');
  const w = wrap.clientWidth - 28;
  if (w === _lastWrapW && !_layoutDirty) return;
  _lastWrapW = w;
  _layoutDirty = false;
  _vsCols = Math.max(1, Math.floor((w + _VS_GAP) / (_VS_MIN_COL + _VS_GAP)));
  const colW = (w - (_vsCols - 1) * _VS_GAP) / _vsCols;
  const thumbH = colW * 9 / 16;
  _vsRowH = thumbH + _VS_META_H + _VS_GAP;
  if (_vsList.length) {
    const totalRows = Math.ceil(_vsList.length / _vsCols);
    $('#gridInner').style.height = (totalRows * _vsRowH) + 'px';
  }
}

function _markLayoutDirty() { _layoutDirty = true; }

function _calibrateRowH() {
  const grid = $('#grid');
  const cards = grid.querySelectorAll('.card');
  if (cards.length < 2) return;
  let maxH = 0;
  const sampleN = Math.min(cards.length, 3);
  for (let i = 0; i < sampleN; i++) {
    const h = cards[i].getBoundingClientRect().height;
    if (h > maxH) maxH = h;
  }
  const calibrated = maxH + _VS_GAP;
  if (Math.abs(calibrated - _vsRowH) > 1) {
    _vsRowH = calibrated;
    const totalRows = Math.ceil(_vsList.length / _vsCols);
    $('#gridInner').style.height = (totalRows * _vsRowH) + 'px';
    $('#grid').style.transform = `translateY(${_vsStartRow * _vsRowH}px)`;
  }
}

function _renderVisible() {
  const wrap = $('#gridWrap');
  const totalRows = Math.ceil(_vsList.length / _vsCols);
  const scrollTop = wrap.scrollTop;
  const viewH = wrap.clientHeight;

  let startRow = Math.floor(scrollTop / _vsRowH) - _VS_BUFFER_ROWS;
  let endRow = Math.ceil((scrollTop + viewH) / _vsRowH) + _VS_BUFFER_ROWS;
  startRow = Math.max(0, startRow);
  endRow = Math.min(totalRows, endRow);

  if (startRow === _vsStartRow && endRow === _vsEndRow) return;
  _vsStartRow = startRow;
  _vsEndRow = endRow;

  const startIdx = startRow * _vsCols;
  const endIdx = Math.min(endRow * _vsCols, _vsList.length);

  $('#grid').style.transform = `translateY(${startRow * _vsRowH}px)`;

  if (!_thumbLoader) {
    _thumbLoader = new ThumbLoader(6, (v) => {
      if (!v.duration || !v.resolution || !v.codec) loadProbe(v, () => _cardMap.has(v.id));
    });
  }

  const newIds = new Set();
  for (let i = startIdx; i < endIdx; i++) newIds.add(_vsList[i].id);

  for (const [id, card] of _cardMap) {
    if (!newIds.has(id)) {
      card.remove();
      _cardMap.delete(id);
    }
  }

  const grid = $('#grid');
  let anchor = grid.firstChild;
  for (let i = startIdx; i < endIdx; i++) {
    const v = _vsList[i];
    let card = _cardMap.get(v.id);
    if (!card) {
      card = makeCard(v);
      _cardMap.set(v.id, card);
      _thumbLoader.observe(card, v);
    }
    if (card !== anchor) grid.insertBefore(card, anchor);
    else anchor = anchor.nextSibling;
  }
}

function renderGrid() {
  updateSortDropdown();
  _vsList = currentList();
  updateSelectAllBtn();
  const hasSources = state.roots.length || state.adhoc_files.length;
  const showGrid = !!(_vsList.length || hasSources);
  $('#gridWrap').hidden = !showGrid;
  $('#emptyState').hidden = showGrid;

  if (!_vsList.length) {
    $('#grid').replaceChildren();
    $('#gridInner').style.height = '0';
    if (_thumbLoader) _thumbLoader.destroy();
    _thumbLoader = null;
    _cardMap.clear();
    return;
  }
  _markLayoutDirty();
  _calcLayout();
  $('#gridWrap').scrollTop = 0;
  _vsStartRow = -1; _vsEndRow = -1;
  if (_thumbLoader) _thumbLoader.destroy();
  _thumbLoader = null;
  _cardMap.clear();
  $('#grid').replaceChildren();
  _renderVisible();
  _calibrateRowH();
  const grid = $('#grid');
  grid.classList.remove('fade-in');
  void grid.offsetWidth;
  grid.classList.add('fade-in');
}

function refreshGridData() {
  updateSortDropdown();
  _vsList = currentList();
  updateSelectAllBtn();
  const hasSources = state.roots.length || state.adhoc_files.length;
  const showGrid = !!(_vsList.length || hasSources);
  $('#gridWrap').hidden = !showGrid;
  $('#emptyState').hidden = showGrid;
  _vsStartRow = -1; _vsEndRow = -1;
  if (_thumbLoader) _thumbLoader.destroy();
  _thumbLoader = null;
  _cardMap.clear();
  $('#grid').replaceChildren();
  if (!_vsList.length) {
    $('#gridInner').style.height = '0';
    return;
  }
  _markLayoutDirty();
  _calcLayout();
  _renderVisible();
  _calibrateRowH();
}

function removeFromGrid(id) {
  const wasSelected = state.selected.delete(id);
  const idx = _vsList.findIndex(v => v.id === id);
  if (idx >= 0) _vsList.splice(idx, 1);
  if (state.sortBy === 'dir') _markDirBands(_vsList);
  const card = _cardMap.get(id);
  if (card) { card.remove(); _cardMap.delete(id); }
  state.thumbCache.delete(id);
  const totalRows = Math.ceil(_vsList.length / _vsCols);
  $('#gridInner').style.height = (totalRows * _vsRowH) + 'px';
  if (!_vsList.length) {
    renderGrid();
    return;
  }
  _vsStartRow = -1; _vsEndRow = -1;
  _renderVisible();
  if (wasSelected) updateSelectAllBtn();
}

$('#gridWrap').addEventListener('scroll', () => {
  if (_scrollRAF) return;
  _scrollRAF = requestAnimationFrame(() => {
    _scrollRAF = null;
    _renderVisible();
  });
}, { passive: true });

let _resizeRAF = null;
window.addEventListener('resize', () => {
  if (!_vsList.length || _resizeRAF) return;
  _resizeRAF = requestAnimationFrame(() => {
    _resizeRAF = null;
    if (!_vsList.length) return;
    _markLayoutDirty();
    _calcLayout();
    _vsStartRow = -1; _vsEndRow = -1;
    _renderVisible();
  });
});

/* ════════════════════════════════════════════════════════════
   缩略图懒加载
   ════════════════════════════════════════════════════════════ */
class ThumbLoader {
  constructor(maxInflight = 6, onVisible = null) {
    this._maxInflight = maxInflight;
    this._inflight = 0;
    this._queue = [];
    this._queued = new Set();
    this._loading = new Set();
    this._cardVideoMap = new Map();
    this._observer = null;
    this._onVisible = onVisible;
    this._destroyed = false;
  }

  observe(card, video) {
    const cached = state.thumbCache.get(video.id);
    if (cached) {
      this._attachThumb(card, cached, true);
    } else {
      const thumb = card.querySelector('.thumb');
      if (thumb) thumb.classList.add('loading');
    }
    const needProbe = !!(this._onVisible && (!video.duration || !video.resolution || !video.codec));
    if (cached && !needProbe) return;
    this._cardVideoMap.set(video.id, video);
    this._ensureObserver();
    this._observer.observe(card);
  }

  destroy() {
    this._destroyed = true;
    if (this._observer) { this._observer.disconnect(); this._observer = null; }
    this._cardVideoMap.clear();
    this._queue.length = 0;
    this._queued.clear();
    this._inflight = 0;
    this._loading.clear();
  }

  _ensureObserver() {
    if (this._observer) return;
    this._observer = new IntersectionObserver((entries, obs) => {
      if (this._destroyed) return;
      for (const en of entries) {
        const card = en.target;
        const v = this._cardVideoMap.get(card.dataset.id);
        if (!v) continue;
        if (en.isIntersecting) {
          if (!state.thumbCache.has(v.id) && !this._loading.has(v.id) && !this._queued.has(v.id)) {
            this._queued.add(v.id);
            this._queue.push(v);
          }
          if (this._onVisible) this._onVisible(v, card);
        } else {
          if (this._queued.delete(v.id)) {
            const i = this._queue.indexOf(v);
            if (i >= 0) this._queue.splice(i, 1);
          }
          if (!card.isConnected) obs.unobserve(card);
        }
      }
      this._pump();
    }, { root: $('#gridWrap'), rootMargin: '200px', threshold: 0.01 });
  }

  _pump() {
    while (!this._destroyed && this._inflight < this._maxInflight && this._queue.length) {
      const v = this._queue.shift();
      this._queued.delete(v.id);
      this._inflight++;
      this._loadThumb(v).finally(() => {
        if (this._destroyed) return;
        this._inflight--;
        this._pump();
      });
    }
  }

  async _loadThumb(v) {
    if (this._destroyed || this._loading.has(v.id)) return;
    const cached = state.thumbCache.get(v.id);
    if (cached) {
      const card = _cardMap.get(v.id);
      if (card) this._attachThumb(card, cached, true);
      return;
    }
    this._loading.add(v.id);
    try {
      const url = await apiCall('get_thumb', v.path, v.id);
      if (this._destroyed) return;
      if (!url) {
        const card = _cardMap.get(v.id);
        if (card) { const t = card.querySelector('.thumb'); if (t) t.classList.remove('loading'); }
        return;
      }
      state.thumbCache.set(v.id, url);
      const card = _cardMap.get(v.id);
      if (!card) return;
      this._attachThumb(card, url);
    } catch (e) {
      if (this._destroyed) return;
      const card = _cardMap.get(v.id);
      if (card) { const t = card.querySelector('.thumb'); if (t) t.classList.remove('loading'); }
    } finally { this._loading.delete(v.id); }
  }

  _attachThumb(card, url, instant) {
    const thumb = card.querySelector('.thumb');
    if (!thumb || thumb.querySelector('img')) return;
    const img = document.createElement('img');
    img.alt = '';
    img.decoding = 'async';
    const onReady = () => applyPortraitThumb(thumb, img, url);
    if (instant) {
      img.classList.add('loaded');
      img.onload = onReady;
      img.src = url;
      thumb.classList.remove('loading');
      const ph = thumb.querySelector('.ph');
      if (ph) ph.remove();
    } else {
      img.onload = () => {
        img.classList.add('loaded');
        thumb.classList.remove('loading');
        const ph = thumb.querySelector('.ph');
        if (ph) ph.remove();
        onReady();
      };
      img.src = url;
    }
    thumb.insertBefore(img, thumb.firstChild);
  }
}

function applyPortraitThumb(thumb, img, url) {
  if (!img.naturalWidth || thumb.querySelector('.thumb-bg')) return;
  const r = img.naturalWidth / img.naturalHeight;
  if (r >= 1) return;
  thumb.classList.add('portrait');
  img.style.setProperty('--pw', (r >= 8 / 9 ? r * 56.25 : 70).toFixed(2) + '%');
  const bg = document.createElement('img');
  bg.className = 'thumb-bg';
  bg.alt = '';
  bg.decoding = 'async';
  bg.src = url;
  thumb.insertBefore(bg, img);
}

/* ════════════════════════════════════════════════════════════
   卡片创建
   ════════════════════════════════════════════════════════════ */
function _cardBadgesInner(v) {
  const cat = _taggerCat(v);
  const tagged = state.taggerTaggedIds.has(v.id);
  let taggerBadge = '';
  if (cat === '2d') taggerBadge += '<span class="tag-badge anime" data-tip="分类为 2D 动漫画面">2D</span>';
  else if (cat === '3d') taggerBadge += '<span class="tag-badge d3" data-tip="分类为 3D 动漫画面">3D</span>';
  else if (cat === 'real') taggerBadge += '<span class="tag-badge real" data-tip="分类为真实拍摄画面">REAL</span>';
  else if (cat === 'cos') taggerBadge += '<span class="tag-badge cos" data-tip="真实画面且识别到角色/IP（REAL+IP）">COS</span>';
  else if (cat === 'acg') taggerBadge += '<span class="tag-badge anime" data-tip="画面类型无法判定且识别到角色/IP">ACG</span>';
  else if (cat === 'unk') taggerBadge += '<span class="tag-badge unc" data-tip="画面类型无法判定">UNK</span>';
  if (tagged) taggerBadge += '<span class="tag-badge tagger" data-tip="已获取角色/IP标签">IP</span>';
  const ccBadge = state.transcribeTranscribedIds.has(v.id) ? '<span class="tag-badge cc" data-tip="已获取语音转写">CC</span>' : '';
  const stBadge = v.status === 'failed' ? '<span class="tag-badge failed" data-tip="自动重命名失败，位于 _failed 目录">FAIL</span>'
    : v.status === 'duplicate' ? '<span class="tag-badge dup" data-tip="去重移除，位于 _duplicates 目录">DUP</span>' : '';
  return taggerBadge + ccBadge + stBadge;
}

function makeCard(v) {
  const card = document.createElement('div');
  card.className = 'card' + (state.selected.has(v.id) ? ' selected' : '')
    + (state.sortBy === 'dir' && v._dirBand ? ' band' : '');
  card.tabIndex = 0;
  card.setAttribute('role', 'button');
  card.setAttribute('aria-label', v.name);
  card.dataset.id = v.id;
  card.dataset.path = v.path;
  card._video = v;
  const dotIdx = v.name.lastIndexOf('.');
  const displayName = v.title || (dotIdx > 0 ? v.name.slice(0, dotIdx) : v.name);
  const ext = dotIdx > 0 ? v.name.slice(dotIdx + 1).toUpperCase() : '';
  v._ext = ext;
  const meta = _cardMeta(v);
  const durBadge = v.duration ? `<span class="dur-badge">${fmtDur(v.duration)}</span>` : '';
  const badgesInner = _cardBadgesInner(v);
  const badges = badgesInner ? `<div class="badges">${badgesInner}</div>` : '';
  card.innerHTML = `
    <div class="thumb"><div class="ph">${icon('clapper','26px')}</div>${badges}</div>
    <div class="meta">
      <div class="name" data-tip="${esc(v.name)}" data-tip-trunc>${esc(displayName)}</div>
      <div class="stem">${esc(meta) || '—'}</div>
    </div>${durBadge}`;
  return card;
}

function _cardMeta(v) {
  const parts = [];
  if (v.resolution) parts.push(v.resolution);
  if (v._ext) parts.push(v._ext);
  if (v.codec) parts.push(v.codec.toUpperCase());
  return parts.join(' · ');
}

const _probeLimit = createLimiter(4);
const _probeInflight = new Map();
function loadProbe(v, wanted) {
  if (_probeInflight.has(v.id)) return _probeInflight.get(v.id);
  const p = _probeLimit(() => wanted && !wanted() ? Promise.resolve(null) : apiCall('get_probe', v.path, v.id)).then(r => {
    if (r && r.info) {
      const info = r.info;
      v.duration = info.duration || 0;
      if (info.size != null) v.size = info.size;
      v.resolution = info.resolution || '';
      v.codec = info.codec || '';
      v.audio_codec = info.audio_codec || '';
      v.has_audio = !!info.has_audio;
      const card = _cardMap.get(v.id);
      if (card) {
        const stem = card.querySelector('.stem');
        if (stem) stem.textContent = _cardMeta(v) || '—';
        if (v.duration) {
          let badge = card.querySelector('.dur-badge');
          if (!badge) {
            badge = document.createElement('span');
            badge.className = 'dur-badge';
            card.appendChild(badge);
          }
          badge.textContent = fmtDur(v.duration);
        }
      }
    }
  }).catch(() => {}).finally(() => _probeInflight.delete(v.id));
  _probeInflight.set(v.id, p);
  return p;
}

/* ════════════════════════════════════════════════════════════
   事件委托
   ════════════════════════════════════════════════════════════ */
const _EMPTY_DETAIL = '<div class="empty">点击「已处理」中的视频查看详情</div>';
function renderDetailForSelection(v) {
  const collapsed = $('#pane-bottom').classList.contains('collapsed');
  if (state.selected.size === 0) {
    $('#detail').innerHTML = _EMPTY_DETAIL;
  } else if (state.selected.size === 1 && v.status === 'processed') {
    showDetail(v, collapsed);
  } else if (state.selected.size === 1 && v.status === 'pending'
             && (state.taggerEnabled || state.transcribeEnabled)) {
    showPendingDetail(v, collapsed);
  } else if (v.status !== 'processed') {
    $('#detail').innerHTML = _EMPTY_DETAIL;
  }
}
$('#grid').addEventListener('click', e => {
  const card = e.target.closest('.card');
  if (!card || !card._video) return;
  selectCard(card._video, e);
});
$('#grid').addEventListener('dblclick', e => {
  const card = e.target.closest('.card');
  if (!card || !card._video) return;
  const v = card._video;
  if (!state.selected.has(v.id)) {
    state.selected = new Set([v.id]);
    state.selAnchor = v.id;
    state.primaryId = v.id;
    refreshSelectionUI();
  }
  if (v.status !== 'processed' && v.status !== 'pending') {
    callApi('play_video', v.path);
    return;
  }
  switchTab('detail');
  renderDetailForSelection(v);
});
$('#grid').addEventListener('contextmenu', e => {
  const card = e.target.closest('.card');
  if (!card || !card._video) return;
  e.preventDefault();
  showContextMenu(e, card._video);
});
$('#grid').addEventListener('keydown', e => {
  if (e.key !== 'Enter' && e.key !== ' ') return;
  const card = e.target.closest('.card');
  if (!card || !card._video) return;
  e.preventDefault();
  selectCard(card._video, e);
});

/* ════════════════════════════════════════════════════════════
   选择逻辑
   ════════════════════════════════════════════════════════════ */
function findVideoById(id) {
  for (const arr of [state.processed, state.failed, state.pending]) {
    const v = arr.find(x => x.id === id);
    if (v) return v;
  }
  return null;
}
function videoIndex() {
  const byId = new Map();
  for (const arr of [state.pending, state.failed, state.processed]) {
    for (const v of arr) byId.set(v.id, v);
  }
  return byId;
}
function findVideosById(ids) {
  const byId = videoIndex();
  return ids.map(id => byId.get(id));
}
function updateSelectedInfo() {
  const el = $('#selectedInfo');
  if (!el) return;
  const n = state.selected.size;
  if (n === 0) { el.textContent = ''; el.hidden = true; return; }
  el.hidden = false;
  if (n > 1) { el.textContent = `已选 ${n} 个视频`; return; }
  const v = findVideoById(state.primaryId);
  if (v) {
    const txt = v.path || '';
    el.textContent = txt;
    el.dataset.tip = txt;
  } else { el.textContent = ''; el.dataset.tip = ''; }
}
function refreshSelectionUI() {
  $('#grid').querySelectorAll('.card').forEach(c =>
    c.classList.toggle('selected', state.selected.has(c.dataset.id)));
  updateSelectedInfo();
  updateSelectAllBtn();
}
function updateSelectAllBtn() {
  const btn = $('#btn-select-all');
  if (!btn) return;
  const all = _vsList.length > 0 && _vsList.every(x => state.selected.has(x.id));
  const tip = all ? '取消全选' : '全选 (Ctrl+A)';
  btn.dataset.tip = tip;
  btn.setAttribute('aria-label', tip);
  btn.querySelector('use').setAttribute('href', all ? '#ic-deselect-all' : '#ic-select-all');
}
function selectAllVisible() {
  if (!_vsList.length) return;
  state.selected = new Set(_vsList.map(x => x.id));
  state.primaryId = _vsList[_vsList.length - 1].id;
  refreshSelectionUI();
}
function deselectAllVisible() {
  _vsList.forEach(x => state.selected.delete(x.id));
  if (!state.selected.size) {
    state.selAnchor = null;
    state.primaryId = null;
    $('#detail').innerHTML = _EMPTY_DETAIL;
  }
  refreshSelectionUI();
}
$('#btn-select-all').addEventListener('click', () => {
  if (_vsList.length && _vsList.every(x => state.selected.has(x.id))) deselectAllVisible();
  else selectAllVisible();
});
function selectCard(v, ev) {
  ev = ev || {};
  const id = v.id;
  const shiftRange = ev.shiftKey && !ev.ctrlKey && !ev.metaKey && state.selAnchor != null;
  const plain = !(ev.ctrlKey || ev.metaKey) && !shiftRange;
  if (plain && ev.detail > 1) return;
  state.selAnchor = pickSelection(state.selected, state.selAnchor, id, ev, _vsList.map(x => x.id));
  state.primaryId = shiftRange ? id : state.selAnchor;
  refreshSelectionUI();
  renderDetailForSelection(v);
}
document.addEventListener('keydown', e => {
  const tag = (e.target.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'a') {
    if (_vsList.length) {
      e.preventDefault();
      selectAllVisible();
    }
  }
});

initDropdown($('#sortSel'), dim => {
  const cur = state.sortBy || 'default';
  let mode;
  if (dim === 'default') mode = 'default';
  else if (_sortDim(cur) === dim) mode = _toggleSortMode(dim, cur);
  else mode = _SORT_DEFAULT_MODE[dim] || 'default';
  state.sortBy = mode;
  syncSortLabel();
  renderGrid();
});

/* ════════════════════════════════════════════════════════════
   视图切换
   ════════════════════════════════════════════════════════════ */
function switchView(view) {
  const prev = state.view;
  state.view = view;
  state.selected = new Set();
  state.selAnchor = null;
  state.primaryId = null;
  $$('.pill.clickable[data-view]').forEach(p => {
    const on = p.dataset.view === view;
    p.classList.toggle('active', on);
    p.setAttribute('aria-pressed', String(on));
  });
  syncSearchModes();
  renderGrid();
  renderSources();
  updateStats();
  updateSelectedInfo();
  $('#detail').innerHTML = _EMPTY_DETAIL;
  if (prev === 'processed' && view === 'pending'
      && !$('#pane-bottom').classList.contains('collapsed')
      && $('#tab-detail').classList.contains('active')) {
    gotoLog();
  }
}
function switchTab(tab) {
  $$('.tab[data-tab]').forEach(t => t.classList.toggle('active', t.dataset.tab === tab));
  $('#body-progress').classList.toggle('active', tab === 'progress');
  $('#body-llama').classList.toggle('active', tab === 'llama');
  $('#body-detail').classList.toggle('active', tab === 'detail');
  setBottomCollapsed(false);
  const log = tab === 'progress' ? $('#log') : (tab === 'llama' ? $('#llamaLog') : null);
  if (log) requestAnimationFrame(() => {
    log.scrollTop = log.scrollHeight;
    requestAnimationFrame(() => { log.scrollTop = log.scrollHeight; });
  });
}
function gotoLog() {
  switchTab('progress');
}
$('#tab-progress').addEventListener('click', () => switchTab('progress'));
$('#tab-llama').addEventListener('click', () => switchTab('llama'));
$('#tab-detail').addEventListener('click', () => switchTab('detail'));

function updateLlamaLogTab(visible) {
  const btn = $('#tab-llama');
  if (!btn) return;
  btn.hidden = !visible;
  if (!visible && btn.classList.contains('active')) switchTab('progress');
}
function updateMiniProg() {
  const el = $('#miniProg'), arc = $('#miniProgArc');
  const box = $('#miniProgBox');
  if (!el) return;
  if (state.hfDownloading) {
    box.classList.add('show', 'dl');
    if (arc) arc.style.strokeDashoffset =
      (71.98 * (1 - Math.min(100, state.hfDlPct) / 100)).toFixed(2);
    const mpTxt = $('#miniProgPct');
    if (mpTxt) mpTxt.textContent = Math.round(state.hfDlPct);
    el.dataset.tip = '正在后台下载模型…'
      + (state.hfDlSpeed ? ` ${_hfFmtSize(state.hfDlSpeed)}/s` : '');
    return;
  }
  box.classList.remove('show', 'dl');
  el.dataset.tip = '';
}
let _collapseAccum = 0, _collapseTimer = null;
function setBottomCollapsed(v) {
  $('#pane-bottom').classList.toggle('collapsed', v);
  const b = $('#btn-collapse');
  if (!b) return;
  b.classList.toggle('collapsed', v);
  b.dataset.tip = v ? '展开面板' : '收起面板';
}
$('#btn-collapse').addEventListener('click', () =>
  setBottomCollapsed(!$('#pane-bottom').classList.contains('collapsed')));
setBottomCollapsed($('#pane-bottom').classList.contains('collapsed'));
$('.pane.top').addEventListener('wheel', (e) => {
  if ($('#pane-bottom').classList.contains('collapsed')) return;
  if (e.target.closest('#sourceBar')) return;
  _collapseAccum += Math.abs(e.deltaY);
  clearTimeout(_collapseTimer);
  _collapseTimer = setTimeout(() => { _collapseAccum = 0; }, 500);
  if (_collapseAccum >= _vsRowH * 5) {
    setBottomCollapsed(true);
    _collapseAccum = 0;
  }
}, { passive: true });
function updateStats() {
  $('#stat-pending').textContent = state.pending.length;
  $('#stat-processed').textContent = state.processed.length;
  $('#stat-failed').textContent = state.failed.length;
  const _sp = { pending: state.pending.length, processed: state.processed.length, failed: state.failed.length };
  $$('.stats .pill[data-view]').forEach(p =>
    p.classList.toggle('has-items', (_sp[p.dataset.view] || 0) > 0));
  updateStartBtn();
  const fp = $('#folderPath');
  const hasSrc = !!(state.roots.length || state.adhoc_files.length);
  if (hasSrc) {
    fp.hidden = false;
    fp.innerHTML = '文件管理 ' + ddArrow('chevron');
    fp.classList.toggle('has-fix', (state.stream || []).length > 0);
  } else {
    fp.hidden = true;
    fp.classList.remove('has-fix');
  }
}

const _EMPTY_TIPS = [
  '点击左上按钮配置AI服务或下载本地推理模块',
  '可按住 Ctrl 或 Shift 进行多选，Ctrl+A 全选',
  '选中一个或多个视频卡片后，右键查看更多选项',
  '双击视频卡片可展开详情界面',
];
let _emptyTipIdx = 0;
setInterval(() => {
  const el = document.getElementById('emptyTip');
  if (!el || $('#emptyState').hidden) return;
  el.classList.add('blend');
  setTimeout(() => {
    _emptyTipIdx = (_emptyTipIdx + 1) % _EMPTY_TIPS.length;
    el.textContent = _EMPTY_TIPS[_emptyTipIdx];
    el.classList.remove('blend');
  }, 360);
}, 6000);
