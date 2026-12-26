/* ════════════════════════════════════════════════════════════
   启动加载态
   ════════════════════════════════════════════════════════════ */
function setLoadHint(text) {
  const el = document.getElementById('load-hint');
  if (el) el.textContent = text;
}
function hideAppLoading() {
  const el = document.getElementById('app-loading');
  if (!el) return;
  el.style.opacity = '0';
  setTimeout(() => el.remove(), 300);
}

const _showJsError = (function() {
  let _errEl = null, _errTimer = null, _errHideTimer = null, _lastMsg = '';
  return function(text) {
    if (text === _lastMsg) return;
    _lastMsg = text;
    if (!_errEl) {
      _errEl = document.createElement('div');
      _errEl.id = 'js-error-bar';
      _errEl.setAttribute('popover', 'manual');
      _errEl.style.cssText = 'position:fixed;bottom:0;left:0;right:0;top:auto;margin:0;width:auto;' +
        'background:#fee;border:0;border-top:2px solid #c00;padding:10px 14px;font:12px monospace;' +
        'color:#900;z-index:99999;white-space:pre-wrap;overflow:visible;pointer-events:none;transition:opacity .3s';
      document.body.appendChild(_errEl);
    }
    _errEl.textContent = text;
    _errEl.style.opacity = '1';
    if (_errEl.showPopover && !_errEl.matches(':popover-open')) _errEl.showPopover();
    clearTimeout(_errTimer);
    clearTimeout(_errHideTimer);
    _errTimer = setTimeout(() => {
      _errEl.style.opacity = '0';
      _lastMsg = '';
      _errHideTimer = setTimeout(() => {
        if (_errEl.showPopover && _errEl.matches(':popover-open')) _errEl.hidePopover();
      }, 320);
    }, 8000);
  };
})();
window.onerror = function(msg, url, line, col, err) {
  _showJsError('JS Error [L' + line + ']: ' + msg);
};
// window.onerror 捕获不到 Promise 拒绝，这里兜底显示
window.addEventListener('unhandledrejection', (e) => {
  const r = e.reason;
  _showJsError('Promise Error: ' + ((r && (r.message || String(r))) || String(r)));
});

/* ════════════════════════════════════════════════════════════
   主题切换
   ════════════════════════════════════════════════════════════ */
let _themeMode = '';
function applyTheme(mode) {
  _themeMode = mode;
  const html = document.documentElement;
  html.classList.remove('dark', 'light');
  if (mode === 'dark') html.classList.add('dark');
  else if (mode === 'light') html.classList.add('light');
  syncTitlebar(mode);
}
function syncTitlebar(mode) {
  let dark;
  if (mode === 'dark') dark = true;
  else if (mode === 'light') dark = false;
  else dark = window.matchMedia('(prefers-color-scheme:dark)').matches;
  apiCall('set_titlebar_dark', dark).catch(() => {});
}
function toggleTheme() {
  const html = document.documentElement;
  const isDark = html.classList.contains('dark') ||
    (!html.classList.contains('light') && window.matchMedia('(prefers-color-scheme:dark)').matches);
  const next = isDark ? 'light' : 'dark';
  applyTheme(next);
  apiCall('save_config', { theme: next }).catch(() => {});
}
function applyDisableAnimation(on) {
  document.documentElement.classList.toggle('no-anim', !!on);
}

/* ════════════════════════════════════════════════════════════
   全局状态
   ════════════════════════════════════════════════════════════ */
const state = {
  pending: [], processed: [], failed: [], stream: [],
  roots: [], adhoc_files: [],
  view: 'pending',
  hasAutoSwitched: false,
  sourceFilter: null,
  selected: new Set(),
  selAnchor: null,
  primaryId: null,
  processing: false,
  stopRequested: false,
  search: '',
  searchMode: 'all',
  sortBy: 'default',
  aiConnected: false,
  llamaSynced: false,
  llamaEnabled: false,
  llamaIntegration: false,
  llamaRunning: false,
  llamaStarting: false,
  llamaPendingLaunch: false,
  llamaParallel: 1,
  pillMode: 'conn',
  settings_tab: 'config',
  active_preset_id: 'default',
  pvDirty: false,
  pvUseExample: false,
  tmItems: [],
  tmMode: 'off',
  tmDisabled: new Set(),
  tmSelected: new Set(),
  tmSelAnchor: null,
  tmSearch: '',
  tmGroupFilter: '',
  tmEditIdx: -1,
  tmAddMode: true,
  tmDirty: false,
  settings_scroll_to: null,
  thumbCache: new Map(),
  taggerEnabled: false,
  taggerCategories: {},           // 视频 ID → 分类（2d/3d/real/cos/unk）
  transcribeEnabled: false,
  transcribeModel: 'whisper-turbo',  // 当前右键转写模型 key（sensevoice 时禁用导出字幕）
  ragVecEnabled: false,
  thumbOptimize: false,
  gpuBusy: false,
  installing: false,
  taggerTaggedIds: new Set(),
  taggerTagNames: {},             // 视频 ID → 标签名列表（英文名+中文名，待处理搜索用）
  transcribeTranscribedIds: new Set(),
  transcribeSilentIds: new Set(),   // 无音频/无语音，导出前的自动转写不再重试
  hfDownloading: false,
  hfDlPct: 0,
  hfDlSpeed: 0,
  dlKind: null,
  settingsOpen: new Set(),
  settingsScroll: 0,
  llamaXargs: [],
  xargSelected: new Set(),
  xargSelAnchor: null,
};
const $ = s => document.querySelector(s);
const $$ = s => Array.from(document.querySelectorAll(s));

const _dlgStack = [];
const _nativeShowModal = HTMLDialogElement.prototype.showModal;
HTMLDialogElement.prototype.showModal = function () {
  const wasOpen = this.open;
  const r = _nativeShowModal.apply(this, arguments);
  if (!wasOpen) {
    const i = _dlgStack.indexOf(this);
    if (i !== -1) _dlgStack.splice(i, 1);
    _dlgStack.push(this);
    for (const el of [document.getElementById('toast-wrap'), document.getElementById('js-error-bar')]) {
      if (el && el.showPopover && el.matches(':popover-open')) {
        el.hidePopover();
        el.showPopover();
      }
    }
  }
  if (!this._stackBound) {
    this._stackBound = true;
    this.addEventListener('close', () => {
      const j = _dlgStack.indexOf(this);
      if (j !== -1) _dlgStack.splice(j, 1);
    });
  }
  return r;
};
function overlayHost() {
  while (_dlgStack.length && !_dlgStack[_dlgStack.length - 1].open) _dlgStack.pop();
  return _dlgStack.length ? _dlgStack[_dlgStack.length - 1] : document.body;
}
document.addEventListener('close', e => {
  if (_tipBox && e.target.contains(_tipBox)) _hideTip();
  const menu = document.getElementById('ctxmenu');
  if (menu && e.target.contains(menu)) menu.style.display = 'none';
}, true);

function initDropdown(el, onChange, noValueActive) {
  const btn = el.querySelector('.dd-btn');
  btn.addEventListener('click', (e) => {
    e.stopPropagation();
    const wasOpen = el.classList.contains('open');
    $$('.dd.open').forEach(d => d.classList.remove('open'));
    if (!wasOpen) {
      _positionPanel(el);
      el.classList.add('open');
    }
  });
  el.addEventListener('click', (e) => {
    const opt = e.target.closest('.dd-opt');
    if (!opt || !el.contains(opt)) return;
    e.stopPropagation();
    if (opt.classList.contains('disabled')) return;
    if (!(noValueActive && opt.dataset.value)) setDropdownValue(el, opt.dataset.value);
    el.classList.remove('open');
    if (onChange) onChange(opt.dataset.value, opt);
  });
}
function _positionPanel(el) {
  const btn = el.querySelector('.dd-btn');
  const panel = el.querySelector('.dd-panel');
  const r = btn.getBoundingClientRect();
  const GAP = 6, EDGE = 8;
  panel.style.position = 'fixed';
  const pw = panel.offsetWidth || 150;
  panel.style.left = Math.min(Math.max(EDGE, r.left), Math.max(EDGE, window.innerWidth - pw - EDGE)) + 'px';
  panel.style.minWidth = r.width + 'px';
  const below = window.innerHeight - r.bottom - GAP - EDGE;
  const above = r.top - GAP - EDGE;
  if (panel.offsetHeight > below && above > below) {
    panel.style.maxHeight = Math.max(120, above) + 'px';
    panel.style.top = Math.max(EDGE, r.top - GAP - panel.offsetHeight) + 'px';
  } else {
    panel.style.maxHeight = Math.max(120, below) + 'px';
    panel.style.top = (r.bottom + GAP) + 'px';
  }
}
function setDropdownValue(el, val) {
  el.querySelectorAll('.dd-opt').forEach(o => o.classList.toggle('active', o.dataset.value === val));
  const active = el.querySelector('.dd-opt.active');
  const label = el.querySelector('.dd-label');
  if (active && label) label.textContent = active.textContent;
}
function setDropdownDisabled(el, val, disabled) {
  const opt = el.querySelector(`.dd-opt[data-value="${val}"]`);
  if (opt) opt.classList.toggle('disabled', disabled);
}
function getDropdownValue(el) {
  const active = el.querySelector('.dd-opt.active');
  return active ? active.dataset.value : '';
}
document.addEventListener('click', () => {
  $$('.dd.open').forEach(d => d.classList.remove('open'));
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') $$('.dd.open').forEach(d => d.classList.remove('open'));
});

let _tipBox = null;
function _placeTip(target) {
  const text = target.getAttribute('data-tip');
  if (!text) return;
  if (target.hasAttribute('data-tip-trunc') && target.scrollWidth - target.clientWidth <= 1) return;
  if (!_tipBox) {
    _tipBox = document.createElement('div');
    _tipBox.className = 'hover-tip';
  }
  const host = overlayHost();
  if (_tipBox.parentNode !== host) host.appendChild(_tipBox);
  _tipBox.classList.toggle('wide', !!(target.classList && target.classList.contains('selected-info')));
  _tipBox.textContent = text;
  _tipBox.classList.add('show');
  const r = target.getBoundingClientRect();
  if (_tipBox.classList.contains('wide')) {
    _tipBox.style.maxWidth = (window.innerWidth - Math.max(8, r.left) - 15) + 'px';
  } else {
    _tipBox.style.maxWidth = '';
  }
  const tw = _tipBox.offsetWidth, th = _tipBox.offsetHeight;
  const left = Math.min(Math.max(8, r.left), window.innerWidth - tw - 8);
  let top = r.top - th - 8;
  const below = top < 8;
  if (below) top = r.bottom + 8;
  top = Math.max(8, Math.min(top, window.innerHeight - th - 8));
  _tipBox.classList.toggle('below', below);
  _tipBox.style.left = left + 'px';
  _tipBox.style.top = top + 'px';
  _tipBox.style.setProperty('--ax', Math.min(Math.max(6, r.left - left + 8), tw - 16) + 'px');
}
function _hideTip() { if (_tipBox) _tipBox.classList.remove('show'); }
document.addEventListener('mouseover', (e) => {
  const t = e.target.closest ? e.target.closest('[data-tip]') : null;
  if (t) _placeTip(t); else _hideTip();
});
document.addEventListener('mouseout', (e) => { if (!e.relatedTarget) _hideTip(); });
document.addEventListener('scroll', _hideTip, true);
document.addEventListener('click', _hideTip, true);

function icon(name, size) {
  let s = size || '1em';
  return '<svg class="ic" style="width:' + s + ';height:' + s + '" aria-hidden="true"><use href="#ic-' + name + '"></use></svg>';
}

function ddArrow(cls) {
  return '<svg class="' + (cls || 'dd-arrow') + '" viewBox="0 0 10 6" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M1 1l4 4 4-4"/></svg>';
}

function _syncToastWrap(wrap) {
  if (!wrap || !wrap.isConnected || !wrap.showPopover) return;
  if (wrap.children.length) {
    if (!wrap.matches(':popover-open')) wrap.showPopover();
  } else if (wrap.matches(':popover-open')) {
    wrap.hidePopover();
  }
}
function toast(msg, kind, replace, dur) {
  let wrap = $('#toast-wrap');
  if (!wrap) {
    wrap = document.createElement('div');
    wrap.id = 'toast-wrap';
    document.body.appendChild(wrap);
  }
  if (!wrap.hasAttribute('popover')) wrap.setAttribute('popover', 'manual');
  if (replace) {
    const st = wrap.querySelectorAll('.toast-item.sticky');
    const t = st.length ? st[0] : wrap.lastChild;
    if (t) t.remove();
  }
  if (wrap.lastChild && wrap.lastChild.textContent === msg) wrap.lastChild.remove();
  const ms = dur !== undefined ? dur : (kind === 'err' ? 4000 : 2600);
  const el = document.createElement('div');
  el.className = 'toast-item' + (ms > 0 ? '' : ' sticky');
  el.textContent = msg;
  wrap.appendChild(el);
  while (wrap.children.length > 4 && !wrap.firstElementChild.classList.contains('sticky')) wrap.firstElementChild.remove();
  _syncToastWrap(wrap);
  requestAnimationFrame(() => el.classList.add('show'));
  if (ms > 0) setTimeout(() => {
    el.classList.remove('show');
    el.classList.add('hide');
    el.addEventListener('transitionend', () => { el.remove(); _syncToastWrap(wrap); }, { once: true });
    setTimeout(() => { el.remove(); _syncToastWrap(wrap); }, 400);
  }, ms);
}
function toastBusy(msg) { toast(msg, null, false, 0); }
function showConfirm(msg, opts) {
  opts = opts || {};
  const bg = $('#confirmBg');
  const okBtn = $('#confirmOk');
  $('#confirmTitle').textContent = opts.title || '确认';
  $('#confirmMsg').textContent = msg;
  okBtn.textContent = opts.okText || '确定';
  okBtn.classList.toggle('danger', !!opts.danger);
  bg.returnValue = '';
  bg.showModal();
  okBtn.focus();
  return new Promise(resolve => {
    okBtn.onclick = () => bg.close('ok');
    $('#confirmCancel').onclick = () => bg.close('cancel');
    bg.addEventListener('close', () => resolve(bg.returnValue === 'ok'), { once: true });
  });
}
function showPrompt(msg, opts) {
  opts = opts || {};
  const bg = $('#promptBg');
  const input = $('#promptInput');
  $('#promptTitle').textContent = opts.title || '输入';
  const msgEl = $('#promptMsg');
  msgEl.textContent = msg || '';
  msgEl.hidden = !msg;
  input.value = opts.defaultValue || '';
  input.placeholder = opts.placeholder || '';
  $('#promptOk').textContent = opts.okText || '确定';
  bg.returnValue = '';
  bg.showModal();
  input.focus();
  input.select();
  return new Promise(resolve => {
    function onOk() {
      const v = input.value.trim();
      if (!v) {
        input.classList.remove('shake');
        void input.offsetWidth;
        input.classList.add('shake');
        setTimeout(() => input.classList.remove('shake'), 400);
        input.focus();
        return;
      }
      bg.close('ok');
    }
    function onCancel() { bg.close('cancel'); }
    function onKey(e) {
      if (e.key === 'Enter') {
        if (e.isComposing || e.keyCode === 229) return;
        e.preventDefault(); onOk();
      }
    }
    bg.addEventListener('close',
      () => resolve(bg.returnValue === 'ok' ? input.value.trim() : null), { once: true });
    $('#promptOk').onclick = onOk;
    $('#promptCancel').onclick = onCancel;
    input.onkeydown = onKey;
  });
}
const _escEl = document.createElement('div');
function esc(s) {
  _escEl.textContent = s == null ? '' : String(s);
  return _escEl.innerHTML.replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}
function fmtDur(sec) {
  if (!sec) return '';
  sec = Math.round(sec);
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  if (h > 0) return h + ':' + String(m).padStart(2, '0') + ':' + String(s).padStart(2, '0');
  return m + ':' + String(s).padStart(2, '0');
}

/* ════════════════════════════════════════════════════════════
   pywebview 桥
   ════════════════════════════════════════════════════════════ */
let _pywebviewApi = null, _bridgeWait = null;
function pywebviewReady(timeout) {
  if (_pywebviewApi) return Promise.resolve(_pywebviewApi);
  if (window.pywebview && window.pywebview.api && typeof window.pywebview.api.scan === 'function') {
    _pywebviewApi = window.pywebview.api;
    return Promise.resolve(_pywebviewApi);
  }
  if (!_bridgeWait) {
    _bridgeWait = new Promise((res) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        _pywebviewApi = window.pywebview.api;
        res(_pywebviewApi);
      };
      window.addEventListener('pywebviewready', finish, { once: true });
      let waited = 0;
      const t = setInterval(() => {
        const api = window.pywebview && window.pywebview.api;
        if (api && typeof api.scan === 'function') {
          clearInterval(t);
          finish();
          return;
        }
        waited += 40;
        if (waited % 10000 < 40) toast('后端就绪较慢，正在等待连接…', 'err');
      }, 40);
    });
  }
  if (timeout && timeout > 0) {
    return Promise.race([
      _bridgeWait,
      new Promise((_, rej) => setTimeout(
        () => rej(new Error('后端启动超时（' + Math.round(timeout / 1000) + 's 未就绪）')),
        timeout))
    ]);
  }
  return _bridgeWait;
}
async function apiCall(method, ...args) {
  const api = await pywebviewReady();
  return await api[method](...args);
}
async function callApi(method, ...args) {
  try {
    return await apiCall(method, ...args);
  } catch (e) {
    toast('操作失败: ' + ((e && e.message) || e), 'err', true);
    return undefined;
  }
}

function createLimiter(max) {
  const queue = [];
  let active = 0;
  const pump = () => {
    while (active < max && queue.length) {
      const run = queue.shift();
      active++;
      run().finally(() => { active--; pump(); });
    }
  };
  return fn => new Promise((resolve, reject) => {
    queue.push(() => fn().then(resolve, reject));
    pump();
  });
}

function makeDebouncedSave(ms, saveNow) {
  let timer = null;
  const runNow = () => {
    clearTimeout(timer);
    timer = null;
    return saveNow();
  };
  return {
    runNow,
    schedule(immediate) {
      if (immediate) return runNow();
      clearTimeout(timer);
      timer = setTimeout(runNow, ms);
    },
    flush() { if (timer) return runNow(); },
  };
}

function pickSelection(sel, anchor, id, e, rangeIds) {
  e = e || {};
  if (e.ctrlKey || e.metaKey) {
    if (sel.has(id)) sel.delete(id);
    else sel.add(id);
    return id;
  }
  if (e.shiftKey && anchor != null) {
    if (rangeIds) {
      const a = rangeIds.indexOf(anchor), b = rangeIds.indexOf(id);
      if (a >= 0 && b >= 0) {
        for (let i = Math.min(a, b); i <= Math.max(a, b); i++) sel.add(rangeIds[i]);
      } else {
        sel.add(id);
      }
      return anchor;
    }
    for (let i = Math.min(anchor, id); i <= Math.max(anchor, id); i++) sel.add(i);
    return anchor;
  }
  if (sel.size === 1 && sel.has(id)) {
    sel.clear();
    return null;
  }
  sel.clear();
  sel.add(id);
  return id;
}

/* ════════════════════════════════════════════════════════════
   后端 → 前端 推送回调
   ════════════════════════════════════════════════════════════ */
const _logBuffers = new WeakMap();
const _logRAF = new WeakMap();
function _flushLog(log, emptySel) {
  _logRAF.delete(log);
  const buf = _logBuffers.get(log);
  if (!buf || !buf.length) return;
  _logBuffers.set(log, []);
  const le = $(emptySel); if (le) le.remove();
  const visible = log.offsetParent !== null;
  const atBottom = visible && (log.scrollHeight - log.scrollTop - log.clientHeight < 40);
  const frag = document.createDocumentFragment();
  for (let i = 0; i < buf.length; i++) {
    const { line, level } = buf[i];
    const d = document.createElement('div');
    d.className = 'ln' + (level ? ' ' + level.toLowerCase() : '');
    d.textContent = line;
    frag.appendChild(d);
  }
  log.appendChild(frag);
  const excess = log.childElementCount - 1000;
  if (excess > 0) {
    const range = document.createRange();
    range.setStartBefore(log.firstChild);
    range.setEndAfter(log.children[excess - 1]);
    range.deleteContents();
  }
  if (atBottom) log.scrollTop = log.scrollHeight;
}
function _appendLogLine(log, emptySel, line, level) {
  let buf = _logBuffers.get(log);
  if (!buf) { buf = []; _logBuffers.set(log, buf); }
  buf.push({ line, level });
  if (buf.length > 1000) buf.splice(0, buf.length - 1000);
  if (_logRAF.has(log)) return;
  _logRAF.set(log, requestAnimationFrame(() => _flushLog(log, emptySel)));
}

let _fileDoneRAF = null;
let _fileDoneNeedRefresh = false;
let _fileDoneRemovedIds = [];
function _flushFileDone() {
  _fileDoneRAF = null;
  const needRefresh = _fileDoneNeedRefresh;
  const removed = _fileDoneRemovedIds;
  _fileDoneNeedRefresh = false;
  _fileDoneRemovedIds = [];
  updateStats();
  if (needRefresh) refreshGridData();
  else if (removed.length) {
    for (let i = 0; i < removed.length; i++) removeFromGrid(removed[i]);
  }
  updateSelectedInfo();
}

window.__ui = {
  appendLog(line, level) {
    const log = $('#log');
    if (!log) return;
    _appendLogLine(log, '#logEmpty', line, level);
  },
  appendLlamaLog(line) {
    const log = $('#llamaLog');
    if (!log) return;
    _appendLogLine(log, '#llamaLogEmpty', line);
  },
  llamaStateChanged() {
    apiCall('get_llama_status').then(st => {
      if (!st) return;
      syncLlamaState(st);
      if (st.starting && state.llamaIntegration) startLlamaPillPolling(true);
    }).catch(() => {});
  },
  setProgress(cur, tot) {
    if (state.stopRequested) return;
    const pct = tot > 0 ? Math.round(cur / tot * 100) : 0;
    $('#prog-bar').style.width = pct + '%';
  },
  installProgress(pct) {
    if (!state.installing) return;
    const bar = $('#prog-bar');
    if (!bar) return;
    bar.className = 'active';
    bar.style.width = Math.max(0, Math.min(100, Number(pct) || 0)) + '%';
  },
  hfDownloadProgress(ev) {
    if (typeof window.__onHfDownloadProgress === 'function') window.__onHfDownloadProgress(ev);
  },
  hfDownloadDone(ev) {
    if (typeof window.__onHfDownloadDone === 'function') window.__onHfDownloadDone(ev);
  },
  transcribeModelProgress(ev) {
    if (typeof window.__onTranscribeModelProgress === 'function') window.__onTranscribeModelProgress(ev);
  },
  transcribeModelDone(ev) {
    if (typeof window.__onTranscribeModelDone === 'function') window.__onTranscribeModelDone(ev);
  },
  similarScanProgress(ev) {
    if (typeof window.__onSimilarScanProgress === 'function') window.__onSimilarScanProgress(ev);
  },
  onFileDone(entry) {
    if (entry.thumb_refresh) state.thumbCache.delete(entry.id);
    const idx = state.pending.findIndex(v => v.path === entry.original_path);
    const src = idx >= 0 ? state.pending[idx] : null;
    if (idx >= 0) state.pending.splice(idx, 1);
    const e = {
      id: entry.id,
      path: entry.new_path,
      name: entry.new_name,
      size: (entry.info && entry.info.size) || 0,
      mtime: (src && src.mtime) || 0,
      duration: (entry.info && entry.info.duration) || 0,
      resolution: (entry.info && entry.info.resolution) || '',
      status: entry.status === 'ok' || entry.status === 'skipped' ? 'processed' : 'failed',
      title: entry.title,
      plot: entry.plot,
      tags: entry.tags || [],
      original_name: entry.original_name,
      processed_at: entry.processed_at,
    };
    if (e.status === 'processed') state.processed.unshift(e);
    else state.failed.unshift(e);
    if (state.view === 'pending') _fileDoneRemovedIds.push(entry.id);
    else if (state.view === e.status) _fileDoneNeedRefresh = true;
    if (!_fileDoneRAF) _fileDoneRAF = requestAnimationFrame(_flushFileDone);
  },
  onProcessDone(summary, scanResult) {
    if (_fileDoneRAF) { cancelAnimationFrame(_fileDoneRAF); _fileDoneRAF = null; }
    _fileDoneNeedRefresh = false;
    _fileDoneRemovedIds = [];
    state.processing = false;
    state.gpuBusy = false;
    state.stopRequested = false;
    $('#prog-bar').className = 'done';
    updateMiniProg();
    updateStartBtn();
    if (scanResult && !scanResult.error) {
      loadFromResult(scanResult, true);
    } else {
      updateStats();
    }
    const ok = summary && summary.ok;
    const okN = summary && summary.ok_count != null ? summary.ok_count : 0;
    const errN = summary && summary.error_count != null ? summary.error_count : 0;
    const cancelN = summary && summary.cancelled_count != null ? summary.cancelled_count : 0;
    let msg = ok ? '自动重命名完成' : '自动重命名结束（有错误）';
    if (!ok && summary && summary.error) msg = summary.error;
    if (errN > 0) msg += `：成功 ${okN}，失败 ${errN}`;
    if (cancelN > 0) msg += `，${cancelN} 个未处理`;
    toast(msg, ok && errN === 0 ? 'ok' : 'err');
  },
};

/* ════════════════════════════════════════════════════════════
   连接检测 / 本地推理启动状态胶囊
   ════════════════════════════════════════════════════════════ */
function withTimeout(promise, ms) {
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new Error('timeout')), ms);
    promise.then(v => { clearTimeout(t); resolve(v); },
                  e => { clearTimeout(t); reject(e); });
  });
}

function updateLlamaPill(st) {
  const dot = $('#conn-dot');
  if (!dot || !st) return;
  let cls, text;
  if (st.starting) {
    cls = 'yellow'; text = '正在启动';
  } else if (st.running) {
    cls = 'green'; text = '运行中';
  } else if (st.launch_failed) {
    cls = 'red'; text = '启动失败';
  } else {
    cls = 'gray'; text = '未启动';
  }
  dot.className = 'conn-dot ' + cls;
  const pill = $('#conn-pill');
  if (pill) {
    pill.setAttribute('aria-label', 'AI 服务：' + text);
    pill.setAttribute('data-tip', 'AI 服务：' + text);
  }
}

function showConnChecking() {
  const dot = $('#conn-dot');
  if (dot) dot.className = 'conn-dot yellow';
  const pill = $('#conn-pill');
  if (pill) {
    pill.setAttribute('aria-label', 'AI 服务：检测中');
    pill.setAttribute('data-tip', 'AI 服务：检测中');
  }
}

let _llamaPollTimer = null;
let _llamaPollToken = 0;
let _llamaPollActive = false;
function startLlamaPillPolling(skipImmediate) {
  if (_llamaPollTimer) { clearTimeout(_llamaPollTimer); _llamaPollTimer = null; }
  _llamaPollActive = true;
  const token = ++_llamaPollToken;
  const tick = async () => {
    if (token !== _llamaPollToken) return;
    if (document.hidden) { _llamaPollTimer = null; return; }
    try {
      const st = await apiCall('get_llama_status');
      if (token !== _llamaPollToken) return;
      if (st) syncLlamaState(st);
      if (!state.llamaIntegration || !st || (!st.starting && !state.llamaPendingLaunch)) {
        stopLlamaPillPolling();
        return;
      }
      _llamaPollTimer = setTimeout(tick, 2000);
    } catch (e) {
      if (token !== _llamaPollToken) return;
      _llamaPollTimer = setTimeout(tick, 5000);
    }
  };
  if (skipImmediate) _llamaPollTimer = setTimeout(tick, 2000);
  else tick();
}
function stopLlamaPillPolling() {
  _llamaPollActive = false;
  _llamaPollToken++;
  if (_llamaPollTimer) { clearTimeout(_llamaPollTimer); _llamaPollTimer = null; }
}
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && _llamaPollActive && !_llamaPollTimer) startLlamaPillPolling();
});

function updateConnectionUI(r) {
  const dot = $('#conn-dot');
  if (!dot) return;
  if (state.llamaIntegration) return;
  state.aiConnected = !!r.ok;
  dot.className = 'conn-dot ' + (r.ok ? 'green' : 'red');
  const pill = $('#conn-pill');
  if (pill) {
    const tip = 'AI 服务：' + (r.ok ? '已连接' : '连接失败');
    pill.setAttribute('aria-label', tip);
    pill.setAttribute('data-tip', tip);
  }
  updateStartBtn();
}

function currentTask() {
  if (state.processing) return 'process';
  if (state.installing) return 'install';
  if (state.gpuBusy) return 'gpu';
  return null;
}

function updateStartBtn() {
  const btn = $('#btn-start');
  if (!btn) return;
  const task = currentTask();
  if (task) {
    btn.disabled = false;
    btn.classList.add('stopping');
    btn.dataset.tip = state.stopRequested ? '正在停止…'
      : task === 'install' ? '停止安装' : '停止自动重命名';
    return;
  }
  btn.classList.remove('stopping');
  const ready = state.llamaIntegration || state.aiConnected;
  btn.disabled = !ready || state.pending.length === 0 || state.llamaPendingLaunch;
  btn.dataset.tip = !ready ? '请等待 AI 服务连接'
    : state.pending.length === 0 ? '请先添加视频'
    : state.llamaPendingLaunch ? '本地推理服务启动中…'
    : state.llamaIntegration && !state.aiConnected ? '本地推理服务未就绪，点击自动启动'
    : '对全部待处理进行自动重命名';
}

let _connInflight = null;
async function checkConnection() {
  if (state.llamaIntegration) return state.llamaRunning;
  if (_connInflight) return _connInflight;
  _connInflight = (async () => {
    try {
      const r = await withTimeout(apiCall('check_connection'), 20000);
      updateConnectionUI(r);
      return r.ok;
    } catch (e) {
      updateConnectionUI({ ok: false });
      return false;
    } finally {
      _connInflight = null;
    }
  })();
  return _connInflight;
}

async function initConnection() {
  try {
    const st = await apiCall('get_llama_status');
    if (st) syncLlamaState(st);
  } catch (e) {  }
  if (state.llamaIntegration) {
    if (state.llamaStarting) startLlamaPillPolling();
    return;
  }
  try {
    const r = await withTimeout(apiCall('check_connection'), 20000);
    updateConnectionUI(r);
  } catch (e) {
    updateConnectionUI({ ok: false });
    await new Promise(res => setTimeout(res, 3000));
    await checkConnection();
  }
}
