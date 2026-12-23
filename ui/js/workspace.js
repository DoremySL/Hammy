/* ════════════════════════════════════════════════════════════
   设置 Modal - 缓存清理页
   ════════════════════════════════════════════════════════════ */

const CW_CACHES = [
  { key: 'thumb',   title: '缩略图',   unit: '个', color: 'var(--accent)',   desc: '删除后查看视频时重新生成' },
  { key: 'probe',   title: '探针缓存', unit: '个', color: 'var(--ok)',       desc: '时长 / 分辨率 / 编码与关键帧探测结果，自动重建' },
  { key: 'similar', title: '去重指纹', unit: '条', color: 'var(--accent-2)', desc: '「移除重复视频」的比对依据，自动重建' },
];

const CW_RECORDS = [
  { key: 'missing', title: '失效记录',   unit: '条', color: 'var(--warn)',
    desc: '对应视频已不在磁盘，一并清理孤立缓存' },
  { key: 'history', title: '重命名记录', unit: '条', color: 'var(--danger)',
    desc: '重置后已处理视频重新进入待处理', warn: '影响处理状态', btnLabel: '重置' },
];

// clear_workspace 五布尔位（同 system.py 签名序）
const CW_CLEAR_KEYS = ['history', 'thumb', 'manifest', 'probe', 'similar'];
const cwClearArgs = (...keys) => CW_CLEAR_KEYS.map(k => keys.includes(k));

function cwFmtSize(bytes) {
  if (!bytes || bytes <= 0) return '0 MB';
  const mb = bytes / 1048576;
  if (mb >= 1024) return (mb / 1024).toFixed(2) + ' GB';
  if (mb >= 100) return mb.toFixed(0) + ' MB';
  if (mb >= 1) return mb.toFixed(1) + ' MB';
  return Math.max(mb, 0.01).toFixed(2) + ' MB';
}

function cwFmtCount(n) {
  return n < 0 ? '—' : Number(n || 0).toLocaleString('en-US');
}

function cwFmtShare(bytes, total) {
  if (!total || !bytes || bytes <= 0) return '0%';
  const pct = bytes / total * 100;
  return pct < 1 ? '<1%' : pct.toFixed(pct >= 10 ? 0 : 1) + '%';
}

function cwCardHtml(c) {
  const empty = c.count <= 0;
  const cls = [
    'cw-card',
    empty ? 'is-empty' : '',
    c.warn ? 'is-warn' : '',
    c.key === 'missing' && !empty ? 'is-attention' : '',
  ].filter(Boolean).join(' ');
  const sizeHtml = c.sizeText ? `<span class="cw-card-size">${c.sizeText}</span>` : '';
  return `
      <div class="${cls}" data-key="${c.key}" style="--cw-c:${c.color || 'var(--muted)'}">
        <div class="cw-card-head">
          <span class="cw-dot" aria-hidden="true"></span>
          <span class="cw-card-title">${c.title}</span>
          ${c.warn ? `<span class="exp-badge err">${c.warn}</span>` : ''}
          <button class="ws-btn${c.warn ? ' danger' : ''} cw-clear" data-key="${c.key}" ${empty ? 'disabled' : ''}>${c.btnLabel || '清理'}</button>
        </div>
        <div class="cw-card-metric">
          <span class="cw-card-num">${cwFmtCount(c.count)}</span>
          <span class="cw-card-unit">${c.unit}</span>
          ${sizeHtml}
        </div>
        <div class="cw-card-desc">${c.desc}</div>
      </div>`;
}

function renderWorkspaceTab(stats) {
  const body = $('#modal-body');
  const caches = CW_CACHES.map(c => ({ ...c, count: stats[c.key]?.count ?? 0, bytes: stats[c.key]?.size ?? 0 }));
  const totalBytes = caches.reduce((s, c) => s + c.bytes, 0);
  const historyCount = stats.history_count || 0;
  const missingCount = stats.missing_count || 0;
  const totalItems = historyCount + caches.reduce((s, c) => s + Math.max(c.count, 0), 0);

  const stackSegs = totalBytes > 0
    ? caches.filter(c => c.bytes > 0).map(c => {
      const share = c.bytes / totalBytes * 100;
      return `<i class="cw-stack-seg" style="--cw-c:${c.color}" data-share="${share}" data-tip="${c.title}：${cwFmtSize(c.bytes)}（${cwFmtShare(c.bytes, totalBytes)}）"></i>`;
    }).join('')
    : '';

  const legend = caches.map(c => `
      <div class="cw-legend-item" style="--cw-c:${c.color}">
        <span class="cw-dot" aria-hidden="true"></span>
        <span class="cw-legend-name">${c.title}</span>
        <span class="cw-legend-val">${cwFmtSize(c.bytes)}</span>
        <span class="cw-legend-pct">${cwFmtShare(c.bytes, totalBytes)}</span>
      </div>`).join('');

  const recordCards = CW_RECORDS.map(r => {
    const cnt = r.key === 'missing' ? missingCount : historyCount;
    return cwCardHtml({ ...r, count: cnt });
  }).join('');

  const cacheCards = caches.map(c => cwCardHtml({
    ...c,
    sizeText: cwFmtSize(c.bytes),
  })).join('');

  body.innerHTML = `
    <div class="cw-page">
      <div class="cw-hero">
        <div class="cw-hero-top">
          <div class="cw-hero-main">
            <div class="cw-hero-title">工作区缓存与记录</div>
            <div class="cw-hero-meta">已处理 <b>${cwFmtCount(historyCount)}</b> 条 · 本地缓存 <b>${cwFmtSize(totalBytes)}</b></div>
          </div>
          <button class="ws-btn primary cw-clear-all" id="btn-clear-all" ${totalItems <= 0 ? 'disabled' : ''}>清理全部并重置记录</button>
        </div>
        <div class="cw-dist">
          <div class="cw-stack-bar">${stackSegs}</div>
          <div class="cw-legend">${legend}</div>
        </div>
      </div>
      <div class="group">
        <div class="cw-grid cw-grid-2">${recordCards}</div>
      </div>
      <div class="group">
        <div class="cw-grid cw-grid-3">${cacheCards}</div>
      </div>
    </div>`;

  requestAnimationFrame(() => requestAnimationFrame(() => {
    body.querySelectorAll('.cw-stack-seg').forEach(el => { el.style.width = el.dataset.share + '%'; });
  }));

  async function workspaceAction(apiMethod, args, confirmMsg, successToast, failMsg, afterFn) {
    if (confirmMsg && !await showConfirm(confirmMsg)) return;
    const r = await callApi(apiMethod, ...args);
    if (!r) return;
    if (!r.ok) { toast(failMsg || '操作失败', 'err'); return; }
    toast(typeof successToast === 'function' ? successToast(r) : successToast, 'ok');
    const stats2 = await callApi('get_workspace_stats');
    if (stats2) renderWorkspaceTab(stats2);
    if (afterFn) await afterFn();
  }

  const clearHandler = {
    missing: () => workspaceAction('prune_history', [], null,
      r => `已清理 ${r.removed} 条失效记录、${r.thumbs || 0} 个缩略图`),
    history: () => workspaceAction('clear_workspace', cwClearArgs('history'),
      `确定重置全部重命名记录吗？\n\n${historyCount} 条重命名记录将被移除，对应视频重新进入待处理列表。\n不会删除视频文件与任何缓存。`,
      '已重置重命名记录'),
    thumb: () => workspaceAction('clear_workspace', cwClearArgs('thumb'),
      `确定清理 ${cwFmtCount(caches.find(c => c.key === 'thumb').count)} 个缩略图缓存吗？\n\n下次查看对应视频时会重新生成缩略图。`,
      r => `已清理 ${r.cleared.thumbs} 个缩略图`),
    probe: () => workspaceAction('clear_workspace', cwClearArgs('probe'),
      '确定清理探针缓存吗？\n\n视频的时长 / 分辨率 / 编码等信息与抽帧关键帧点位下次使用时会自动重新探测。',
      '已清理探针缓存'),
    similar: () => workspaceAction('clear_workspace', cwClearArgs('similar'),
      '确定清理去重指纹缓存吗？\n\n下次使用「移除重复视频」时会自动重建指纹。',
      '已清理去重指纹缓存'),
  };
  body.querySelectorAll('.cw-clear').forEach(btn => {
    btn.onclick = () => (clearHandler[btn.dataset.key] || (() => {}))();
  });

  $('#btn-clear-all').onclick = () => workspaceAction('clear_workspace',
    cwClearArgs('history', 'thumb', 'probe', 'similar'),
    '确定清除全部缓存吗？\n\n将删除：\n• 所有重命名记录（已处理视频会重新进入待处理）\n• 所有缩略图缓存\n• 视频探针缓存与去重指纹缓存（下次使用时自动重建）\n\n不会删除任何视频文件，也不会清空已添加的源。',
    r => `已清除：${r.cleared.history ? '重命名记录、' : ''}${r.cleared.thumbs} 个缩略图${r.cleared.probe ? '、探针缓存' : ''}${r.cleared.similar ? '、去重缓存' : ''}`,
    '清除失败',
    async () => { const sr = await callApi('scan'); if (sr) loadFromResult(sr); });
}
