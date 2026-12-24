/* ════════════════════════════════════════════════════════════
   处理
   ════════════════════════════════════════════════════════════ */
let _procSeq = 0;
async function startProcessing(paths, label) {
  if (state.processing) return;
  const token = ++_procSeq;
  state.processing = true;
  state.gpuBusy = true;
  state.stopRequested = false;
  $('#log').replaceChildren();
  $('#prog-bar').style.width = '0%';
  $('#prog-bar').className = 'active';
  gotoLog();
  updateMiniProg();
  updateStartBtn();
  toast(label);
  const reset = () => {
    if (_procSeq !== token) return;
    state.processing = false;
    state.gpuBusy = false;
    updateStartBtn();
    updateStats();
  };
  try {
    const res = await apiCall('process', paths);
    if (!res || !res.ok) {
      toast(res && res.error ? res.error : '启动失败', 'err');
      reset();
    }
  } catch (e) {
    toast('启动失败: ' + ((e && e.message) || e), 'err');
    reset();
  }
}

async function stopCurrentTask(task) {
  if (state.stopRequested) return;
  gotoLog();
  if (task === 'install') {
    try {
      const res = await apiCall('stop_install');
      if (res && res.ok) {
        state.stopRequested = true;
        updateStartBtn();
        toast(res.message || '正在停止安装…', 'info');
      } else {
        toast((res && res.error) || '无运行中的安装', 'dim');
      }
    } catch (e) {
      toast('停止失败: ' + ((e && e.message) || e), 'err');
    }
    return;
  }
  if (task === 'gpu') {
    try {
      const res = await apiCall('stop_gpu_task');
      if (res && res.ok) {
        state.stopRequested = true;
        updateStartBtn();
        toast(res.message || '正在停止，进行中的步骤完成后生效', 'info');
      } else {
        state.gpuBusy = false;
        updateStartBtn();
        toast((res && res.error) || '无运行中的任务', 'dim');
      }
    } catch (e) {
      state.gpuBusy = false;
      updateStartBtn();
      toast('停止失败: ' + ((e && e.message) || e), 'err');
    }
    return;
  }
  try {
    const res = await apiCall('stop');
    if (res && res.ok) {
      state.stopRequested = true;
      __ui.appendLog('正在停止…');
      updateStartBtn();
      toast('已发送停止请求');
    } else {
      state.processing = false;
      state.gpuBusy = false;
      updateStartBtn();
      updateStats();
      toast((res && res.error) || '无运行中的任务', 'dim');
    }
  } catch (e) {
    state.processing = false;
    state.gpuBusy = false;
    updateStartBtn();
    updateStats();
    toast('停止失败: ' + ((e && e.message) || e), 'err');
  }
}

$('#btn-start').addEventListener('click', async () => {
  const task = currentTask();
  if (task) { await stopCurrentTask(task); return; }
  if (state.llamaPendingLaunch || !state.pending.length) return;
  if (state.processing || (!state.llamaIntegration && !state.aiConnected)) return;
  // 集成模式：llama 就绪门在流水线内等待
  const paths = state.pending.map(v => v.path);
  await startProcessing(paths, '开始自动重命名…');
});

async function processSelected() {
  if (state.processing || state.gpuBusy || state.installing || state.llamaPendingLaunch) return;
  if (!state.llamaIntegration && !state.aiConnected) return;
  const pendingSel = findVideosById([...state.selected])
    .filter(v => v && v.status === 'pending');
  if (!pendingSel.length) { toast('未选中待重命名视频', 'err'); return; }
  const paths = pendingSel.map(v => v.path);
  await startProcessing(paths, `开始自动重命名 ${pendingSel.length} 个视频…`);
}
async function markProcessed(ids) {
  const videos = findVideosById(ids).filter(v => v && v.status === 'pending');
  if (!videos.length) { toast('未选中待处理视频', 'err'); return; }
  toastBusy(`正在移入已处理 ${videos.length} 个…`);
  const r = await callApi('mark_processed', videos.map(v => ({ id: v.id, path: v.path })));
  if (!r) return;
  if (r.ok) {
    if (r.scan && !r.scan.error) loadFromResult(r.scan, true);
    const errN = (r.errors || []).length;
    toast(errN ? `移入完成，${errN} 个失败` : `已将 ${r.count} 个视频移入已处理`, errN ? 'err' : 'ok', true);
  } else {
    toast(r.error || '移入已处理失败', 'err', true);
  }
}

async function moveOut() {
  const sel = findVideosById([...state.selected])
    .filter(v => v && (v.status === 'failed' || v.status === 'duplicate'));
  if (!sel.length) { toast('未选中排除视频', 'err'); return; }
  toastBusy(`正在移回 ${sel.length} 个视频…`);
  const paths = sel.map(v => v.path);
  const r = await callApi('move_failed_out', paths);
  if (!r) return;
  if (r.ok) {
    if (r.scan && !r.scan.error) loadFromResult(r.scan, true);
    const errN = (r.errors || []).length;
    toast(errN ? `移回完成，${errN} 个失败` : `已将 ${r.moved} 个视频移回上级目录`, errN ? 'err' : 'ok', true);
  } else {
    toast(r && r.error ? r.error : '移回失败', 'err', true);
  }
}
async function recycleVideos(ids) {
  const n = ids.length;
  if (!n) return;
  if (!await showConfirm(`确定把 ${n} 个视频移入回收站吗？\n\n之后如需恢复，可从系统回收站还原。`, { okText: '移入回收站', danger: true })) return;
  toastBusy(`正在移入回收站 ${n} 个视频…`);
  const paths = findVideosById(ids).filter(Boolean).map(v => v.path);
  const r = await callApi('move_to_recycle', paths);
  if (!r) return;
  if (r.ok) {
    if (r.scan && !r.scan.error) loadFromResult(r.scan, true);
    const errN = (r.errors || []).length;
    toast(errN ? `移入完成，${errN} 个失败` : `已将 ${r.moved} 个视频移入回收站`, errN ? 'err' : 'ok', true);
  } else {
    toast(r && r.error ? r.error : '移入回收站失败', 'err', true);
  }
}

/* ════════════════════════════════════════════════════════════
   导出 NFO / 还原 / 资源管理器
   ════════════════════════════════════════════════════════════ */
function _loadExportPrefs(key, defaults) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? { ...defaults, ...JSON.parse(raw) } : { ...defaults };
  } catch (e) {
    return { ...defaults };
  }
}
function _saveExportPrefs(key, val) {
  try { localStorage.setItem(key, JSON.stringify(val)); } catch (e) {}
}

function showExportDialog({ title, sub = '', items, okText = '确定', onConfirm }) {
  const box = $('#modelDialog');
  if (!box || box.open) return;
  box.classList.add('exp-dialog');
  const rows = items.map(it => `
    <button type="button" class="exp-opt${it.checked ? ' on' : ''}${it.parentId ? ' sub' : ''}" data-opt="${it.id}">
      <span class="dot" aria-hidden="true"></span>
      <span class="exp-opt-text">
        <span class="exp-opt-title">${esc(it.label)}</span>
        ${it.desc ? `<span class="exp-opt-desc">${esc(it.desc)}</span>` : ''}
      </span>
    </button>`).join('');
  box.innerHTML = `
    <div class="confirm-title">${esc(title)}</div>
    ${sub ? `<div class="exp-sub">${esc(sub)}</div>` : ''}
    <div class="exp-opts">${rows}</div>
    <div class="confirm-foot">
      <button class="btn" id="exp-cancel">取消</button>
      <button class="btn primary" id="exp-ok">${esc(okText)}</button>
    </div>`;
  const okBtn = $('#exp-ok');
  const cancelBtn = $('#exp-cancel');
  const rowOf = id => box.querySelector(`.exp-opt[data-opt="${id}"]`);
  const syncDeps = () => {
    for (const it of items) {
      if (!it.parentId) continue;
      const row = rowOf(it.id);
      const p = rowOf(it.parentId);
      const off = !p || !p.classList.contains('on');
      row.disabled = off;
      row.classList.toggle('disabled', off);
    }
  };
  syncDeps();
  box.querySelectorAll('.exp-opt').forEach(btn => {
    btn.onclick = () => {
      if (btn.disabled) return;
      btn.classList.toggle('on');
      syncDeps();
    };
  });
  box.onkeydown = e => {
    if (e.key === 'Enter' && e.target !== cancelBtn
        && !e.target.classList.contains('exp-opt') && !okBtn.disabled) {
      e.preventDefault();
      okBtn.click();
    }
  };
  box.addEventListener('close', () => {
    box.classList.remove('exp-dialog');
    box.onkeydown = null;
  }, { once: true });
  cancelBtn.onclick = () => box.close();
  okBtn.onclick = () => {
    const opts = {};
    for (const it of items) {
      const row = rowOf(it.id);
      opts[it.id] = !!(row && !row.disabled && row.classList.contains('on'));
    }
    onConfirm(opts, {
      close: () => box.close(),
      setBusy: b => { okBtn.disabled = b; cancelBtn.disabled = b; },
    });
  };
  box.showModal();
  okBtn.focus();
}

async function exportNfo(vid, withTagger = false) {
  toastBusy('正在导出…');
  const r = await callApi('export_nfo', vid, !!withTagger);
  if (!r) return;
  toast(r.ok ? r.message : '导出失败: ' + (r.message || ''), r.ok ? 'ok' : 'err', true);
}
async function exportNfoBatch(vids, withTagger = false) {
  if (!vids.length) return;
  toastBusy(`正在导出 ${vids.length} 个…`);
  const r = await callApi('export_nfo_batch', vids, !!withTagger);
  if (!r) return;
  toast(`导出成功 ${r.ok_count} 个${r.failed_count ? '，失败 ' + r.failed_count + ' 个' : ''}`, r.failed_count ? 'err' : 'ok', true);
}
async function generatePosters(ids) {
  toastBusy(`正在生成 ${ids.length} 张缩略图…`);
  const r = await callApi('generate_posters', ids);
  if (!r) return;
  toast(`已生成 ${r.ok_count} 个${r.failed_count ? '，失败 ' + r.failed_count + ' 个' : ''}`, r.failed_count ? 'err' : 'ok', true);
}
async function restoreVideo(vid) {
  if (!await showConfirm('确定还原该视频的初始文件名吗？\n\n还原后：\n• 视频会恢复为初始文件名\n• 视频目录里已导出的 NFO 会被删除\n• 重命名记录会被清除', { okText: '还原' })) return;
  toastBusy('正在还原该视频…');
  const r = await callApi('restore', vid);
  if (!r) return;
  if (r.ok) {
    toast(r.message, 'ok', true);
    const sr = await callApi('scan');
    if (sr) loadFromResult(sr, true);
  } else {
    toast('还原失败: ' + (r.message || ''), 'err', true);
  }
}
async function restoreBatch(vids) {
  if (!vids.length) return;
  if (!await showConfirm(`确定批量还原 ${vids.length} 个视频的初始文件名吗？\n\n还原后：\n• 视频会恢复为初始文件名\n• 已导出的 NFO 会被删除\n• 重命名记录会被清除`, { okText: '还原' })) return;
  toastBusy(`正在还原 ${vids.length} 个…`);
  const r = await callApi('restore_batch', vids);
  if (!r) return;
  if (r.ok_count != null) {
    toast(`已还原成功 ${r.ok_count} 个${r.failed_count ? '，失败 ' + r.failed_count + ' 个' : ''}`, r.failed_count ? 'err' : 'ok', true);
    const sr = await callApi('scan');
    if (sr) loadFromResult(sr, true);
  } else {
    toast('批量还原失败', 'err', true);
  }
}
async function openInExplorer(path) {
  await callApi('open_in_explorer', path);
}

/* ════════════════════════════════════════════════════════════
   移动到文件夹
   ════════════════════════════════════════════════════════════ */
async function moveVideosToFolder(sel, dest, opts = {}) {
  const items = sel.map(v => ({ id: v.id, path: v.path }));
  toastBusy(`正在移动 ${items.length} 个视频…`);
  const r = await callApi(
    'export_to_folder', items, dest,
    !!opts.nfo, !!opts.tagger, !!opts.poster, !!opts.sub,
  );
  if (!r) return;
  if (r.ok) {
    if (r.scan && !r.scan.error) loadFromResult(r.scan, true);
    const errN = (r.errors || []).length;
    let msg = `已移动 ${r.moved} 个视频`;
    const extras = (r.nfo_count || 0) + (r.sub_count || 0) + (r.poster_count || 0);
    if (extras > 0) msg += ` + ${extras} 个附属文件`;
    if (errN) msg += `，${errN} 个失败`;
    toast(msg, errN ? 'err' : 'ok', true);
  } else {
    toast(r && r.error ? r.error : '移动失败', 'err', true);
  }
}

async function moveVideosDirect() {
  const sel = findVideosById([...state.selected]).filter(Boolean);
  if (!sel.length) { toast('未选中视频', 'err'); return; }
  const folders = await callApi('pick_folders');
  if (!folders || !folders.length) return;
  await moveVideosToFolder(sel, folders[0]);
}

function openMoveToFolderDialog() {
  const sel = findVideosById([...state.selected]).filter(Boolean);
  if (!sel.length) { toast('未选中视频', 'err'); return; }
  const key = 'hammy_export_move_opts';
  const prefs = _loadExportPrefs(key, { nfo: true, tagger: false, poster: false, sub: true });
  const items = [
    { id: 'nfo', label: '同时导出 NFO（.nfo）', desc: '已有 .nfo 随视频移动，否则从数据库生成', checked: prefs.nfo },
  ];
  if (state.taggerEnabled) {
    items.push({ id: 'tagger', label: '拼入辅助标签（IP / 角色）', desc: '移动或生成 .nfo 时合并已去重的辅助标签', checked: prefs.tagger, parentId: 'nfo' });
  }
  if (state.thumbOptimize) {
    items.push({ id: 'poster', label: '包含封面缩略图（-poster.jpg）', desc: '已有海报图随视频移动，否则自动生成', checked: prefs.poster });
  }
  if (state.transcribeEnabled) {
    items.push({ id: 'sub', label: '带走同目录字幕（.srt / .zh.srt）', desc: '若视频旁已有字幕文件则一并移动', checked: prefs.sub });
  }
  showExportDialog({
    title: '移动到文件夹',
    sub: `将移动 ${sel.length} 个视频（不勾选则仅移动视频本体）`,
    items,
    okText: '选择文件夹并移动',
    onConfirm: async (opts, { close, setBusy }) => {
      setBusy(true);
      try {
        const folders = await callApi('pick_folders');
        if (!folders || !folders.length) return;
        _saveExportPrefs(key, { ...prefs, ...opts });
        close();
        await moveVideosToFolder(sel, folders[0], opts);
      } finally {
        setBusy(false);
      }
    },
  });
}

async function withGpuBusy(apiFn) {
  state.gpuBusy = true;
  state.stopRequested = false;
  updateStartBtn();
  gotoLog();
  $('#prog-bar').style.width = '0%';
  $('#prog-bar').className = 'active';
  try {
    return await apiFn();
  } finally {
    state.gpuBusy = false;
    state.stopRequested = false;
    updateStartBtn();
  }
}

/* ════════════════════════════════════════════════════════════
   Hammy Tagger
   ════════════════════════════════════════════════════════════ */
async function detectTags(ids) {
  if (state.gpuBusy) { toast('GPU 正忙，请等待当前操作完成', 'err'); return; }
  const videos = findVideosById(ids).filter(v => v && v.status === 'pending');
  if (!videos.length) { toast('未选中待处理视频', 'err'); return; }
  const items = videos.map(v => [v.id, v.path]);
  const r = await withGpuBusy(() => callApi('detect_ip_tags', items));
  if (!r) { $('#prog-bar').className = ''; return; }
  const stopped = r.error === '已停止';
  if (r.ok || stopped) {
    const okN = r.ok_count || 0;
    $('#prog-bar').style.width = '100%';
    $('#prog-bar').className = 'done';
    const msg = stopped ? `IP分析已停止: 成功 ${okN}/${r.total}` : `IP分析完成: 成功 ${okN}/${r.total}`;
    toast(msg, okN > 0 ? 'ok' : 'err', true);
  } else {
    $('#prog-bar').className = '';
    toast('IP分析失败: ' + (r.error || ''), 'err', true);
  }
  await refreshTaggerBadges();
}

/* ════════════════════════════════════════════════════════════
   语音转写
   ════════════════════════════════════════════════════════════ */
async function detectSpeech(ids) {
  if (state.gpuBusy) { toast('GPU 正忙，请等待当前操作完成', 'err'); return; }
  const videos = findVideosById(ids).filter(v => v && v.path);
  if (!videos.length) { toast('未选中有效视频', 'err'); return; }
  const items = videos.map(v => [v.id, v.path]);
  const r = await withGpuBusy(() => callApi('detect_speech', items));
  if (!r) { $('#prog-bar').className = ''; return; }
  if (r.results) {
    for (const [vid, d] of Object.entries(r.results)) {
      if (d.srt) state.transcribeTranscribedIds.add(vid);
      else if (d.silent) state.transcribeSilentIds.add(vid);
    }
  }
  for (const vid of r.skipped_ids || []) state.transcribeSilentIds.add(vid);
  const stopped = r.error === '已停止';
  if (r.ok || stopped) {
    const okN = r.ok_count || 0;
    const skipped = r.skipped || 0;
    $('#prog-bar').style.width = '100%';
    $('#prog-bar').className = 'done';
    if (skipped && !r.total) {
      toast(`已跳过 ${skipped} 个无音频视频`, 'warn', true);
    } else {
      const skipTxt = skipped ? `，跳过 ${skipped} 个无音频` : '';
      toast(`语音转写${stopped ? '已停止' : '完成'}: 成功 ${okN}/${r.total}${skipTxt}`,
        okN > 0 ? 'ok' : 'err', true);
    }
    refreshGridData();
  } else {
    $('#prog-bar').className = '';
    toast('语音转写失败: ' + (r.error || ''), 'err', true);
  }
}

async function ensureTranscribed(ids) {
  const videos = findVideosById(ids).filter(v => v && v.path);
  const need = videos.filter(v => !state.transcribeTranscribedIds.has(v.id)
    && !state.transcribeSilentIds.has(v.id));
  if (need.length) {
    toast(`其中 ${need.length} 个尚未转写，先自动转写…`, 'info');
    await detectSpeech(need.map(v => v.id));
  }
}

async function exportSrt(ids) {
  if (state.gpuBusy) { toast('GPU 正忙，请等待当前操作完成', 'err'); return; }
  const videos = findVideosById(ids).filter(v => v && v.path);
  if (!videos.length) { toast('未选中有效视频', 'err'); return; }
  await ensureTranscribed(ids);
  const items = videos.map(v => [v.id, v.path]);
  toastBusy(`正在导出 ${items.length} 个字幕…`);
  const r = await callApi('export_srt', items);
  if (r && r.ok) {
    toast(`已导出 ${r.exported} 个 SRT 字幕`, 'ok', true);
  } else if (r && r.need_model_change) {
    toast(r.errors[0] || '请更换右键转写模型后重试', 'err', true);
  } else {
    toast('导出失败: ' + ((r && r.errors && r.errors[0]) || ''), 'err', true);
  }
}

async function exportSrtTranslated(ids) {
  const videos = findVideosById(ids).filter(v => v && v.path);
  if (!videos.length) { toast('未选中有效视频', 'err'); return; }
  await ensureTranscribed(ids);
  if (state.llamaIntegration && !state.aiConnected) {
    const ok = await ensureLlamaReady();
    if (!ok) return;
  }
  if (state.gpuBusy) { toast('GPU 正忙，请等待当前操作完成', 'err'); return; }
  const items = videos.map(v => [v.id, v.path]);
  const r = await withGpuBusy(() => callApi('export_srt_translated', items));
  if (r && (r.ok || r.cancelled)) {
    const done = r.exported || 0;
    $('#prog-bar').style.width = '100%';
    $('#prog-bar').className = 'done';
    toast(r.cancelled ? `翻译已停止: 成功 ${done}/${items.length}` : `翻译完成: 成功 ${done}/${items.length}`, done > 0 ? 'ok' : 'err');
  } else if (r && r.need_model_change) {
    $('#prog-bar').className = '';
    toast(r.errors[0] || '请更换右键转写模型后重试', 'err', true);
  } else {
    $('#prog-bar').className = '';
    toast('翻译失败: ' + ((r && r.errors && r.errors[0]) || ''), 'err');
  }
}

/* ════════════════════════════════════════════════════════════
   右键菜单
   ════════════════════════════════════════════════════════════ */
function showContextMenu(e, v) {
  if (!state.selected.has(v.id)) {
    state.selected = new Set([v.id]);
    state.selAnchor = v.id;
    state.primaryId = v.id;
    refreshSelectionUI();
  }
  const m = $('#ctxmenu');
  const selIds = [...state.selected];
  const byId = videoIndex();
  const multi = selIds.length > 1;

  const groups = [];
  const gBasic = [
    { label: '在资源管理器中查看', fn: () => openInExplorer(v.path) },
    { label: '使用默认播放器播放', fn: () => callApi('play_video', v.path) },
  ];
  const pendingIds = state.view === 'pending' ? selIds.filter(id => {
    const vv = byId.get(id);
    return vv && vv.status === 'pending';
  }) : [];
  const gTop = [];
  if (pendingIds.length) {
    const noProcess = !(state.llamaIntegration || state.aiConnected) || state.processing
      || state.gpuBusy || state.installing || state.llamaPendingLaunch;
    gTop.push({ label: `自动重命名（${pendingIds.length} 个）`, fn: () => processSelected(), disabled: noProcess, accent: !noProcess });
  }
  if (!state.processing && !state.gpuBusy) {
    gTop.push({ label: `手动重命名（${selIds.length} 个）`, fn: () => openRenameDialog() });
    if (pendingIds.length) {
      gTop.push({ label: `移入已处理（${pendingIds.length} 个）`, fn: () => markProcessed(pendingIds) });
    }
  }
  if (gTop.length) groups.push(gTop);
  const gExport = [
    {
      label: `移动到文件夹…（${selIds.length} 个）`,
      fn: () => (state.view === 'processed' ? openMoveToFolderDialog() : moveVideosDirect()),
    },
  ];
  groups.push(gBasic, gExport);

  const gView = [];
  if (state.view === 'pending' && pendingIds.length) {
    gView.push({ label: `移入回收站（${pendingIds.length} 个）`, fn: () => recycleVideos(pendingIds), disabled: state.processing || state.gpuBusy });
  }
  const gTagger = [];
  if (state.view === 'pending' && state.taggerEnabled) {
    const pendingIds2 = selIds.filter(id => {
      const vv = byId.get(id);
      return vv && vv.status === 'pending';
    });
    if (pendingIds2.length) {
      gTagger.push({ label: `生成辅助分类标签（${pendingIds2.length} 个）`, fn: () => detectTags(pendingIds2), disabled: state.gpuBusy });
    }
  }
  if (gTagger.length) groups.push(gTagger);
  const gSpeech = [];
  if (state.transcribeEnabled && (state.view === 'pending' || state.view === 'processed')) {
    const viewStatus = state.view;
    const matchIds = selIds.filter(id => {
      const vv = byId.get(id);
      return vv && vv.status === viewStatus;
    });
    if (matchIds.length) {
      // SenseVoice 无时间戳，导出字幕禁用（置灰）
      const svNoExport = state.transcribeModel === 'sensevoice';
      gSpeech.push({ label: `语音转写（${matchIds.length} 个）`, fn: () => detectSpeech(matchIds), disabled: state.gpuBusy });
      gSpeech.push({ label: `导出字幕 SRT（${matchIds.length} 个）`, fn: () => exportSrt(matchIds), disabled: state.gpuBusy || svNoExport });
      gSpeech.push({ label: `导出字幕并翻译为中文（${matchIds.length} 个）`, fn: () => exportSrtTranslated(matchIds), disabled: state.gpuBusy || svNoExport || (!state.llamaIntegration && !state.aiConnected) });
    }
  }
  if (gSpeech.length) groups.push(gSpeech);
  if (state.view === 'failed') {
    const exIds = selIds.filter(id => {
      const vv = byId.get(id);
      return vv && (vv.status === 'failed' || vv.status === 'duplicate');
    });
    if (exIds.length) {
      gView.push({ label: `移回上级目录（${exIds.length} 个）`, fn: () => moveOut() });
      gView.push({ label: `移入回收站（${exIds.length} 个）`, fn: () => recycleVideos(exIds) });
    }
  }
  if (gView.length) groups.push(gView);

  const gNfo = [], gRestore = [];
  if (multi) {
    const processedIds = selIds.filter(id => {
      const vv = byId.get(id);
      return vv && vv.status === 'processed';
    });
    if (processedIds.length) {
      gNfo.push({ label: `导出 NFO 到视频目录（${processedIds.length} 个）`, fn: () => exportNfoBatch(processedIds, false) });
      if (state.taggerEnabled) {
        gNfo.push({ label: `导出 NFO 到视频目录（含辅助标签，${processedIds.length} 个）`, fn: () => exportNfoBatch(processedIds, true) });
      }
      if (state.thumbOptimize) {
        gNfo.push({ label: `导出缩略图到视频目录（${processedIds.length} 个）`, fn: () => generatePosters(processedIds) });
      }
      gRestore.push({ label: `还原初始文件名（${processedIds.length} 个）`, fn: () => restoreBatch(processedIds) });
    }
  } else if (v.status === 'processed') {
    gNfo.push({ label: '导出 NFO 到视频目录', fn: () => exportNfo(v.id, false) });
    if (state.taggerEnabled) {
      gNfo.push({ label: '导出 NFO 到视频目录（含辅助标签）', fn: () => exportNfo(v.id, true) });
    }
    if (state.thumbOptimize) {
      gNfo.push({ label: '导出缩略图到视频目录', fn: () => generatePosters([v.id]) });
    }
    gRestore.push({ label: '还原初始文件名', fn: () => restoreVideo(v.id) });
  }
  if (gNfo.length) groups.push(gNfo);
  if (gRestore.length) groups.push(gRestore);

  const allItems = [];
  m.innerHTML = groups.map(g => {
    const html = g.map(it => {
      const i = allItems.length;
      allItems.push(it);
      return `<button data-i="${i}" class="${it.accent ? 'accent' : ''}"${it.disabled ? ' disabled' : ''}>${it.label}</button>`;
    }).join('');
    return html;
  }).join('<hr>');
  m.querySelectorAll('button').forEach(b => {
    const it = allItems[Number(b.dataset.i)];
    if (it.disabled) return;
    b.onclick = () => { it.fn(); hideContextMenu(); };
  });

  positionCtxMenu(m, e);
}
function positionCtxMenu(m, e) {
  const host = overlayHost();
  if (m.parentNode !== host) host.appendChild(m);
  m.style.display = 'block';
  const mw = m.offsetWidth, mh = m.offsetHeight;
  let x = e.clientX, y = e.clientY;
  if (x + mw > window.innerWidth) x = window.innerWidth - mw - 4;
  if (y + mh > window.innerHeight) y = window.innerHeight - mh - 4;
  m.style.left = Math.max(0, x) + 'px';
  m.style.top = Math.max(0, y) + 'px';
}
function hideContextMenu() { const m = $('#ctxmenu'); if (m) m.style.display = 'none'; }
document.addEventListener('click', e => {
  if (!e.target.closest('#ctxmenu')) hideContextMenu();
});
document.addEventListener('contextmenu', e => {
  if (!e.target.closest('.card') && !e.target.closest('.tm-item')) { hideContextMenu(); }
});
