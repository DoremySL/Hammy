/* ════════════════════════════════════════════════════════════
   设置 Modal - 扩展功能页
   ════════════════════════════════════════════════════════════ */

let _llamaStablePromise = null;
function _prefetchLlamaStable() {
  if (!_llamaStablePromise) {
    _llamaStablePromise = apiCall('get_llama_stable').catch(() => null).then(r => {
      if (!r || !r.ok) _llamaStablePromise = null;
      return r;
    });
  }
  return _llamaStablePromise;
}

async function renderExperimentalTabWrapper() {
  _prefetchLlamaStable();
  const body = $('#modal-body');
  await renderTabWithLoading(body,
    async () => {
      const st = await apiCall('get_experimental_status');
      syncLlamaState(st.llama);
      state.taggerEnabled = !!(st.tagger && st.tagger.enabled);
      state.transcribeEnabled = !!(st.transcribe && st.transcribe.enabled);
      if (st.transcribe && st.transcribe.current_model) state.transcribeModel = st.transcribe.current_model;
      state.ragVecEnabled = !!(st.ragvec && st.ragvec.enabled);
      return { uvStatus: st.uv, llamaStatus: st.llama, pStatus: st.tagger, wStatus: st.transcribe, rvStatus: st.ragvec };
    },
    (data) => renderExperimentalPage(data.uvStatus, data.llamaStatus, data.pStatus, data.wStatus, data.rvStatus),
    () => renderSettings()
  );
}

let _llamaSettledWaiters = [];
function _resolveLlamaWaiters(llamaStatus) {
  if (!_llamaSettledWaiters.length) return;
  if (llamaStatus && !llamaStatus.starting) {
    const list = _llamaSettledWaiters;
    _llamaSettledWaiters = [];
    for (let i = 0; i < list.length; i++) list[i](llamaStatus);
  }
}

function syncLlamaState(llamaStatus) {
  state.llamaSynced = true;
  state.llamaEnabled = !!(llamaStatus && llamaStatus.enabled);
  state.llamaIntegration = !!(llamaStatus && llamaStatus.enabled && llamaStatus.config && llamaStatus.config.integrate);
  state.llamaRunning = !!(llamaStatus && llamaStatus.running);
  state.llamaStarting = !!(llamaStatus && llamaStatus.starting);
  state.llamaParallel = Math.max(1, Number(llamaStatus && llamaStatus.config && llamaStatus.config.parallel) || 1);
  if (state.llamaIntegration) {
    state.pillMode = 'llama';
    state.aiConnected = state.llamaRunning && !state.llamaStarting;
    updateLlamaPill(llamaStatus);
    updateStartBtn();
  } else if (state.pillMode === 'llama') {
    state.pillMode = 'conn';
    showConnChecking();
    updateStartBtn();
    checkConnection();
  }
  if (typeof updateLlamaTabVisibility === 'function') updateLlamaTabVisibility();
  if (typeof updateLlamaLogTab === 'function') updateLlamaLogTab(!!(llamaStatus && llamaStatus.enabled));
  _resolveLlamaWaiters(llamaStatus);
}

let _expSaveToken = 0;

function _collectExperimentalData() {
  const chk = id => { const el = $(id); return el ? el.checked : null; };
  const num = id => {
    const el = $(id);
    if (!el || el.value === '') return null;
    const n = Number(el.value);
    return Number.isFinite(n) ? n : null;
  };
  const ddl = id => { const el = $(id); return el ? getDropdownValue(el) : null; };
  const rag = {}, tg = {}, tw = {};
  const putR = (k, v) => { if (v !== null && v !== undefined) rag[k] = v; };
  const putT = (k, v) => { if (v !== null && v !== undefined) tg[k] = v; };
  const putW = (k, v) => { if (v !== null && v !== undefined) tw[k] = v; };
  putR('rag_vec_enabled', chk('#ragvec-enable-toggle'));
  let rvThr = num('#ragvec-threshold');
  if (rvThr !== null) rvThr = Math.min(0.8, Math.max(0.3, rvThr));
  putR('rag_vec_threshold', rvThr);
  let topN = num('#ragvec-topn');
  if (topN !== null) topN = Math.min(100, Math.max(1, topN));
  putR('rag_vec_top_n', topN);
  let thr = num('#tagger-threshold');
  if (thr !== null) thr = Math.min(1, Math.max(0.1, thr));
  putT('threshold', thr);
  let gcnt = num('#tagger-general-count');
  if (gcnt !== null) gcnt = Math.min(200, Math.max(1, gcnt));
  putT('general_count', gcnt);
  const tinteg = ddl('#tagger-integration-dd');
  putT('integration', tinteg === null ? null : tinteg === '1');
  putT('enabled', chk('#tagger-enable-toggle'));
  const wkv = ddl('#transcribe-workers-dd');
  if (wkv !== null) putW('workers', Number(wkv));
  let mc = num('#transcribe-max-chars');
  if (mc !== null) mc = Math.max(100, mc);
  putW('max_chars', mc);
  const wts = ddl('#transcribe-ts-dd');
  putW('inject_timestamps', wts === null ? null : wts === '1');
  const integ = ddl('#transcribe-integration-dd');
  putW('integration', integ === null ? null : integ === '1');
  putW('enabled', chk('#transcribe-enable-toggle'));
  const wmv = ddl('#transcribe-model-dd');
  if (wmv) tw.model = wmv;
  const imv = ddl('#transcribe-inject-model-dd');
  if (imv) tw.inject_model = imv;
  return { rag, tagger: tg, transcribe: tw };
}

async function _saveExperimentalNow() {
  if (!$('#tagger-enable-toggle')) return;
  const token = ++_expSaveToken;
  const d = _collectExperimentalData();
  const fail = e => { if (token === _expSaveToken) toast('保存失败: ' + (e || '未知错误'), 'err'); };
  try {
    if (Object.keys(d.tagger).length) {
      const res = await apiCall('set_tagger_config', d.tagger);
      if (res && res.ok) {
        if (d.tagger.enabled != null) state.taggerEnabled = !!d.tagger.enabled;
      } else throw (res && res.error) || '';
    }
    if (Object.keys(d.transcribe).length) {
      const res = await apiCall('set_transcribe_config', d.transcribe);
      if (res && res.ok) {
        if (d.transcribe.enabled != null) state.transcribeEnabled = !!d.transcribe.enabled;
        if (d.transcribe.model) state.transcribeModel = d.transcribe.model;
      } else throw (res && res.error) || '';
    }
    if (Object.keys(d.rag).length) {
      const res = await apiCall('save_config', { experimental: d.rag });
      if (res && res.ok) {
        if (d.rag.rag_vec_enabled != null) state.ragVecEnabled = !!d.rag.rag_vec_enabled;
      } else throw (res && res.error) || '';
    }
  } catch (e) {
    fail(e);
  }
}

const _expSave = makeDebouncedSave(600, _saveExperimentalNow);
const scheduleExperimentalSave = _expSave.schedule;
const flushPendingExperimentalSave = _expSave.flush;

let _llamaSaveToken = 0;

async function _saveLlamaParamsNow() {
  if (!$('#llama-sliders-wrap')) return;
  const token = ++_llamaSaveToken;
  try {
    const res = await apiCall('set_llama_config', _collectLlamaParams());
    if (res && res.ok === false && token === _llamaSaveToken) {
      toast('保存失败: ' + (res.error || ''), 'err');
    }
  } catch (e) {
    if (token === _llamaSaveToken) toast('保存失败: ' + ((e && e.message) || e), 'err');
  }
}

const _llamaSave = makeDebouncedSave(800, _saveLlamaParamsNow);
const scheduleLlamaSave = _llamaSave.schedule;
const flushPendingLlamaSave = _llamaSave.flush;

function renderExperimentalPage(uvStatus, llamaStatus, pStatus, wStatus, rvStatus) {
  const body = $('#modal-body');
  const anyModuleInstalled = [llamaStatus, pStatus, wStatus, rvStatus].some(s => s && s.dir_exists);
  body.innerHTML = `
    <div class="exp-page">
      ${_renderLlamaSection(llamaStatus)}
      ${_renderTaggerSection(pStatus)}
      ${_renderTranscribeSection(wStatus)}
      ${_renderRagVecSection(rvStatus)}
      ${_renderUvCard(uvStatus)}
      ${anyModuleInstalled ? '' : '<div class="exp-intro">安装占用大量硬盘空间，运行时消耗较高的硬件资源，请按各模块的安装推荐选择；安装并启用后点击对应卡片展开功能设置</div>'}
    </div>
  `;

  _bindManageButtons(uvStatus, llamaStatus, pStatus, wStatus, rvStatus);
  _bindLlamaEvents(llamaStatus);
  _bindTaggerEvents();
  _bindTranscribeEvents();
  _bindRagVecEvents();
}

function _statusBadge(st, suffix) {
  if (st.ready) return `<span class="exp-badge ok">${icon('check')} ${suffix || '已安装就绪'}</span>`;
  if (st.dir_exists) return `<span class="exp-badge warn">${icon('warning')} 安装不完整</span>`;
  return '<span class="exp-badge dim">未安装</span>';
}

function _installBtns(prefix, st) {
  const install = st.ready ? '' :
    `<button class="ws-btn" id="btn-${prefix}-install">安装</button>`;
  return `${install}<button class="ws-btn danger" id="btn-${prefix}-remove" ${!st.dir_exists ? 'disabled' : ''}>卸载</button>`;
}

function _bindCardToggle(prefix) {
  const panel = $(`#${prefix}-cfg-panel`);
  const card = panel && panel.closest('.exp-card');
  if (!card) return;
  card.addEventListener('click', (e) => {
    const master = card.querySelector('.master-switch input');
    if (!master || !master.checked || e.target.closest('button, .switch, .exp-cfg-panel')) return;
    const shown = panel.style.display !== 'none';
    panel.style.display = shown ? 'none' : 'block';
    if (shown) state.settingsOpen.delete(`${prefix}-cfg`);
    else state.settingsOpen.add(`${prefix}-cfg`);
  });
}

function _renderUvCard(uvStatus) {
  const uv = uvStatus || {};
  const uvBadge = uv.installed
    ? `<span class="exp-badge ok">${icon('check')} ${uv.in_runtime ? '程序目录' : '系统 PATH'}已安装</span>`
    : '<span class="exp-badge dim">未安装（首次安装模块时自动下载）</span>';
  return `
    <div class="exp-card exp-card-static">
      <div class="exp-card-head">
        <span class="exp-master-ic" data-tip="UV 包管理工具">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 3.4 19.8 7.7v8.6L12 20.6l-7.8-4.3V7.7Z" stroke-width="1.8"/>
            <path d="m4.5 7.9 7.5 4.1 7.5-4.1" stroke-width="1.4" opacity=".75"/>
            <path d="M12 12v8.4" stroke-width="1.4" opacity=".75"/>
          </svg>
        </span>
        <div class="exp-head-main">
          <div class="exp-title-row"><strong>UV 包管理工具</strong>${uvBadge}</div>
          <div class="exp-desc">模块的依赖安装工具，清理或卸载不影响已装模块。</div>
        </div>
        <div class="exp-head-actions">
          <button class="ws-btn" id="btn-uv-clean" ${uv.installed ? '' : 'disabled'}>清理缓存</button>
          <button class="ws-btn danger" id="btn-uv-uninstall" ${uv.installed ? '' : 'disabled'}>卸载</button>
        </div>
      </div>
    </div>`;
}

function _bindManageButtons(uvStatus, llamaStatus, pStatus, wStatus, rvStatus) {
  const installBtn = $('#btn-llama-install');
  if (installBtn && !llamaStatus.ready) installBtn.addEventListener('click', () => showLlamaCudaDialog());

  const upgradeBtn = $('#btn-llama-upgrade');
  if (upgradeBtn) upgradeBtn.addEventListener('click', () => upgradeLlama());

  const removeBtn = $('#btn-llama-remove');
  if (removeBtn && llamaStatus.dir_exists) removeBtn.addEventListener('click', () => removeLlama());

  const pInstallBtn = $('#btn-tagger-install');
  if (pInstallBtn && !pStatus.ready) pInstallBtn.addEventListener('click', async () => {
    const sel = await showTaggerInstallDialog();
    if (sel) startTaggerInstall(sel.backend);
  });

  const pRemoveBtn = $('#btn-tagger-remove');
  if (pRemoveBtn && pStatus.dir_exists) pRemoveBtn.addEventListener('click', async () => {
    if (!await showConfirm('确定删除 Tagger 吗？\n\n将删除所有已安装的依赖和模型文件。')) return;
    pRemoveBtn.disabled = true; pRemoveBtn.textContent = '删除中…';
    const r = await apiCall('remove_tagger');
    if (r && r.ok) {
      state.taggerEnabled = false; state.taggerTaggedIds.clear(); state.taggerCategories = {};
      state.taggerTagNames = {};
      state.settingsOpen.delete('tagger-cfg');
      refreshGridData(); syncSearchModes(); toast(r.message || '已删除', 'ok'); renderSettings();
    } else { toast('删除失败: ' + ((r && r.error) || ''), 'err'); pRemoveBtn.disabled = false; pRemoveBtn.textContent = '卸载'; }
  });

  const wInstallBtn = $('#btn-transcribe-install');
  if (wInstallBtn && !wStatus.ready) wInstallBtn.addEventListener('click', async () => {
    // 安装页模型文案：档位 | 语言支持
    const injectOpts = [
      { value: 'sensevoice', name: 'SenseVoice-Small', desc: '速度 | 中粤英日韩', recommended: true },
      { value: 'whisper-turbo', name: 'whisper-turbo', desc: '均衡 | 支持主流语言' },
      { value: 'moss', name: 'MOSS-Diarize', desc: '质量 | 支持主流语言' },
    ];
    const modelOpts = [
      { value: 'same', name: '与辅助重命名模型一致', checked: true },
      { value: 'whisper-turbo', name: 'whisper-turbo', desc: '支持字幕导出' },
      { value: 'moss', name: 'MOSS-Diarize', desc: '支持字幕导出' },
    ];
    const sel = await showMirrorSelectDialog({
      modelSections: [
        { title: '辅助重命名模型', name: 'inject-model', models: injectOpts },
        { title: '右键转写模型', name: 'transcribe-model', models: modelOpts },
      ],
    });
    if (sel) {
      const injectModel = sel.sel['inject-model'] || 'sensevoice';
      const picked = sel.sel['transcribe-model'];
      const model = (!picked || picked === 'same') ? injectModel : picked;
      startTranscribeInstall(model, injectModel);
    }
  });

  const wRemoveBtn = $('#btn-transcribe-remove');
  if (wRemoveBtn && wStatus.dir_exists) wRemoveBtn.addEventListener('click', async () => {
    if (!await showConfirm('确定删除语音转写吗？\n\n将删除所有已安装的依赖和模型文件。')) return;
    wRemoveBtn.disabled = true; wRemoveBtn.textContent = '删除中…';
    const r = await apiCall('remove_transcribe');
    if (r && r.ok) {
      state.transcribeEnabled = false; state.transcribeTranscribedIds.clear();
      state.transcribeSilentIds.clear();
      state.settingsOpen.delete('transcribe-cfg');
      refreshGridData(); syncSearchModes(); toast(r.message || '已删除', 'ok'); renderSettings();
    } else { toast('删除失败: ' + ((r && r.error) || ''), 'err'); wRemoveBtn.disabled = false; wRemoveBtn.textContent = '卸载'; }
  });

  const rvInstallBtn = $('#btn-ragvec-install');
  if (rvInstallBtn && rvStatus && !rvStatus.ready) rvInstallBtn.addEventListener('click', async () => {
    const sel = await showMirrorSelectDialog({ api: 'get_rag_vec_mirrors' });
    if (sel) startRagVecInstall(sel.device || 'gpu');
  });

  const rvRemoveBtn = $('#btn-ragvec-remove');
  if (rvRemoveBtn && rvStatus && rvStatus.dir_exists) rvRemoveBtn.addEventListener('click', async () => {
    if (!await showConfirm('确定删除标签向量检索模块吗？\n\n将删除 venv、模型文件与索引缓存。')) return;
    rvRemoveBtn.disabled = true; rvRemoveBtn.textContent = '删除中…';
    const r = await apiCall('remove_rag_vec');
    if (r && r.ok) {
      state.ragVecEnabled = false;
      state.settingsOpen.delete('ragvec-cfg');
      toast(r.message || '已删除', 'ok'); renderSettings();
    } else { toast('删除失败: ' + ((r && r.error) || ''), 'err'); rvRemoveBtn.disabled = false; rvRemoveBtn.textContent = '卸载'; }
  });

  const uvCleanBtn = $('#btn-uv-clean');
  if (uvCleanBtn && uvStatus && uvStatus.installed) uvCleanBtn.addEventListener('click', async () => {
    if (!await showConfirm('确定清理 UV 包缓存吗？\n\n清理后下次安装模块需重新下载依赖。')) return;
    uvCleanBtn.disabled = true; uvCleanBtn.textContent = '清理中…';
    const r = await apiCall('clean_uv_cache');
    if (r && r.ok) { toast(r.message || '已清理', 'ok'); renderSettings(); }
    else { toast('清理失败: ' + ((r && r.error) || ''), 'err'); uvCleanBtn.disabled = false; uvCleanBtn.textContent = '清理缓存'; }
  });

  const uvUninstallBtn = $('#btn-uv-uninstall');
  if (uvUninstallBtn && uvStatus && uvStatus.installed) uvUninstallBtn.addEventListener('click', async () => {
    if (!await showConfirm('确定卸载 UV 包管理工具吗？\n\n将删除 UV-Tool 目录（含包缓存）。已安装模块仍可正常运行，下次安装模块时会自动重新下载。')) return;
    uvUninstallBtn.disabled = true; uvUninstallBtn.textContent = '卸载中…';
    const r = await apiCall('uninstall_uv');
    if (r && r.ok) { toast(r.message || '已卸载', 'ok'); renderSettings(); }
    else { toast('卸载失败: ' + ((r && r.error) || ''), 'err'); uvUninstallBtn.disabled = false; uvUninstallBtn.textContent = '卸载'; }
  });
}

/* ════════════════════════════════════════════════════════════
   模块安装选择弹窗
   ════════════════════════════════════════════════════════════ */
function gpuBannerHtml(gpu, okSub = '', noGpuSub = '') {
  const okHtml = okSub ? ` — ${esc(okSub)}` : '';
  return (gpu && gpu.has_nvidia)
    ? `<div class="mirror-gpu-banner has-gpu">
        <div><strong>${esc(gpu.gpu_name)}</strong><span class="mirror-gpu-sub">驱动 ${esc(gpu.driver_version)}${gpu.cuda_max ? ` · 支持 CUDA ${esc(gpu.cuda_max)}` : ''}${okHtml}</span></div>
      </div>`
    : `<div class="mirror-gpu-banner">
        <div><strong>未检测到 NVIDIA 显卡</strong><span class="mirror-gpu-sub">${esc(noGpuSub)}</span></div>
      </div>`;
}

function mirrorSection({ title, hint = '', name, items }) {
  const opts = items.map(it => {
    const rec = !!it.recommended;
    const checked = it.checked === undefined ? rec : !!it.checked;
    const disabled = !!it.disabled;
    return `<label class="mirror-opt${rec ? ' recommended' : ''}${checked ? ' selected' : ''}${disabled ? ' disabled' : ''}">
      <input type="radio" name="${esc(name)}" value="${esc(it.value)}" ${checked ? 'checked' : ''}${disabled ? ' disabled' : ''}/>
      <span class="mirror-opt-name">${esc(it.name)}${rec ? '<span class="mirror-rec-badge">推荐</span>' : ''}</span>
      <small class="mirror-opt-url">${esc(it.desc || '')}</small>
    </label>`;
  }).join('');
  return `
    <div class="mirror-section">
      <div class="mirror-section-head">
        <strong>${esc(title)}</strong>
        ${hint ? `<span class="mirror-section-hint">${esc(hint)}</span>` : ''}
      </div>
      <div class="mirror-opts">${opts}</div>
    </div>`;
}

function openMirrorDialog(html) {
  const box = $('#modelDialog');
  if (box.open) return null;
  box.classList.add('mirror-dialog');
  box.innerHTML = html;
  box.showModal();
  box.focus();
  return { box, close() { box.close(); } };
}
$('#modelDialog').addEventListener('close', () => {
  const box = $('#modelDialog');
  box.classList.remove('mirror-dialog', 'hf-dialog', 'wm-dialog', 'hf-files-view');
  box.replaceChildren();
});

function bindMirrorRadios(scope, onChange) {
  scope.querySelectorAll('.mirror-opt input[type="radio"]').forEach(radio => {
    radio.addEventListener('change', () => {
      scope.querySelectorAll(`input[name="${radio.name}"]`).forEach(r =>
        r.closest('.mirror-opt').classList.toggle('selected', r.checked));
      if (onChange) onChange(radio);
    });
  });
}

async function showMirrorSelectDialog(opts) {
  let mirrors = {};
  if (opts.api) {
    try { mirrors = await apiCall(opts.api); }
    catch (e) { toast('获取安装信息失败', 'err'); return null; }
  }

  const gpu = mirrors.gpu || null;
  const devices = Array.isArray(mirrors.devices) ? mirrors.devices : [];
  const gpuBanner = gpu ? gpuBannerHtml(gpu) : '';

  const sections = [];
  if (devices.length) {
    sections.push(mirrorSection({
      title: '运行设备', name: 'device',
      items: devices.map(d => ({ value: d.id, name: d.name, desc: d.desc || '', recommended: !!d.recommended })),
    }));
  }
  (opts.modelSections || []).forEach(ms => {
    sections.push(mirrorSection({
      title: ms.title, hint: ms.hint || '', name: ms.name,
      items: ms.models.map(m => ({ value: m.value ?? m.key, name: m.name ?? m.title,
                                   desc: m.desc || '', recommended: !!m.recommended,
                                   checked: m.checked })),
    }));
  });

  const dlg = openMirrorDialog(`
    <div class="mirror-body">${gpuBanner}${sections.join('')}</div>
    <div class="confirm-foot">
      <button class="btn" id="mirrorCancel">取消</button>
      <button class="btn primary" id="mirrorOk">开始安装</button>
    </div>`);
  if (!dlg) return null;
  bindMirrorRadios(dlg.box);

  return new Promise(resolve => {
    dlg.box.addEventListener('close', () => resolve(null), { once: true });
    dlg.box.querySelector('#mirrorCancel').addEventListener('click', () => { resolve(null); dlg.close(); });
    dlg.box.querySelector('#mirrorOk').addEventListener('click', () => {
      const device = dlg.box.querySelector('input[name="device"]:checked');
      const sel = {};
      (opts.modelSections || []).forEach(ms => {
        const el = dlg.box.querySelector(`input[name="${ms.name}"]:checked`);
        sel[ms.name] = el ? el.value : null;
      });
      resolve({ device: device ? device.value : null, sel });
      dlg.close();
    });
  });
}

/* ════════════════════════════════════════════════════════════
   Hammy 安装弹窗（后端推荐 + 模型下载）
   ════════════════════════════════════════════════════════════ */
async function showTaggerInstallDialog() {
  let mirrors;
  try { mirrors = await apiCall('get_tagger_mirrors'); }
  catch (e) { toast('获取安装信息失败', 'err'); return null; }

  const gpu = mirrors.gpu || null;
  const recommended = mirrors.recommended_backend === 'webgpu' ? 'webgpu' : 'trt';
  const trtAvailable = recommended === 'trt';

  const gpuBanner = trtAvailable
    ? gpuBannerHtml(gpu, '推荐 TensorRT')
    : gpuBannerHtml(gpu, mirrors.gpu_issue || '', '推荐 WebGPU 兼容模式');

  const backendItems = [];
  if (trtAvailable) {
    backendItems.push({ value: 'trt', name: 'TensorRT',
                        desc: 'NVIDIA 专用，速度最快', recommended: true });
  }
  backendItems.push({ value: 'webgpu', name: 'WebGPU 兼容模式',
                      desc: 'AMD / Intel / NVIDIA 通用', recommended: !trtAvailable });
  backendItems.push({ value: 'ort', name: 'CPU（ONNX Runtime）',
                      desc: '无需显卡，速度极慢不推荐', recommended: false });

  const backendSection = mirrorSection({
    title: '运行后端', name: 'tagger-backend',
    items: backendItems,
  });

  const dlg = openMirrorDialog(`
    <div class="mirror-body">${gpuBanner}${backendSection}</div>
    <div class="confirm-foot">
      <button class="btn" id="mirrorCancel">取消</button>
      <button class="btn primary" id="mirrorOk">开始安装</button>
    </div>`);
  if (!dlg) return null;
  bindMirrorRadios(dlg.box);

  return new Promise(resolve => {
    dlg.box.addEventListener('close', () => resolve(null), { once: true });
    dlg.box.querySelector('#mirrorCancel').addEventListener('click', () => { resolve(null); dlg.close(); });
    dlg.box.querySelector('#mirrorOk').addEventListener('click', () => {
      const sel = dlg.box.querySelector('input[name="tagger-backend"]:checked');
      resolve({ backend: sel ? sel.value : recommended });
      dlg.close();
    });
  });
}

/* ════════════════════════════════════════════════════════════
   llama.cpp
   ════════════════════════════════════════════════════════════ */
function _renderLlamaSection(llamaStatus) {
  const enabled = !!llamaStatus.enabled;
  const cfg = (llamaStatus.config && typeof llamaStatus.config === 'object') ? llamaStatus.config : {};
  const curDir = llamaStatus.models_dir || '';
  const verBadge = llamaStatus.ready && llamaStatus.version
    ? `<span class="exp-badge dim">${esc(llamaStatus.version)}</span>`
    : '';
  const badge = (llamaStatus.running
    ? `<span class="exp-badge ok">${icon('check')} 运行中 · 端口 ${esc(String(llamaStatus.port || ''))}</span>`
    : (llamaStatus.ready ? `<span class="exp-badge ok">${icon('check')} 已安装就绪</span>`
                         : '<span class="exp-badge dim">未安装</span>')) + verBadge;
  return `
    <div class="exp-card ${!enabled ? 'is-disabled' : ''}">
      <div class="exp-card-head">
        <label class="switch master-switch">
          <input type="checkbox" id="llama-enable-toggle" ${enabled ? 'checked' : ''} ${!llamaStatus.ready ? 'disabled' : ''}/>
        </label>
        <div class="exp-head-main">
          <div class="exp-title-row"><strong>llama.cpp 本地推理</strong>${badge}</div>
          <div class="exp-desc">本地运行推理服务，附带启动管理与模型下载功能，随主程序退出自动停止。</div>
        </div>
        <div class="exp-head-actions">
          ${llamaStatus.ready ? '<button class="ws-btn" id="btn-llama-upgrade">升级引擎</button>' : ''}
          ${_installBtns('llama', llamaStatus)}
        </div>
      </div>
      <div id="llama-cfg-panel" class="exp-cfg-panel" style="display:${state.settingsOpen.has('llama-cfg') ? 'block' : 'none'}">
        <div class="field">
          <label>模型文件夹位置</label>
          <div class="ws-actions" style="justify-content:flex-start;gap:8px;margin-top:0;flex-wrap:nowrap">
            <input type="text" id="llama-models-dir" style="flex:1;min-width:0" readonly
                   value="${esc(cfg.models_dir || '')}"
                   placeholder="${esc(curDir)}"
                   data-tip="通过「选择文件夹」更改；留空使用与 llama.cpp 同级的 models/"/>
            <button class="ws-btn" id="btn-llama-pickdir">选择文件夹</button>
            <button class="ws-btn" id="btn-llama-resetdir">恢复默认</button>
          </div>
        </div>
        <div class="exp-input-row">
          <div class="field">
            <label data-tip="程序启动时自动启动上次成功运行的模型（无记录时回退到设置页选中的模型）">程序启动时自动运行模型</label>
            ${_boolDd('llama-autorun-dd', !!cfg.auto_run)}
          </div>
          <div class="field">
            <label data-tip="自动重命名、字幕翻译与连接检测统一走本地服务；AI 配置页仅基础连接设置暂不生效，其余参数依然生效">本地推理集成</label>
            ${_boolDd('llama-integrate-dd', !!cfg.integrate)}
          </div>
        </div>
      </div>
    </div>`;
}

async function _saveLlamaGlobals(cfg) {
  try {
    const res = await apiCall('set_llama_config', cfg);
    if (res && res.ok === false) toast('保存失败: ' + (res.error || ''), 'err');
    return res;
  } catch (e) {
    toast('保存失败: ' + ((e && e.message) || e), 'err');
    return null;
  }
}

function _bindLlamaEvents(llamaStatus) {
  const llamaToggle = $('#llama-enable-toggle');
  if (llamaToggle) llamaToggle.addEventListener('change', async () => {
    const r = await apiCall('set_llama_enabled', llamaToggle.checked);
    if (r && r.ok === false) {
      toast((llamaToggle.checked ? '启用' : '停用') + '本地推理服务出错: ' + (r.error || ''), 'err');
      llamaToggle.checked = !llamaToggle.checked;
      return;
    }
    const card = llamaToggle.closest('.exp-card');
    if (card) card.classList.toggle('is-disabled', !llamaToggle.checked);
    state.llamaSynced = false;
    await ensureLlamaStateKnown();
    updateSortDropdown();
  });

  _bindCardToggle('llama');

  const autorun = $('#llama-autorun-dd');
  if (autorun) initDropdown(autorun, v => _saveLlamaGlobals({ auto_run: v === '1' }));
  const integrate = $('#llama-integrate-dd');
  if (integrate) initDropdown(integrate, async v => {
    await _saveLlamaGlobals({ integrate: v === '1' });
    state.llamaSynced = false;
    await ensureLlamaStateKnown();
  });

  const pickBtn = $('#btn-llama-pickdir');
  if (pickBtn) pickBtn.addEventListener('click', async () => {
    const folders = await callApi('pick_folders');
    if (!folders || !folders.length) return;
    $('#llama-models-dir').value = folders[0];
    await _saveLlamaGlobals({ models_dir: folders[0] });
    flushPendingExperimentalSave();
    renderSettings();
  });

  const resetBtn = $('#btn-llama-resetdir');
  if (resetBtn) resetBtn.addEventListener('click', async () => {
    const dir = llamaStatus.default_models_dir || '';
    $('#llama-models-dir').value = dir;
    await _saveLlamaGlobals({ models_dir: dir });
    flushPendingExperimentalSave();
    renderSettings();
  });
}

const TAGGER_BACKEND_NAMES = { trt: 'TensorRT', webgpu: 'WebGPU', ort: 'CPU' };

function _renderTaggerSection(pStatus) {
  const tcfg = (pStatus && pStatus.config) || {};
  const enabled = !!state.taggerEnabled;
  const ready = !!(pStatus && pStatus.ready);
  const specBadge = ready && pStatus.precision
    ? `${TAGGER_BACKEND_NAMES[pStatus.backend] || 'TensorRT'} ${String(pStatus.precision).toUpperCase()}` : '';
  return `
    <div class="exp-card ${!enabled ? 'is-disabled' : ''}">
      <div class="exp-card-head">
        <label class="switch master-switch">
          <input type="checkbox" id="tagger-enable-toggle" ${enabled ? 'checked' : ''} ${!ready ? 'disabled' : ''}/>
        </label>
        <div class="exp-head-main">
          <div class="exp-title-row"><strong>Hammy-tagger 辅助分类标签</strong>${_statusBadge(pStatus || {}, specBadge)}</div>
          <div class="exp-desc">识别角色、作品/IP 与 General 标签，辅助检索、分类、重命名。</div>
        </div>
        <div class="exp-head-actions">
          ${enabled ? '<button class="ws-btn" id="btn-tagger-clear-tags">清除标签</button>' : ''}
          ${_installBtns('tagger', pStatus || {})}
        </div>
      </div>
      <div id="tagger-cfg-panel" class="exp-cfg-panel" style="display:${state.settingsOpen.has('tagger-cfg') ? 'block' : 'none'}">
        <div class="exp-input-row">
          <div class="field">
            <label data-tip="越高标签输出越严格，调低能减少漏报但大概率增加误报">阈值旋钮</label>
            <input type="number" id="tagger-threshold" min="0.1" max="1" step="0.01" value="${tcfg.threshold || 0.75}"/>
          </div>
          <div class="field">
            <label data-tip="详情展示与检索使用的 General 标签个数">General 数量</label>
            <input type="number" id="tagger-general-count" min="1" max="200" value="${tcfg.general_count || 15}"/>
          </div>
          <div class="field">
            <label data-tip="开启后自动重命名时同步识别标签，作为词条检索查询词">集成到自动重命名</label>
            ${_boolDd('tagger-integration-dd', !!tcfg.integration)}
          </div>
        </div>
      </div>
    </div>`;
}

function _bindTaggerEvents() {
  const toggle = $('#tagger-enable-toggle');
  if (toggle) toggle.addEventListener('change', () => {
    state.taggerEnabled = toggle.checked;
    const card = toggle.closest('.exp-card');
    if (card) card.classList.toggle('is-disabled', !toggle.checked);
    const clearBtn = $('#btn-tagger-clear-tags');
    if (clearBtn) clearBtn.style.display = toggle.checked ? '' : 'none';
    scheduleExperimentalSave(true);
    updateSortDropdown();
    syncSearchModes();
    if (toggle.checked) refreshTaggerBadges();
  });

  _bindCardToggle('tagger');

  ['#tagger-threshold', '#tagger-general-count'].forEach(sel => {
    const el = $(sel);
    if (el) el.addEventListener('input', () => scheduleExperimentalSave());
  });

  const tintDD = $('#tagger-integration-dd');
  if (tintDD) initDropdown(tintDD, () => scheduleExperimentalSave(true));

  const clearBtn = $('#btn-tagger-clear-tags');
  if (clearBtn) clearBtn.addEventListener('click', async () => {
    if (!await showConfirm('确定清除所有已保存的标签数据吗？')) return;
    const r = await apiCall('clear_tagger_tags');
    if (r && r.ok) {
      await refreshTaggerBadges();
      toast(r.message || '已清除', 'ok');
    } else toast('清除失败', 'err');
  });
}

/* ════════════════════════════════════════════════════════════
   安装流程骨架（Hammy / 语音转写 / llama.cpp / 向量检索共用）
   ════════════════════════════════════════════════════════════ */
async function runInstallTask(run, onOk) {
  if (state.installing || state.hfDownloading) {
    toast(state.hfDownloading ? '模型下载进行中，请等待完成' : '已有模块正在安装，请等待完成', 'err');
    return;
  }
  state.installing = true;
  state.stopRequested = false;
  closeSettings();
  gotoLog();
  $('#log').replaceChildren();
  const logEmpty = $('#logEmpty'); if (logEmpty) logEmpty.remove();
  $('#prog-bar').style.width = '0%';
  $('#prog-bar').className = 'active';
  updateStartBtn();
  toast('开始安装，请查看日志面板…');
  try {
    const r = await run();
    if (r && r.ok) {
      $('#prog-bar').style.width = '100%'; $('#prog-bar').className = 'done';
      if (onOk) await onOk(r);
    } else if (r && r.cancelled) {
      $('#prog-bar').className = '';
      __ui.appendLog('安装已取消', 'dim');
      toast('安装已取消', 'dim');
    } else {
      $('#prog-bar').className = '';
      __ui.appendLog('安装失败：' + ((r && r.error) || '').slice(0, 200), 'err');
      toast('安装失败: ' + ((r && r.error) || '').slice(0, 200), 'err');
    }
  } catch (e) {
    $('#prog-bar').className = '';
    __ui.appendLog('安装失败：' + ((e && e.message) || e), 'err');
    toast('安装失败: ' + ((e && e.message) || e), 'err');
  } finally {
    state.installing = false;
    state.stopRequested = false;
    updateStartBtn();
    if ($('#modal').open && state.settings_tab === 'experimental') renderSettings();
  }
}

async function startTaggerInstall(backend) {
  await runInstallTask(
    () => apiCall('install_tagger', backend),
    async () => {
      await apiCall('set_tagger_enabled', true);
      state.taggerEnabled = true;
      updateSortDropdown();
      syncSearchModes();
      refreshTaggerBadges();
      toast('Hammy-tagger 安装完成，已自动启用', 'ok');
    });
}

function _renderTranscribeSection(wStatus) {
  const wcfg = (wStatus && wStatus.config) || {};
  const enabled = !!state.transcribeEnabled;
  const ready = !!(wStatus && wStatus.ready);
  const wModels = (wStatus && wStatus.models) || [];
  const iModels = wModels;
  const installed = (wStatus && wStatus.installed) || {};
  const current = (wStatus && wStatus.current_model) || 'whisper-turbo';
  const injectCur = (wStatus && wStatus.inject_model) || 'sensevoice';

  const _dd = (id, list, cur, emptyTip) => {
    if (list.some(m => installed[m.key])) {
      return `
    <div class="dd dd-block transcribe-model-dd" id="${id}">
      <button class="dd-btn" type="button">
        <span class="dd-label">${esc((list.find(m => m.key === cur) || {}).title || '请选择模型')}</span>
        ${ddArrow()}
      </button>
      <div class="dd-panel">
        ${list.map(m => {
          const isInst = !!installed[m.key];
          return `<div class="dd-opt${m.key === cur ? ' active' : ''}${isInst ? '' : ' disabled'}" data-value="${esc(m.key)}"${isInst ? '' : ` data-tip="${esc(m.hf_repo || m.ms_repo || '')}（未下载，点击打开模型下载）"`}>${esc(m.title)}${isInst ? '' : '（未下载）'}</div>`;
        }).join('')}
      </div>
    </div>`;
    }
    return `
    <div class="dd dd-block transcribe-model-dd is-empty" id="${id}">
      <button class="dd-btn" type="button" data-tip="还没有下载任何模型，点击下方选项打开模型下载">
        <span class="dd-label">暂无已下载模型</span>
        ${ddArrow()}
      </button>
      <div class="dd-panel">
        <div class="dd-opt disabled">${esc(emptyTip)}</div>
      </div>
    </div>`;
  };
  const modelSel = _dd('transcribe-model-dd', wModels, current,
    '还没有下载任何模型，点击打开模型下载');
  const injectSel = _dd('transcribe-inject-model-dd', iModels, injectCur,
    '还没有下载任何模型，点击打开模型下载');
  return `
    <div class="exp-card ${!enabled ? 'is-disabled' : ''}">
      <div class="exp-card-head">
        <label class="switch master-switch">
          <input type="checkbox" id="transcribe-enable-toggle" ${enabled ? 'checked' : ''} ${!ready ? 'disabled' : ''}/>
        </label>
        <div class="exp-head-main">
          <div class="exp-title-row"><strong>Transcribe.cpp 语音转写</strong>${_statusBadge(wStatus || {})}</div>
          <div class="exp-desc">转写视频语音为文字辅助 AI 重命名，部分模型支持导出字幕。</div>
        </div>
        <div class="exp-head-actions">
          ${enabled ? '<button class="ws-btn" id="btn-transcribe-clear">清除转写</button>' : ''}
          ${_installBtns('transcribe', wStatus || {})}
        </div>
      </div>
      <div id="transcribe-cfg-panel" class="exp-cfg-panel" style="display:${state.settingsOpen.has('transcribe-cfg') ? 'block' : 'none'}">
        <div class="exp-input-row">
          <div class="field">
            <label data-tip="右键转写/导出字幕时使用；如需提高输入llm的文本质量可先右键转写">右键转写模型</label>
            ${modelSel}
          </div>
          <div class="field">
            <label data-tip="优先使用右键转写的文本，未转写视频在自动重命名时使用该模型生成参考文本">辅助重命名模型</label>
            ${injectSel}
          </div>
          <div class="field">
            <label data-tip="开启后，自动重命名时对未转写过的视频自动用辅助重命名模型生成语音参考">集成到自动重命名</label>
            ${_boolDd('transcribe-integration-dd', !!wcfg.integration)}
          </div>
        </div>
        <div class="exp-input-row">
          <div class="field">
            <label data-tip="转写推理并发数，调大可提升语音稀疏视频的批量处理速度，越大越吃显存">并发配置</label>
            ${_optDd('transcribe-workers-dd', [1, 2, 3, 4], wcfg.workers || 2)}
          </div>
          <div class="field">
            <label data-tip="转写文本注入重命名提示词时发送 [MM:SS] 时间标记，AI 可结合台词时间轴理解内容">发送时间戳</label>
            ${_boolDd('transcribe-ts-dd', !!wcfg.inject_timestamps)}
          </div>
          <div class="field">
            <label data-tip="注入重命名 AI 提示词的最大字符数；辅助重命名模型推理到此字符数即提前停止">提示词截断</label>
            <input type="number" id="transcribe-max-chars" min="100" step="100" value="${wcfg.max_chars || 2000}"/>
          </div>
        </div>
      </div>
    </div>`;
}

function _boolDd(id, on, onText = '开启', offText = '关闭') {
  return `
    <div class="dd" id="${id}">
      <button class="dd-btn" type="button"><span class="dd-label">${on ? onText : offText}</span>${ddArrow()}</button>
      <div class="dd-panel">
        <div class="dd-opt${on ? ' active' : ''}" data-value="1">${onText}</div>
        <div class="dd-opt${on ? '' : ' active'}" data-value="0">${offText}</div>
      </div>
    </div>`;
}

function _optDd(id, values, sel) {
  const opts = values.map(v =>
    `<div class="dd-opt${v === sel ? ' active' : ''}" data-value="${v}">${v}</div>`).join('');
  return `
    <div class="dd" id="${id}">
      <button class="dd-btn" type="button"><span class="dd-label">${sel}</span>${ddArrow()}</button>
      <div class="dd-panel">${opts}</div>
    </div>`;
}

function _bindTranscribeEvents() {
  const toggle = $('#transcribe-enable-toggle');
  if (toggle) toggle.addEventListener('change', () => {
    state.transcribeEnabled = toggle.checked;
    const card = toggle.closest('.exp-card');
    if (card) card.classList.toggle('is-disabled', !toggle.checked);
    const clearBtn = $('#btn-transcribe-clear');
    if (clearBtn) clearBtn.style.display = toggle.checked ? '' : 'none';
    scheduleExperimentalSave(true);
    if (toggle.checked) refreshTranscribeBadges();
  });

  _bindCardToggle('transcribe');

  ['#transcribe-max-chars'].forEach(sel => {
    const el = $(sel);
    if (el) el.addEventListener('input', () => scheduleExperimentalSave());
  });
  ['#transcribe-workers-dd', '#transcribe-ts-dd', '#transcribe-integration-dd'].forEach(sel => {
    const el = $(sel);
    if (el) initDropdown(el, () => scheduleExperimentalSave(true));
  });

  const modelDD = $('#transcribe-model-dd');
  if (modelDD) initDropdown(modelDD, () => scheduleExperimentalSave(true));

  if (modelDD) modelDD.querySelectorAll('.dd-opt.disabled').forEach(opt => {
    opt.addEventListener('click', (e) => {
      e.stopPropagation();
      modelDD.classList.remove('open');
      openTranscribeModelDialog();
    });
  });

  const injectDD = $('#transcribe-inject-model-dd');
  if (injectDD) initDropdown(injectDD, () => scheduleExperimentalSave(true));

  if (injectDD) injectDD.querySelectorAll('.dd-opt.disabled').forEach(opt => {
    opt.addEventListener('click', (e) => {
      e.stopPropagation();
      injectDD.classList.remove('open');
      openTranscribeModelDialog();
    });
  });

  const clearBtn = $('#btn-transcribe-clear');
  if (clearBtn) clearBtn.addEventListener('click', async () => {
    if (!await showConfirm('确定清除所有已保存的语音转写数据吗？')) return;
    const r = await apiCall('clear_transcribe_transcripts');
    if (r && r.ok) {
      state.transcribeTranscribedIds.clear();
      state.transcribeSilentIds.clear();
      refreshGridData(); toast(r.message || '已清除', 'ok');
    } else toast('清除失败', 'err');
  });
}

async function startTranscribeInstall(model, injectModel) {
  await runInstallTask(
    () => apiCall('install_transcribe', model, injectModel),
    async () => {
      await apiCall('set_transcribe_enabled', true);
      state.transcribeEnabled = true;
      state.transcribeModel = model;
      refreshTranscribeBadges();
      toast('语音转写安装完成，已自动启用', 'ok');
    });
}

/* ════════════════════════════════════════════════════════════
   模型下载弹窗（语音转写模型管理 / llama.cpp HF 搜索下载 共用骨架）
   ════════════════════════════════════════════════════════════ */
function _hfFmtSize(n) {
  if (!n) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let v = n, i = 0;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return v.toFixed(v >= 100 || i === 0 ? 0 : 1) + ' ' + units[i];
}

function _hfFmtCount(n) {
  if (n >= 1000000) return (n / 1000000).toFixed(1) + 'M';
  if (n >= 1000) return (n / 1000).toFixed(1) + 'K';
  return String(n);
}

function _hfFmtDate(iso) {
  if (!iso) return '-';
  const d = new Date(iso);
  if (isNaN(d.getTime())) return '-';
  const p = n => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

function _hfBox() {
  const bg = $('#modelDialog');
  return bg ? { bg, box: bg } : null;
}

function _makeModelDownloader(cfg) {
  const dl = { active: false, done: false, last: null, title: '', preset: null };
  const shown = () => {
    const c = _hfBox();
    return c && c.bg.open && c.box.classList.contains(cfg.dialogCls) ? c : null;
  };
  function renderProgress(box) {
    const s = dl.last || {};
    const file = s.file ? String(s.file).split('/').pop() : '';
    const pct = Math.round((s.batch_pct || 0) * 100);
    const speed = s.speed ? ` · ${_hfFmtSize(s.speed)}/s` : '';
    box.innerHTML = `
      <div class="confirm-title">正在下载 ${esc(dl.title)}</div>
      <div class="hf-prog-file" id="dlProgFile">${file || '准备中…'}</div>
      <div class="hf-prog-bar"><div class="hf-prog-fill" id="dlProgFill" style="width:${pct}%"></div></div>
      <div class="hf-prog-num" id="dlProgNum">${s.batch_total
        ? `${_hfFmtSize(s.batch_done)} / ${_hfFmtSize(s.batch_total)}（${pct}%）${speed}`
        : '正在连接下载服务器…'}</div>
      <div class="confirm-foot">
        <button class="btn" id="dlBackground">后台下载</button>
        <button class="btn danger" id="dlCancel">取消下载</button>
      </div>`;
    $('#dlBackground').addEventListener('click', () => close(true));
    $('#dlCancel').addEventListener('click', () => {
      if (!dl.active) return;
      apiCall('model_cancel_download').catch(() => {});
      toastBusy('正在取消下载…');
    });
  }
  function onProgress(ev) {
    if (ev && dl.active) {
      dl.last = ev;
      if (ev.type === 'file_start') {
        state.hfDlPct = Math.round((ev.batch_pct || 0) * 100);
        state.hfDlSpeed = 0;
      } else if (ev.type === 'progress') {
        state.hfDlPct = Math.round((ev.batch_pct || 0) * 100);
        state.hfDlSpeed = ev.speed || 0;
      }
      updateMiniProg();
    }
    const c = shown();
    if (!c) return;
    const t = ev && ev.type;
    const file = ev && ev.file ? String(ev.file).split('/').pop() : '';
    if (t === 'file_start') {
      const pf = $('#dlProgFile'), pn = $('#dlProgNum'), fill = $('#dlProgFill');
      const pct = Math.round((ev.batch_pct || 0) * 100);
      if (pf) pf.textContent = `[${ev.idx}/${ev.count}] ${file}`;
      if (pn) pn.textContent = `${_hfFmtSize(ev.batch_done)} / ${_hfFmtSize(ev.batch_total)}（${pct}%）`;
      if (fill) fill.style.width = Math.min(100, pct) + '%';
    } else if (t === 'progress') {
      const pf = $('#dlProgFile'), pn = $('#dlProgNum'), fill = $('#dlProgFill');
      const pct = Math.round((ev.batch_pct || 0) * 100);
      if (pf) pf.textContent = file;
      if (pn) pn.textContent = `${_hfFmtSize(ev.batch_done)} / ${_hfFmtSize(ev.batch_total)}（${pct}%）`
        + (ev.speed ? ` · ${_hfFmtSize(ev.speed)}/s` : '');
      if (fill) fill.style.width = Math.min(100, pct) + '%';
    }
  }
  function finish() {
    state.hfDownloading = false;
    state.hfDlPct = 0;
    state.hfDlSpeed = 0;
    state.dlKind = null;
    updateMiniProg();
    dl.active = false;
    dl.done = true;
    if (cfg.finishExtra) cfg.finishExtra();
  }
  function showResult(box, r) {
    let title, msg;
    if (!r || r.error) {
      title = r && r.busy ? '无法开始下载' : '下载失败';
      msg = `<div class="hf-msg">${esc((r && r.error) || '未知错误')}</div>`;
    } else if (r.cancelled) {
      title = '下载已取消';
      msg = `<div class="hf-msg">${cfg.cancelledMsg(r)}</div>`;
    } else if (r.failed && r.failed.length) {
      title = '下载完成（部分失败）';
      msg = `<div class="hf-msg">
        <div class="ok">成功 ${r.downloaded} 个文件</div>
        <div class="err">失败 ${r.failed.length} 个文件</div>
        ${r.failed.map(f => `<div class="err">· ${esc(f.file)} — ${esc(f.error)}</div>`).join('')}
      </div>`;
    } else {
      title = '下载完成';
      msg = `<div class="hf-msg">${cfg.successMsg(r)}</div>`;
    }
    box.innerHTML = `
      <div class="confirm-title">${title}</div>
      ${msg}
      <div class="confirm-foot"><button class="btn primary" id="dlResultClose">关闭</button></div>`;
    $('#dlResultClose').addEventListener('click', () => close());
  }
  function onDone(ev) {
    if (!dl.active) return;
    const presetInfo = dl.preset;
    dl.preset = null;
    finish();
    const err = !ev || ev.error;
    const cancelled = !!(ev && ev.cancelled);
    const failed = (ev && ev.failed) || [];
    if (err) toast('模型下载失败: ' + ((ev && ev.error) || '未知错误'), 'err', true);
    else if (cancelled) toast('模型下载已取消，已下载部分保留', 'info', true);
    else if (failed.length) toast(`模型下载完成: 成功 ${ev.downloaded} 个，失败 ${failed.length} 个`, 'err', true);
    else toast(`模型下载完成，已下载 ${ev.downloaded} 个模型文件`, 'ok', true);
    const c = shown();
    if (c) showResult(c.box, ev);
    if (!err && !cancelled) cfg.afterDone(presetInfo);
  }
  function start(box, title, apiPromise, presetInfo) {
    if (state.hfDownloading) { toast('已有模型下载进行中，请等待完成', 'err'); return; }
    if (state.installing) { toast('已有模块正在安装，请等待完成', 'err'); return; }
    dl.active = true;
    dl.done = false;
    dl.last = null;
    dl.title = title;
    dl.preset = presetInfo || null;
    state.hfDownloading = true;
    state.hfDlPct = 0;
    state.hfDlSpeed = 0;
    state.dlKind = cfg.kind;
    updateMiniProg();
    if (cfg.startExtra) cfg.startExtra();
    renderProgress(box);
    window[cfg.progressKey] = onProgress;
    window[cfg.doneKey] = onDone;
    apiPromise
      .then(r => {
        if (r && r.error && dl.active && !dl.done) {
          dl.preset = null;
          finish();
          const c = shown();
          if (c) showResult(c.box, r);
        }
      })
      .catch(e => {
        if (!dl.active || dl.done) return;
        dl.preset = null;
        finish();
        const c = shown();
        if (c) showResult(c.box, { error: (e && e.message) || String(e) });
      });
  }
  function close(keepBackground) {
    const c = _hfBox();
    if (!c) return;
    if (keepBackground && dl.active) {
      toast('已转入后台下载，顶栏圆环显示进度', 'dim');
    } else {
      delete window[cfg.progressKey];
      delete window[cfg.doneKey];
      if (state.hfDownloading && state.dlKind === cfg.kind) {
        state.hfDownloading = false; state.hfDlPct = 0; state.hfDlSpeed = 0;
        state.dlKind = null; updateMiniProg();
      }
      dl.active = false;
      if (cfg.onClose) cfg.onClose();
    }
    c.bg.close();
  }
  return { dl, renderProgress, start, close };
}

function makeModelManager(cfg) {
  const mgr = {
    data: null,
    dlApi: null,
    async open() {
      const ctx = _hfBox();
      if (!ctx) return;
      const { bg, box } = ctx;
      if (bg.open) { toast('请先关闭当前弹窗', 'dim'); return; }
      if (state.hfDownloading && state.dlKind !== cfg.dlKind) { toast('已有模型下载进行中，请等待完成', 'err'); return; }
      if (mgr.dlApi.dl.active) {
        box.classList.add(cfg.dialogCls);
        mgr.dlApi.renderProgress(box);
        bg.showModal();
        bg.focus();
        return;
      }
      let st;
      try { st = await apiCall(cfg.statusApi); } catch (e) { st = null; }
      if (!st) { toast('获取模型状态失败', 'err'); return; }
      mgr.data = { models: st.models || [], installed: st.installed || {}, current: st.current_model || '' };
      box.classList.add(cfg.dialogCls);
      mgr.renderList(box);
      bg.showModal();
      bg.focus();
    },
    renderList(box) {
      box.innerHTML = `
    <div class="confirm-title">${esc(cfg.title)}</div>
    <div class="wm-list">${mgr.data.models.map(m => mgr.rowHtml(m)).join('')}</div>
    <div class="confirm-foot"><button class="btn" id="wmClose">关闭</button></div>`;
      $('#wmClose').addEventListener('click', () => mgr.dlApi.close());
      box.querySelectorAll('.wm-dl-btn').forEach(btn =>
        btn.addEventListener('click', () => mgr.startDownload(box, btn.dataset.key)));
    },
    rowHtml(m) {
      const isInst = !!mgr.data.installed[m.key];
      const isCur = m.key === mgr.data.current;
      const badge = isInst
        ? `<span class="exp-badge ok">${icon('check')} 已安装${isCur ? ' · 当前使用' : ''}</span>`
        : '';
      const action = isInst ? '' : `
    <button class="ws-btn primary wm-dl-btn" data-key="${esc(m.key)}">${icon('download')} 下载</button>`;
      return `<div class="wm-row">
    <div class="wm-main">
      <div class="wm-name">${esc(m.title)}${m.recommended ? '<span class="mirror-rec-badge">推荐</span>' : ''}</div>
      <div class="wm-desc" data-tip="${esc(m.repo || '')}" data-tip-trunc>${esc(m.desc || '')} · ${esc(m.size_label || '')}${isInst ? '' : ' · ' + esc(m.repo || '')}</div>
    </div>
    <div class="wm-right">${badge}${action}</div>
  </div>`;
    },
    startDownload(box, key) {
      const meta = (mgr.data.models || []).find(m => m.key === key) || { title: '模型' };
      mgr.dlApi.start(box, meta.title, apiCall(cfg.downloadApi, key));
    },
    refresh() {
      apiCall(cfg.statusApi).then(st => {
        if (!st || !mgr.data) return;
        mgr.data.installed = st.installed || {};
        mgr.data.current = st.current_model || '';
        const ctx = _hfBox();
        if (ctx && ctx.bg.open && ctx.box.classList.contains(cfg.dialogCls)) {
          mgr.renderList(ctx.box);
        }
      }).catch(() => {});
    },
  };
  return mgr;
}

const _wMgr = makeModelManager({
  title: '语音转写模型管理', dlKind: 'transcribe', dialogCls: 'wm-dialog',
  statusApi: 'get_transcribe_status', downloadApi: 'download_transcribe_model',
});
_wMgr.dlApi = _makeModelDownloader({
  kind: 'transcribe', dialogCls: 'wm-dialog',
  progressKey: '__onTranscribeModelProgress', doneKey: '__onTranscribeModelDone',
  cancelledMsg: () => '未完成的文件已清理，再次下载将从零开始。',
  successMsg: r => `<div class="ok">已下载 ${r.downloaded} 个文件到模型目录</div>
      <div class="hf-files-hint" style="margin-top:4px">关闭弹窗后，在卡片「当前模型」下拉中选择该模型即可切换。</div>`,
  afterDone: () => _wMgr.refresh(),
  onClose: () => {
    _wMgr.data = null;
    if ($('#modal').open && state.settings_tab === 'experimental') renderSettings();
  },
});
const openTranscribeModelDialog = _wMgr.open;

let _hfLastSrc = 'hf';
const HF_SOURCES = {
  hf: {
    endpoint: 'hf-mirror.com',
    ph: '请输入关键词搜索，如 Qwen3.5 9B GGUF',
    sorts: [['trendingScore', '热门'], ['lastModified', '更新时间'], ['createdAt', '最新创建'], ['downloads', '下载量'], ['likes', '收藏数']],
  },
  ms: {
    endpoint: 'modelscope.cn',
    ph: '输入关键词，留空浏览热门模型',
    sorts: [['trendingScore', '热门'], ['downloads', '下载量'], ['likes', '收藏数']],
  },
};

const HF_RECS = [
  { title: 'Gemma4 E4B', desc: '6GB 显存可用',
    repo: 'unsloth/gemma-4-E4B-it-qat-GGUF',
    files: ['gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf', 'mmproj-F16.gguf'] },
  { title: 'Qwen3.5 9B', desc: '8GB 显存可用',
    repo: 'unsloth/Qwen3.5-9B-GGUF',
    files: ['Qwen3.5-9B-UD-IQ3_XXS.gguf', 'mmproj-F16.gguf'] },
  { title: 'Gemma4 12B', desc: '12GB 显存可用',
    repo: 'unsloth/gemma-4-12B-it-qat-GGUF',
    files: ['gemma-4-12B-it-qat-UD-Q4_K_XL.gguf', 'mmproj-F16.gguf'] },
  { title: 'Glimmer-1.5', desc: '20GB 显存可用',
    repo: 'DoremySL/Muse-Glimmer-1.5-30B-NVFP4-GGUF',
    files: ['Muse-Glimmer-1.5-30B-NVFP4.gguf', 'mmproj-Muse-Glimmer-1.5-30B-INT4.gguf'],
    preset: { ctx: 81920, reasoning_mode: 'medium', image_max_tokens: '256' } },
];

let _hfData = null;
const _hfDlApi = _makeModelDownloader({
  kind: 'llama', dialogCls: 'hf-dialog',
  progressKey: '__onHfDownloadProgress', doneKey: '__onHfDownloadDone',
  cancelledMsg: r => `成功 ${r.downloaded} 个文件。未完成的文件已清理，再次下载将从零开始。`,
  successMsg: r => `<div class="ok">已下载 ${r.downloaded} 个文件到模型文件夹</div>` +
    (r.dir ? `<div class="hf-files-hint" style="margin-top:4px">${esc(r.dir)}</div>` : ''),
  startExtra: () => {
    const dlBtn = $('#btn-llama-download');
    if (dlBtn) { dlBtn.innerHTML = `${icon('download')} 下载中…`; dlBtn.classList.remove('is-guide'); dlBtn.classList.add('primary'); }
  },
  finishExtra: () => {
    const dlBtn = $('#btn-llama-download');
    if (dlBtn) {
      dlBtn.innerHTML = `${icon('download')} 下载模型`;
      dlBtn.classList.remove('primary');
      dlBtn.classList.toggle('is-guide', !!$('#llama-model-dd.is-empty'));
    }
  },
  afterDone: (presetInfo) => rescanLlamaModels('', presetInfo),
  onClose: () => { _hfData = null; },
});

async function openHfDownloadDialog() {
  const ctx = _hfBox();
  if (!ctx) return;
  const { bg, box } = ctx;
  if (bg.open) { toast('请先关闭当前弹窗', 'dim'); return; }
  if (state.hfDownloading && state.dlKind !== 'llama') { toast('已有模型下载进行中，请等待完成', 'err'); return; }
  box.classList.remove('hf-files-view');
  if (_hfDlApi.dl.active) {
    box.classList.add('hf-dialog');
    _hfDlApi.renderProgress(box);
    bg.showModal();
    bg.focus();
    return;
  }
  _hfData = { src: _hfLastSrc, repoId: '', gguf: [], mmproj: [], search: {} };
  box.classList.add('hf-dialog');
  _hfRenderSearch(box);
  bg.showModal();
  bg.focus();
}

function _hfRenderSearch(box) {
  box.classList.add('hf-files-view');
  const src = _hfData.src;
  const meta = HF_SOURCES[src];
  box.innerHTML = `
    <button class="hf-dlg-close" id="hfDlgClose" type="button" aria-label="关闭"><svg class="ic"><use href="#ic-close"></use></svg></button>
    <div class="confirm-title hf-head-row">搜索模型
      <div class="dd search-mode hf-src-dd" id="hfSrcSel">
        <button class="dd-btn" type="button"><span class="dd-label">${meta.endpoint}</span>${ddArrow()}</button>
        <div class="dd-panel">
          ${Object.entries(HF_SOURCES).map(([k, v]) =>
            `<div class="dd-opt${k === src ? ' active' : ''}" data-value="${k}">${v.endpoint}</div>`).join('')}
        </div>
      </div>
    </div>
    <div class="hf-search-row">
      <div class="search-widget hf-search-widget">
        <div class="dd search-mode" id="hfSortSel">
          <button class="dd-btn" type="button"><span class="dd-label">热门</span>${ddArrow()}</button>
          <div class="dd-panel">
            ${meta.sorts.map(([v, t], i) =>
              `<div class="dd-opt${i === 0 ? ' active' : ''}" data-value="${v}">${t}</div>`).join('')}
          </div>
        </div>
        <span class="search-sep"></span>
        <input type="text" id="hfSearchInput" placeholder="${esc(meta.ph)}"/>
      </div>
      <button class="btn primary" id="hfSearchBtn">搜索</button>
    </div>
    <div class="hf-recs" id="hfRecs">
      <div class="hf-recs-title">推荐模型</div>
      <div class="wm-list">
        ${HF_RECS.map((r, i) => `
        <div class="wm-row">
          <div class="wm-main">
            <div class="wm-name">${esc(r.title)}<span class="hf-rec-desc">· ${esc(r.desc)}</span></div>
          </div>
          <div class="wm-right">
            <button class="ws-btn primary hf-rec-btn" type="button" data-idx="${i}"
                    data-tip="下载" aria-label="下载 ${esc(r.title)}">${icon('download')}</button>
          </div>
        </div>`).join('')}
      </div>
    </div>
    <div class="hf-results" id="hfResults">
    </div>`;

  $('#hfSearchInput').focus();
  const sortDD = $('#hfSortSel');
  const srcDD = $('#hfSrcSel');

  const PAGE_SIZE = 20;
  const page = { kw: '', sort: '', cursor: '', exhausted: false, loading: false, seq: 0, searched: false };
  const setRecs = visible => {
    const el = $('#hfRecs');
    if (el) el.style.display = visible ? '' : 'none';
  };

  const renderModels = list => list.map(m => {
    const rid = m.id || m.modelId || '?';
    const dl = typeof m.downloads === 'number' ? _hfFmtCount(m.downloads) : '-';
    const gated = m.gated ? '<span class="hf-badge gated">需授权</span>' : '';
    return `<div class="hf-result" data-repo="${esc(rid)}">
      <div class="hf-result-main">${esc(rid)}${gated}<button class="hf-open-btn" type="button" data-tip="查看模型介绍"><svg class="ic"><use href="#ic-external"></use></svg></button></div>
      <div class="hf-result-sub">更新 ${_hfFmtDate(m.lastModified)} · 下载 ${dl} · 收藏 ${typeof m.likes === 'number' ? _hfFmtCount(m.likes) : 0}</div>
    </div>`;
  }).join('');

  const cacheSearch = () => {
    const res = $('#hfResults');
    if (!_hfData || !res) return;
    if (!page.searched) {
      delete _hfData.search[src];
      return;
    }
    _hfData.search[src] = { kw: page.kw, sort: page.sort, html: res.innerHTML,
                            cursor: page.cursor, exhausted: page.exhausted };
  };

  const maybeFill = () => {
    const el = $('#hfResults');
    if (!el) return;
    if (!page.loading && !page.exhausted && el.scrollHeight <= el.clientHeight + 10) loadMore();
  };

  const doSearch = async () => {
    const kw = $('#hfSearchInput').value.trim();
    const sort = getDropdownValue($('#hfSortSel')) || 'trendingScore';
    const res = $('#hfResults');
    if (!kw && src === 'hf') { res.innerHTML = '<div class="hf-hint">请输入搜索关键词</div>'; return; }
    page.searched = true;
    setRecs(false);
    page.kw = kw; page.sort = sort; page.cursor = ''; page.exhausted = false;
    const seq = ++page.seq;
    page.loading = true;
    res.innerHTML = '<div class="hf-hint">搜索中…</div>';
    let r;
    try { r = await apiCall('model_search', src, kw, sort, PAGE_SIZE, ''); }
    catch (e) {
      if (seq === page.seq) { page.loading = false; res.innerHTML = '<div class="hf-hint">搜索失败，请检查网络后重试</div>'; }
      return;
    }
    if (seq !== page.seq) return;
    page.loading = false;
    if (!r || !r.ok) {
      res.innerHTML = `<div class="hf-hint">${esc((r && r.error) || '搜索失败')}</div>`;
      return;
    }
    const list = r.results || [];
    if (!list.length) { res.innerHTML = '<div class="hf-hint">无匹配结果，换个关键词试试</div>'; page.exhausted = true; return; }
    page.cursor = r.next_cursor || '';
    page.exhausted = !r.has_more;
    res.innerHTML = renderModels(list);
    cacheSearch();
    maybeFill();
  };

  const loadMore = async () => {
    if (page.loading || page.exhausted) return;
    page.loading = true;
    const seq = ++page.seq;
    const res = $('#hfResults');
    if (!res) { page.loading = false; return; }
    const more = document.createElement('div');
    more.className = 'hf-hint';
    more.textContent = '加载中…';
    res.appendChild(more);
    let r = null;
    try { r = await apiCall('model_search', src, page.kw, page.sort, PAGE_SIZE, page.cursor); }
    catch (e) { }
    more.remove();
    if (seq !== page.seq) return;
    page.loading = false;
    if (!r || !r.ok) return;
    const list = r.results || [];
    page.cursor = r.next_cursor || '';
    page.exhausted = !r.has_more;
    if (list.length) res.insertAdjacentHTML('beforeend', renderModels(list));
    if (page.exhausted) res.insertAdjacentHTML('beforeend', '<div class="hf-hint">没有更多了</div>');
    cacheSearch();
    maybeFill();
  };

  if (sortDD) initDropdown(sortDD, () => doSearch());
  initDropdown(srcDD, (v) => {
    if (v === _hfData.src) return;
    cacheSearch();
    _hfData.src = v;
    _hfLastSrc = v;
    _hfRenderSearch(box);
  });

  $('#hfSearchBtn').addEventListener('click', doSearch);
  $('#hfSearchInput').addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.isComposing && e.keyCode !== 229) doSearch();
  });
  $('#hfSearchInput').addEventListener('input', e => {
    if (!e.target.value.trim()) {
      page.searched = false;
      delete _hfData.search[src];
      setRecs(true);
    }
  });
  box.querySelectorAll('.hf-rec-btn').forEach(btn => btn.addEventListener('click', () => {
    const rec = HF_RECS[Number(btn.dataset.idx)];
    if (rec) {
      const presetInfo = rec.preset ? { repo: rec.repo, files: rec.files, preset: rec.preset } : null;
      _hfDlApi.start(box, rec.title, apiCall('model_download', 'ms', rec.repo, rec.files), presetInfo);
    }
  }));
  $('#hfResults').addEventListener('scroll', () => {
    const el = $('#hfResults');
    if (el.scrollTop + el.clientHeight >= el.scrollHeight - 60) loadMore();
  }, { passive: true });
  $('#hfResults').addEventListener('click', e => {
    const btn = e.target.closest('.hf-open-btn');
    if (btn) {
      e.stopPropagation();
      apiCall('model_open_repo', _hfData.src, btn.closest('.hf-result').dataset.repo).catch(() => {});
      return;
    }
    const row = e.target.closest('.hf-result');
    if (row) _hfOpenFiles(box, row.dataset.repo);
  });

  const cached = _hfData.search[src];
  if (cached) {
    page.searched = true;
    $('#hfSearchInput').value = cached.kw;
    if (meta.sorts.some(([v]) => v === cached.sort)) setDropdownValue(sortDD, cached.sort);
    page.kw = cached.kw; page.sort = cached.sort;
    page.cursor = cached.cursor || '';
    page.exhausted = !!cached.exhausted;
    $('#hfResults').innerHTML = cached.html;
  } else {
    $('#hfResults').replaceChildren();
  }
  setRecs(!page.searched);
}

async function _hfOpenFiles(box, repoId) {
  box.classList.add('hf-files-view');
  box.innerHTML = `
    <button class="hf-dlg-close" id="hfDlgClose" type="button" aria-label="关闭"><svg class="ic"><use href="#ic-close"></use></svg></button>
    <div class="confirm-title">${esc(repoId)}</div>
    <div class="hf-hint">加载文件列表…</div>`;
  let r;
  try { r = await apiCall('model_repo_files', _hfData.src, repoId); }
  catch (e) { r = null; }
  if (!r || !r.ok) {
    box.innerHTML = `
      <div class="confirm-title">${esc(repoId)}</div>
      <div class="hf-msg">${esc((r && r.error) || '获取文件列表失败')}</div>
      <div class="confirm-foot">
        <button class="btn" id="hfFilesFailBack">返回搜索</button>
        <button class="btn primary" id="hfFilesFailClose">关闭</button>
      </div>`;
    $('#hfFilesFailBack').addEventListener('click', () => _hfRenderSearch(box));
    $('#hfFilesFailClose').addEventListener('click', () => _hfDlApi.close());
    return;
  }
  _hfData.repoId = repoId;
  _hfData.gguf = r.gguf || [];
  _hfData.mmproj = r.mmproj || [];
  _hfRenderFiles(box, r);
}

function _hfRenderFiles(box, r) {
  const col = (title, items) => {
    if (!items.length) {
      return `<div class="hf-col"><div class="hf-col-head">${title}<span class="hf-col-count">0 个</span></div>
        <div class="hf-col-list"><div class="hf-empty-col">无文件</div></div></div>`;
    }
    return `<div class="hf-col"><div class="hf-col-head">${title}<span class="hf-col-count">${items.length} 个</span></div>
      <div class="hf-col-list">${items.map(f => `
        <label class="hf-file-row" data-tip="${esc(f.name)}">
          <input type="checkbox" data-name="${esc(f.name)}" data-size="${f.size || 0}"/>
          <span class="hf-file-name">${esc(f.name)}</span>
          <span class="hf-file-size">${_hfFmtSize(f.size)}</span>
        </label>`).join('')}</div></div>`;
  };
  box.innerHTML = `
    <button class="hf-dlg-close" id="hfDlgClose" type="button" aria-label="关闭"><svg class="ic"><use href="#ic-close"></use></svg></button>
    <div class="confirm-title">${esc(_hfData.repoId)}</div>
    <div class="hf-files-hint">保存到：${esc(r.models_dir || '')}</div>
    <div class="hf-files-cols">
      ${col('模型 (.gguf)', _hfData.gguf)}
      ${col('多模态投影 (mmproj)', _hfData.mmproj)}
    </div>
    <div class="hf-dl-summary" id="hfDlSummary"></div>
    <div class="confirm-foot">
      <button class="btn" id="hfFilesBack">返回搜索</button>
      <button class="btn primary" id="hfStartDl">下载选中</button>
    </div>`;

  $('#hfFilesBack').addEventListener('click', () => _hfRenderSearch(box));
  const updateSummary = () => {
    const sel = box.querySelectorAll('.hf-file-row input:checked');
    let size = 0;
    for (let i = 0; i < sel.length; i++) size += Number(sel[i].dataset.size) || 0;
    $('#hfDlSummary').textContent = `已选 ${sel.length} 个文件，共 ${_hfFmtSize(size)}`;
  };
  const cols = box.querySelector('.hf-files-cols');
  if (cols) {
    cols.addEventListener('change', e => {
      if (e.target.matches('.hf-file-row input')) updateSummary();
    });
  }
  updateSummary();
  $('#hfStartDl').addEventListener('click', () => {
    const sel = [...box.querySelectorAll('.hf-file-row input:checked')].map(i => i.dataset.name);
    if (!sel.length) { toast('请至少勾选一个文件', 'err'); return; }
    _hfStartDownload(box, sel);
  });
}

function _hfStartDownload(box, sel) {
  _hfDlApi.start(box, _hfData.repoId, apiCall('model_download', _hfData.src, _hfData.repoId, sel));
}

const LLAMA_DEFAULT_PROXY = 'https://gh-proxy.com/';

async function showLlamaCudaDialog() {
  const dlg = openMirrorDialog('');
  if (!dlg) return;
  const box = dlg.box;

  let cleaned = false;
  function cleanup() {
    if (cleaned) return;
    cleaned = true;
    dlg.close();
  }
  box.addEventListener('close', () => { cleaned = true; }, { once: true });

  let stable = null;
  let pre = null;
  let preLoading = false;
  let preErr = '';
  let channel = 'stable';
  const selected = { stable: null, pre: null };
  let stableErr = '';

  function checkedMethod() {
    const r = box.querySelector('input[name="llama-method"]:checked');
    return r ? r.value : 'auto';
  }
  function proxyValue() {
    const inp = box.querySelector('#llama-proxy-input');
    return (inp && inp.value.trim()) || LLAMA_DEFAULT_PROXY;
  }

  function renderShell() {
    box.innerHTML = `
      <div class="mirror-body">
        <div id="llama-build-wrap"></div>
        <div class="mirror-section">
          <div class="mirror-opts">
            <label class="mirror-opt selected">
              <input type="radio" name="llama-method" value="auto" checked/>
              <span class="mirror-opt-name">自动选择下载源<small class="mirror-opt-url">测速对比 GitHub 直连与内置加速源，择优下载</small></span>
            </label>
            <label class="mirror-opt">
              <input type="radio" name="llama-method" value="proxy"/>
              <span class="mirror-opt-name">使用加速代理<small class="mirror-opt-url">使用代理加速站，直连下载受限时可尝试</small></span>
              <input type="text" id="llama-proxy-input" class="mirror-url-input" spellcheck="false"
                     style="display:none" value="${esc(LLAMA_DEFAULT_PROXY)}"
                     placeholder="${esc(LLAMA_DEFAULT_PROXY)}"
                     data-tip="当前代理失效时请自行查找最新可用GitHub加速站地址填入"/>
            </label>
            <label class="mirror-opt">
              <input type="radio" name="llama-method" value="manual"/>
              <span class="mirror-opt-name">手动安装<small class="mirror-opt-url">自行下载解压或编译后放入对应文件夹</small></span>
            </label>
          </div>
        </div>
      </div>
      <div class="confirm-foot">
        <button class="btn" id="llamaCancel">取消</button>
        <button class="btn primary" id="llamaOk">开始安装</button>
      </div>`;

    bindMirrorRadios(box, onMethodChange);

    box.querySelector('#llamaCancel').onclick = cleanup;
    box.querySelector('#llamaOk').onclick = onOk;
  }

  function onMethodChange() {
    const method = checkedMethod();
    const proxyInput = box.querySelector('#llama-proxy-input');
    const buildWrap = box.querySelector('#llama-build-wrap');
    if (!buildWrap) return;
    if (proxyInput) proxyInput.style.display = method === 'proxy' ? '' : 'none';
    if (method === 'manual') {
      buildWrap.style.display = 'none';
      box.querySelector('#llamaOk').textContent = '手动安装';
    } else {
      buildWrap.style.display = '';
      box.querySelector('#llamaOk').textContent = '开始安装';
    }
  }

  async function loadStable() {
    stableErr = '';
    renderBuildLoading();
    const r = await _prefetchLlamaStable();
    if (cleaned) return;
    const ch = r && r.ok ? (r.channels || []).find(c => c.id === 'stable') : null;
    if (!ch) {
      stableErr = (r && r.error) || '获取稳定版构建失败';
      renderBuildError();
      return;
    }
    stable = { gpu: r.gpu || {}, channel: ch };
    renderBuildList();
  }

  async function fetchPre(force = false) {
    if (preLoading) return;
    preLoading = true;
    preErr = '';
    if (stable) renderBuildList();
    let r = null;
    let err = '';
    try { r = await apiCall('get_llama_releases', !!force); }
    catch (e) { err = '网络请求异常'; }
    if (cleaned) return;
    preLoading = false;
    const ch = r && r.ok ? (r.channels || []).find(c => c.id === 'pre') : null;
    if (!ch) preErr = err || (r && r.error) || '未找到可用的预发布构建';
    else pre = ch;
    if (stable) renderBuildList();
  }

  function renderBuildLoading() {
    const wrap = box.querySelector('#llama-build-wrap');
    if (!wrap) return;
    wrap.innerHTML = `
      <div class="mirror-loading">
        <div class="spinner"></div>
        <div class="load-hint">正在准备稳定版构建列表…</div>
      </div>`;
  }

  function renderBuildError() {
    const wrap = box.querySelector('#llama-build-wrap');
    if (!wrap) return;
    wrap.innerHTML = `
      <div class="mirror-error">
        <div class="err-msg">获取稳定版构建列表失败: ${esc(stableErr)}</div>
        <div class="load-hint">失败时请稍后再试，或改选「手动安装」</div>
        <button class="btn" id="llama-retry">重试</button>
      </div>`;
    box.querySelector('#llama-retry').onclick = () => loadStable();
  }

  function renderBuildList() {
    const wrap = box.querySelector('#llama-build-wrap');
    if (!wrap) return;
    const gpu = (stable && stable.gpu) || {};
    const cur = channel === 'pre' && pre ? pre : stable.channel;
    function buildLabel(b) {
      if (!b) return '';
      if (b.type === 'cuda') return 'CUDA ' + b.ver;
      if (b.type === 'vulkan') return 'Vulkan';
      if (b.type === 'cpu') return 'CPU';
      return b.type + (b.ver ? ' ' + b.ver : '');
    }
    const rec = cur.builds.find(b => b.key === cur.recommended_key);
    const curKey = selected[channel] || cur.recommended_key;
    const gpuBanner = gpuBannerHtml(gpu,
      cur.recommended_key ? `推荐 ${buildLabel(rec)}` : '',
      '请尝试选择CPU版本或 Vulkan 版「多数核显独显通用」');
    const preDesc = pre ? `llama.cpp ${pre.tag || ''}` : (preLoading ? '正在获取构建列表…' : '获取失败');
    const channelItems = [
      { value: 'stable', name: '稳定版', desc: `llama.cpp ${stable.channel.tag || ''}`,
        recommended: true, checked: channel !== 'pre' },
      { value: 'pre', name: '预发布版', desc: preDesc,
        disabled: !pre, checked: channel === 'pre' && !!pre },
    ];
    const headHint = pre ? '' : (preLoading ? '预发布版获取中…' : '预发布版获取失败');
    const retryRow = (!pre && !preLoading)
      ? `<div class="mirror-retry-row"><span>预发布版获取失败: ${esc(preErr)}</span>
           <button class="btn" id="llama-retry-pre">重试</button></div>`
      : '';
    wrap.innerHTML = `
      ${gpuBanner}
      ${mirrorSection({ title: '版本渠道', hint: headHint, name: 'llama-channel', items: channelItems })}
      ${retryRow}
      ${mirrorSection({
        title: '可用构建', name: 'llama-build',
        items: cur.builds.map(b => ({
          value: b.key, name: buildLabel(b), desc: `llama.cpp ${cur.tag || ''}`,
          recommended: b.key === cur.recommended_key, checked: b.key === curKey,
        })),
      })}`;
    bindMirrorRadios(wrap, radio => {
      if (radio.name === 'llama-channel' && radio.value !== channel) {
        channel = radio.value;
        renderBuildList();
      } else if (radio.name === 'llama-build') {
        selected[channel] = radio.value;
      }
    });
    const retryPre = box.querySelector('#llama-retry-pre');
    if (retryPre) retryPre.onclick = () => fetchPre(true);
  }

  function onOk() {
    const method = checkedMethod();
    if (method === 'manual') {
      cleanup();
      startLlamaInstall('manual', '');
      return;
    }
    const sel = box.querySelector('input[name="llama-build"]:checked');
    if (!sel) { toast('构建列表尚未就绪，请稍候或点击「重试」加载', 'dim'); return; }
    const proxy = method === 'proxy' ? proxyValue() : '';
    cleanup();
    startLlamaInstall(sel.value, proxy, channel);
  }

  renderShell();
  loadStable();
  fetchPre();
}

async function startLlamaInstall(cudaVer, proxy, channel) {
  await runInstallTask(
    () => apiCall('install_llama', cudaVer, proxy || '', channel || 'stable'),
    async r => {
      try { const st = await apiCall('get_llama_status'); if (st) syncLlamaState(st); } catch (e) {}
      if (r.manual) toast('（手动模式）: 已创建 llama.cpp 文件夹，请自行将对应的编译版本放入其中', 'ok');
      else toast('llama.cpp 安装完成', 'ok');
    });
}

async function removeLlama() {
  if (!await showConfirm('确定卸载 llama.cpp 吗？\n\n将删除程序目录下的 llama.cpp（含二进制与 cudart）。\n模型文件夹 models/ 不会被删除，可保留复用。')) return;
  const r = await apiCall('remove_llama');
  if (r && r.ok) {
    toast(r.message || '已卸载', 'ok');
    state.llamaEnabled = false;
    state.llamaRunning = false;
    state.llamaStarting = false;
    if (state.llamaIntegration) {
      state.llamaIntegration = false;
      state.pillMode = 'conn';
      showConnChecking();
      updateStartBtn();
      checkConnection();
    }
    state.settingsOpen.delete('llama-cfg');
    updateLlamaTabVisibility();
    if (typeof updateLlamaLogTab === 'function') updateLlamaLogTab(false);
  } else {
    toast('卸载失败: ' + ((r && r.error) || ''), 'err');
  }
  renderSettings();
}

/* ════════════════════════════════════════════════════════════
   llama.cpp
   ════════════════════════════════════════════════════════════ */
async function launchLlama() {
  switchTab('llama');
  const params = _collectLlamaParams();
  const model = params.model;
  const saved = await apiCall('set_llama_config', params);
  if (!saved || saved.ok === false) {
    toast('参数保存失败（' + ((saved && saved.error) || '未知原因') + '），本次仍按界面参数启动', 'err');
  }
  const startBtn = $('#btn-llama-toggle');
  if (startBtn) { startBtn.disabled = true; startBtn.textContent = '启动中…'; }
  toastBusy('正在启动本地推理服务…');
  state.llamaPendingLaunch = true;
  const heroBadge = document.querySelector('.llama-hero-title .exp-badge');
  if (heroBadge) { heroBadge.className = 'exp-badge warn'; heroBadge.innerHTML = icon('refresh') + ' 正在启动'; }
  const heroMeta = document.querySelector('.llama-hero-meta');
  if (heroMeta) heroMeta.textContent = '服务正在启动，模型加载中…';
  if (state.llamaIntegration) {
    updateLlamaPill({ running: false, starting: true, model: model });
    startLlamaPillPolling();
  }
  try {
    const r = await apiCall('launch_llama', model, params);
    if (r && r.ok) {
      toast('llama-server 已启动', 'ok', true);
      if (!state.llamaIntegration && !state.aiConnected) {
        checkConnection().then(ok => { if (ok) toast('模型加载完成，AI 服务已自动重连', 'ok'); });
      }
    } else if (r && r.cancelled) {
      toast('已停止启动', 'ok', true);
    } else {
      toast('启动失败: ' + ((r && r.error) || '').slice(0, 600), 'err', true);
    }
  } catch (e) {
    toast('启动失败: ' + ((e && e.message) || e), 'err', true);
  } finally {
    state.llamaPendingLaunch = false;
    stopLlamaPillPolling();
    try {
      const st = await apiCall('get_llama_status');
      if (st) syncLlamaState(st);
      if (st && st.ok !== false) {
        if (state.settings_tab === 'llama') renderLlamaTab(st);
        else if (state.settings_tab === 'config' || state.settings_tab === 'experimental') renderSettings();
      }
    } catch (e) {
      toast('刷新 llama 状态失败: ' + ((e && e.message) || e), 'err');
    }
  }
}

let _ensureLlamaInflight = null;
function ensureLlamaReady() {
  if (state.llamaRunning && !state.llamaStarting) return Promise.resolve(true);
  if (_ensureLlamaInflight) return _ensureLlamaInflight;
  _ensureLlamaInflight = (async () => {
    switchTab('llama');
    toastBusy('正在启动本地推理服务…');
    state.llamaPendingLaunch = true;
    updateLlamaPill({ running: false, starting: true, model: null });
    startLlamaPillPolling();
    updateStartBtn();
    try {
      const r = await apiCall('ensure_llama_running');
      let st = r ? await apiCall('get_llama_status') : null;
      if (st) syncLlamaState(st);
      if (r && r.ok && st && st.running && !st.starting) {
        toast('llama-server 已启动', 'ok', true);
        return true;
      }
      if (r && r.ok && st && st.starting) {
        st = await waitLlamaSettled();
        if (st) syncLlamaState(st);
        if (st && st.running && !st.starting) {
          toast('llama-server 已启动', 'ok', true);
          return true;
        }
      }
      toast('本地推理服务启动失败: ' + ((r && r.error) || (st && st.launch_failed) || '未知错误'), 'err', true);
      return false;
    } catch (e) {
      toast('本地推理服务启动失败: ' + ((e && e.message) || e), 'err', true);
      return false;
    } finally {
      state.llamaPendingLaunch = false;
      stopLlamaPillPolling();
      updateStartBtn();
    }
  })().finally(() => { _ensureLlamaInflight = null; });
  return _ensureLlamaInflight;
}

function waitLlamaSettled(timeoutMs) {
  const limit = timeoutMs || 95000;
  return new Promise(resolve => {
    let done = false;
    const finish = st => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      const i = _llamaSettledWaiters.indexOf(finish);
      if (i >= 0) _llamaSettledWaiters.splice(i, 1);
      resolve(st);
    };
    const timer = setTimeout(() => finish(null), limit);
    _llamaSettledWaiters.push(finish);
  });
}

async function stopLlama() {
  const r = await apiCall('stop_llama');
  toast(r && r.ok ? (r.message || '已停止') : '停止失败', r && r.ok ? 'ok' : 'err');
  try {
    const st = await apiCall('get_llama_status');
    if (st) syncLlamaState(st);
  } catch (e) {  }
  renderSettings();
}

async function upgradeLlama() {
  try {
    const st = await apiCall('get_llama_status');
    if (st) syncLlamaState(st);
  } catch (e) {  }
  if (state.llamaRunning || state.llamaStarting) {
    toastBusy('正在停止本地推理服务…');
    try {
      await apiCall('stop_llama');
      const st = await apiCall('get_llama_status');
      if (st) syncLlamaState(st);
    } catch (e) {
      toast('停止失败: ' + ((e && e.message) || e) + '，已取消升级', 'err', true);
      return;
    }
    if (state.llamaRunning || state.llamaStarting) {
      toast('服务未能停止，已取消升级', 'err', true);
      return;
    }
    toast('已停止本地推理服务', 'ok', true);
  }
  showLlamaCudaDialog();
}

/* ════════════════════════════════════════════════════════════
   本地推理页
   ════════════════════════════════════════════════════════════ */
async function renderLlamaTabWrapper() {
  const body = $('#modal-body');
  await renderTabWithLoading(body,
    async () => await apiCall('get_llama_status'),
    (llamaStatus) => renderLlamaTab(llamaStatus),
    () => renderSettings()
  );
}

function renderLlamaTab(llamaStatus, skipEdits) {
  const body = $('#modal-body');
  const edits = (!skipEdits && body.querySelector('.llama-wrap')) ? _collectLlamaParams() : null;
  const cfg = llamaStatus.config || {};
  const d = llamaStatus.defaults || {};
  const models = llamaStatus.models || [];
  const running = !!llamaStatus.running;
  const ready = !!llamaStatus.ready;

  const curModelData = _selectModelData(cfg, models);
  const modelSel = models.length ? `
    <div class="dd dd-block llama-model-dd" id="llama-model-dd">
      <button class="dd-btn">
        <span class="dd-label">${esc(curModelData ? curModelData.name + ' (' + curModelData.size_mb + ' MB)' : '')}</span>
        ${ddArrow()}
      </button>
      <div class="dd-panel">
        ${models.map(m => `<div class="dd-opt${m.path === curModelData.path ? ' active' : ''}" data-value="${esc(m.path)}">${esc(m.name)} (${esc(m.size_mb)} MB)</div>`).join('')}
      </div>
    </div>` : `
    <div class="dd dd-block llama-model-dd is-empty" id="llama-model-dd">
      <button class="dd-btn" type="button" data-tip="暂无 .gguf 模型：点「下载模型」在线搜索下载，或将模型文件放入模型文件夹后点「重新扫描」">
        <span class="dd-label">暂无 .gguf 模型</span>
        ${ddArrow()}
      </button>
      <div class="dd-panel">
        <div class="dd-opt disabled">模型文件夹中还没有 .gguf 模型：<br>点右侧「下载模型」从 hf-mirror.com 搜索下载，<br>或将模型文件放入模型文件夹后点「重新扫描」。</div>
      </div>
    </div>`;

  const mcfg = _modelCfg(llamaStatus.model_configs || {}, curModelData ? curModelData.path : '');
  const pv = (k, fb) => _cfgGet(mcfg, cfg, k, fb);

  const curMmprojs = (curModelData && curModelData.mmprojs) || [];
  const mmprojVal = pv('mmproj', '');
  const mmprojAuto = pv('mmproj_auto', true) !== false;
  const mmprojCpu = pv('no_mmproj_offload', d.no_mmproj_offload) === true;
  const mmprojSelVal = mmprojVal || (mmprojAuto ? (mmprojCpu ? '__auto_cpu__' : '__auto__') : '');

  state.llamaXargs = _xargsNormalize(pv('extra_args', d.extra_args || []));
  state.xargSelected = new Set();
  state.xargSelAnchor = null;

  const ctxMax = (curModelData && curModelData.ctx > 0) ? curModelData.ctx : 65536;
  const nglMax = (curModelData && curModelData.layers > 0) ? curModelData.layers : 999;
  const ctxInit = _clampInt(pv('ctx', d.ctx), 512, ctxMax, d.ctx);
  const nglInit = _nglSelectVal(pv('ngl', d.ngl), nglMax);
  const moeShow = !!(curModelData && curModelData.moe);
  const moeMax = moeShow ? Math.max(1, parseInt(curModelData.layers, 10) || 128) : 128;
  const moeInit = moeShow ? _clampInt(pv('n_cpu_moe', 0), 0, moeMax, 0) : 0;
  const moeCacheInit = _clampInt(pv('moe_cache_mib', 0), 0, 999999, 0);
  const hasModels = models.length > 0;
  const starting = !!llamaStatus.starting || !!state.llamaPendingLaunch;
  const portConflict = !running && !starting && ready && !!llamaStatus.port_conflict;
  const heroCls = running ? 'is-running'
    : starting ? 'is-starting'
    : portConflict ? 'is-error'
    : !ready ? 'is-warn'
    : '';
  const statusMeta = running
    ? `PID <code>${esc(String(llamaStatus.pid))}</code> · 端口 <code>${esc(String(llamaStatus.port || ''))}</code>`
    : starting ? '正在加载模型权重，请稍候…'
    : portConflict ? `端口 <code>${esc(String(llamaStatus.port_conflict))}</code> 已被占用，请更换端口后重试`
    : ready ? (hasModels ? '服务已就绪，点击右侧启动本地推理' : '请先点击下方按钮「下载模型」')
    : '请先到「扩展功能」页安装该模块';
  const conflictBadge = portConflict
    ? `<span class="exp-badge err" data-tip="端口 ${esc(String(llamaStatus.port_conflict))} 已被其他程序占用">端口冲突</span>`
    : '';
  const stateBadge = running
    ? '<span class="exp-badge ok">运行中</span>'
    : starting
      ? '<span class="exp-badge warn">正在启动</span>'
      : (ready
          ? `<span class="exp-badge dim">未运行</span>${conflictBadge}`
          : '<span class="exp-badge warn">未安装</span>');

  body.innerHTML = `
  <div class="llama-wrap">
    <!-- 运行状态 Hero 卡 -->
    <div class="llama-hero ${heroCls}">
      <div class="llama-hero-left">
        <div class="llama-hero-main">
          <div class="llama-hero-title">本地推理服务 ${stateBadge}</div>
          <div class="llama-hero-meta">${statusMeta}</div>
        </div>
      </div>
      <div class="llama-hero-actions">
        <button class="ws-btn" id="btn-llama-webui" data-tip="用默认浏览器打开 llama.cpp 自带聊天界面">聊天界面</button>
        <button class="ws-btn ${running || starting ? 'is-stop' : 'primary'}" id="btn-llama-toggle" ${!ready ? 'disabled' : ''} data-tip="${starting ? '模型加载中也可点击停止' : ''}">${running ? '停止服务' : (starting ? '停止启动' : '启动服务')}</button>
      </div>
    </div>

    <!-- 模型 + 性能参数 -->
    <div class="group">
      <div class="field">
        <label>模型文件 (.gguf)</label>
        <div class="ws-actions" style="justify-content:flex-start;gap:8px;margin-top:0">
          ${modelSel}
          <button class="ws-btn" id="btn-llama-rescan" data-tip="重新扫描模型文件夹">${icon('refresh')}</button>
          <button class="ws-btn${state.hfDownloading ? ' primary' : (ready && !hasModels ? ' is-guide' : '')}" id="btn-llama-download" data-tip="${state.hfDownloading ? '正在后台下载模型，点击查看进度' : '从 HF 镜像 / 魔搭搜索并下载模型到模型文件夹'}">${icon('download')} ${state.hfDownloading ? '下载中…' : '下载模型'}</button>
        </div>
      </div>
      <div class="llama-sliders" id="llama-sliders-wrap" style="margin-top:14px">
        <div class="slider-row">
          <div class="slider-head">
            <label data-tip="上下文窗口长度：越大可对话内容越多，显存/内存占用越高；上限为该模型的训练上下文">上下文窗口 <code>-c</code></label>
            <input type="number" class="sval" id="llama-ctx-val" value="${ctxInit}" min="512" max="${ctxMax}" step="256"/>
          </div>
          <input type="range" id="llama-ctx-range" min="512" max="${ctxMax}" step="256" value="${ctxInit}"/>
          <input type="hidden" id="llama-ctx" value="${ctxInit}"/>
        </div>
        <div class="slider-row">
          <div class="slider-head">
            <label data-tip="GPU 加载层数：显存不足时调小（如 20~40）">GPU 加载层数 <code>-ngl</code></label>
            <input type="number" class="sval" id="llama-ngl-val" value="${nglInit}" min="0" max="${nglMax}" step="1"/>
          </div>
          <input type="range" id="llama-ngl-range" min="0" max="${nglMax}" step="1" value="${nglInit}"/>
          <input type="hidden" id="llama-ngl" value="${nglInit}"/>
        </div>
        <div class="slider-row" id="llama-ot-row" style="display:${moeShow ? '' : 'none'}">
          <div class="slider-head">
            <label data-tip="MoE 模型专用：把前 N 个专家层权重留在 CPU 以节省显存（0 = 全部上 GPU）">MoE 专家 CPU 卸载 <code>--n-cpu-moe</code></label>
            <input type="number" class="sval" id="llama-moe-val" value="${moeInit}" min="0" max="${moeMax}" step="1"/>
          </div>
          <input type="range" id="llama-moe-range" min="0" max="${moeMax}" step="1" value="${moeInit}"/>
          <input type="hidden" id="llama-moe" value="${moeShow ? moeInit : ''}"/>
          <div class="slider-head" style="margin-top:6px">
            <label data-tip="专家缓存：为留在 CPU 的专家权重在显存开一块缓存，单位 MiB，建议 1024-4096；反复命中的专家直接 GPU 计算，减少传输瓶颈；0 = 关闭">专家缓存 <code>--moe-cache-mib</code></label>
            <input type="number" class="sval" id="llama-moe-cache" value="${moeShow ? moeCacheInit : 0}" min="0" step="64"/>
          </div>
        </div>
      </div>
      <div class="grid-3" style="margin-top:10px">
        <div class="field">
          <label data-tip="并发请求数 (parallel)：越大越吃显存">并发线程 <code>-np</code></label>
          <input type="number" id="llama-parallel" value="${pv('parallel', d.parallel)}"/>
        </div>
        <div class="field">
          <label data-tip="KV 缓存量化类型：大部分模型可设置为 q8_0降低显存占用且不损失质量">KV 量化 <code>--cache-type</code></label>
          <div class="dd dd-block" id="llama-kv">${_kvDdInner(_kvSelectVal(pv('kv_quant', d.kv_quant || '')))}</div>
        </div>
        <div class="field">
          <label data-tip="统一KV缓存：降低显存占用，大幅提高并发时显存利用率
连续批处理提速：加速批量预填充，但会失去前缀复用，影响两轮增强、多轮对话">缓存预设</label>
          <div class="dd dd-block" id="llama-kv-preset">${_kvPresetDdInner(_kvPresetSelectVal(pv('kv_preset', d.kv_preset || '')))}</div>
        </div>
      </div>
      <div class="llama-row" style="margin-top:14px">
        <div class="field">
          <label data-tip="思考深度仅对部分模型生效，批量处理建议关闭思考提高速度">思考控制 <code>--reasoning</code></label>
          <div class="dd dd-block" id="llama-reasoning-dd">${_reasoningDdInner(_reasoningSelectVal(pv('reasoning_mode', d.reasoning_mode || 'off')))}</div>
        </div>
        <div class="field">
          <label data-tip="实现多模态推理的核心配套文件">多模态投影器 <code>mmproj</code></label>
          <div class="dd dd-block" id="llama-mmproj">${_mmprojDdInner(mmprojSelVal, curMmprojs, mmprojVal)}</div>
        </div>
        <div class="field">
          <label data-tip="提高生成速度，与并发使用效果差，批量处理时建议关闭">多令牌预测 <code>MTP</code></label>
          <div class="dd dd-block" id="llama-spec">${_specDdHtml(curModelData, pv('spec_draft_n', d.spec_draft_n || ''))}</div>
        </div>
      </div>
    </div>

    <!-- 进阶参数（默认收起，内分三组） -->
    <button class="llama-adv-bar" id="llama-adv-toggle">
      <span>进阶参数</span>
      ${ddArrow('chev')}
    </button>
    <div id="llama-adv-panel" style="display:${state.settingsOpen.has('llama-adv') ? 'block' : 'none'};margin-top:12px">
      <div class="group">
        <div class="grid-3">
          <div class="field">
            <label data-tip="监听地址：127.0.0.1 仅本机可访问；0.0.0.0 允许局域网访问">监听地址 <code>--host</code></label>
            <input type="text" id="llama-host" value="${esc(pv('host', d.host))}"/>
          </div>
          <div class="field">
            <label>端口 <code>--port</code></label>
            <input type="number" id="llama-port" value="${pv('port', d.port)}"/>
          </div>
          <div class="field">
            <label data-tip="模型别名：显示在聊天界面标题，便于区分多模型；留空不传 -a">模型别名 <code>-a</code></label>
            <input type="text" id="llama-alias" value="${esc(pv('alias', d.alias || ''))}"/>
          </div>
        </div>
      </div>
      <div class="group" style="margin-top:12px">
        <div class="grid-3">
          <div class="field">
            <label data-tip="CPU 推理线程数，-1 = 自动（物理核心数）">推理线程数 <code>-t</code></label>
            <input type="number" id="llama-threads" value="${pv('threads', d.threads)}"/>
          </div>
          <div class="field">
            <label data-tip="批处理线程数：prompt 处理阶段使用的线程数，-1 = 同推理线程数">批处理线程数 <code>-tb</code></label>
            <input type="number" id="llama-tb" value="${pv('threads_batch', d.threads_batch)}"/>
          </div>
          <div class="field">
            <label data-tip="逻辑批大小：影响生成速度与显存占用">逻辑批大小 <code>-b</code></label>
            <input type="number" id="llama-batch" value="${pv('batch', d.batch)}"/>
          </div>
          <div class="field">
            <label data-tip="物理批大小：内部计算微批大小">物理批大小 <code>-ub</code></label>
            <input type="number" id="llama-ubatch" value="${pv('ubatch', d.ubatch)}"/>
          </div>
          <div class="field">
            <label data-tip="最大生成长度 (-1 = 无限)">最大生成长度 <code>-n</code></label>
            <input type="number" id="llama-npredict" value="${pv('npredict', d.npredict)}"/>
          </div>
          <div class="field">
            <label data-tip="请求超时秒数">请求超时秒 <code>--timeout</code></label>
            <input type="number" id="llama-timeout" value="${pv('timeout', d.timeout)}"/>
          </div>
          <div class="field">
            <label data-tip="用于切换模型文件的底层加载策略，从而直接控制推理任务的启动速度、内存占用峰值以及运行时是否会被交换到磁盘">加载模式 <code>--load-mode</code></label>
            <div class="dd dd-block" id="llama-loadmode">${_loadModeDdInner(_loadModeSelectVal(pv('load_mode', d.load_mode)))}</div>
          </div>
          <div class="field">
            <label data-tip="决定单张图片最低使用token数，更高数值可提高识图精度">视觉预算下限 <code>--image-min-tokens</code></label>
            <div class="dd dd-block" id="llama-image-min">${_imgTokensDdInner(_imgTokensSelectVal(pv('image_min_tokens', d.image_min_tokens)))}</div>
          </div>
          <div class="field">
            <label data-tip="决定单张图片最高使用token数，建议设置低于物理批-ub的数值避免部分模型崩溃">视觉预算上限 <code>--image-max-tokens</code></label>
            <div class="dd dd-block" id="llama-image-max">${_imgTokensDdInner(_imgTokensSelectVal(pv('image_max_tokens', d.image_max_tokens)))}</div>
          </div>
        </div>
      </div>
      <div class="group" style="margin-top:12px">
        <div class="field" style="margin-top:0">
          <label data-tip="追加更多启动参数，值含空格需添加引号">额外启动参数</label>
          <div class="xarg-quick">
            <input type="text" id="llama-extra" placeholder="Enter 添加，添加后可点击选中，Ctrl/Shift 多选，右键编辑或删除"/>
            <button class="ws-btn" id="btn-xarg-add">添加</button>
          </div>
          <div class="xarg-list" id="llama-xargs-list" style="display:none"></div>
        </div>
      </div>
    </div>
  </div>
  `;
  _bindLlamaTabEvents(llamaStatus);
  _restoreLlamaEdits(edits, llamaStatus);
}

function _restoreLlamaEdits(e, llamaStatus) {
  if (!e || !e.model) return;
  const cur = ((llamaStatus && llamaStatus.models) || []).find(m => _samePath(m.path, e.model)) || null;
  const modelDD = $('#llama-model-dd');
  if (e.model && modelDD) {
    setDropdownValue(modelDD, e.model);
    _applyModelLimits(cur);
    _renderMmprojDd(e.mmproj_auto ? (e.no_mmproj_offload ? '__auto_cpu__' : '__auto__') : (e.mmproj || ''),
                    (cur && cur.mmprojs) || [], e.mmproj);
    _renderSpecDd(cur, e.spec_draft_n);
  }
  const set = (id, v) => { const el = $(id); if (el && v != null) el.value = v; };
  set('#llama-host', e.host); set('#llama-port', e.port); set('#llama-alias', e.alias);
  set('#llama-threads', e.threads); set('#llama-tb', e.threads_batch);
  set('#llama-batch', e.batch); set('#llama-ubatch', e.ubatch);
  set('#llama-parallel', e.parallel); set('#llama-npredict', e.npredict); set('#llama-timeout', e.timeout);
  _setSliderVal('#llama-ctx-range', '#llama-ctx', '#llama-ctx-val', parseInt(e.ctx, 10));
  _setSliderVal('#llama-ngl-range', '#llama-ngl', '#llama-ngl-val', parseInt(e.ngl, 10));
  if (cur && cur.moe) {
    _setSliderVal('#llama-moe-range', '#llama-moe', '#llama-moe-val', parseInt(e.n_cpu_moe, 10) || 0);
    set('#llama-moe-cache', parseInt(e.moe_cache_mib, 10) || 0);
  }
  const dd = (id, v) => { const el = $(id); if (el && v != null) setDropdownValue(el, v); };
  dd('#llama-kv', e.kv_quant); dd('#llama-kv-preset', e.kv_preset);
  dd('#llama-reasoning-dd', e.reasoning_mode); dd('#llama-spec', e.spec_draft_n);
  dd('#llama-loadmode', e.load_mode);
  dd('#llama-image-min', e.image_min_tokens); dd('#llama-image-max', e.image_max_tokens);
  state.llamaXargs = e.extra_args || [];
  renderLlamaXargsList();
  _syncImgTokenLimits();
}

function _clampInt(v, min, max, fallback) {
  const n = parseInt(v, 10);
  return Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : fallback;
}

function _nglSelectVal(v, maxN) {
  return String(v).trim().toLowerCase() === 'all' ? maxN : _clampInt(v, 0, maxN, maxN);
}

function _setValDisplay(el, v) {
  if (!el) return;
  if (el.tagName === 'INPUT') el.value = v; else el.textContent = v;
}

function _wireSlider(rangeId, hiddenId, valId, onApply) {
  const range = $(rangeId), hidden = $(hiddenId), val = $(valId);
  if (!range || !hidden || !val) return;
  const apply = (notify) => {
    hidden.value = range.value;
    _setValDisplay(val, range.value);
    if (notify && onApply) onApply();
  };
  range.addEventListener('input', () => apply(true));
  val.addEventListener('change', () => {
    const min = parseInt(range.min, 10) || 0;
    const max = parseInt(range.max, 10) || 0;
    const step = parseInt(range.step, 10) || 1;
    let v = parseInt(val.value, 10);
    if (!Number.isFinite(v)) v = parseInt(hidden.value, 10) || min;
    v = Math.min(max, Math.max(min, v));
    v = Math.round((v - min) / step) * step + min;
    range.value = v;
    hidden.value = v;
    _setValDisplay(val, v);
    if (onApply) onApply();
  });
  apply(false);
}

function _setSliderVal(rangeId, hiddenId, valId, v) {
  const range = $(rangeId), hidden = $(hiddenId), val = $(valId);
  if (!range || typeof v !== 'number' || !Number.isFinite(v)) return false;
  const min = parseInt(range.min, 10) || 0;
  const max = parseInt(range.max, 10) || 0;
  v = Math.min(max, Math.max(min, v));
  range.value = v;
  if (hidden) hidden.value = v;
  _setValDisplay(val, v);
  return true;
}

function _setSliderMax(rangeId, hiddenId, valId, max) {
  const range = $(rangeId);
  if (!range || typeof max !== 'number' || !Number.isFinite(max) || max <= 0) return false;
  range.max = max;
  const valEl = $(valId);
  if (valEl && 'max' in valEl) valEl.max = max;
  const hidden = $(hiddenId);
  const cur = parseInt(hidden ? hidden.value : '0', 10);
  if (Number.isFinite(cur) && cur > max) {
    _setSliderVal(rangeId, hiddenId, valId, max);
  }
  return true;
}

function _xargTokenize(s) {
  const parts = [];
  let cur = '', inQ = false;
  for (const ch of s) {
    if (ch === '"') inQ = !inQ;
    else if (/\s/.test(ch) && !inQ) {
      if (cur) { parts.push(cur); cur = ''; }
    } else cur += ch;
  }
  if (cur) parts.push(cur);
  return parts;
}
function _xargsNormalize(v) {
  if (Array.isArray(v)) {
    return v
      .map(x => Array.isArray(x) ? x.map(y => String(y).trim()).filter(Boolean) : [String(x).trim()].filter(Boolean))
      .filter(g => g.length);
  }
  return [_xargTokenize(String(v || ''))].filter(g => g.length);
}
function _selectXarg(idx, e) {
  state.xargSelAnchor = pickSelection(state.xargSelected, state.xargSelAnchor, idx, e);
  $$('#llama-xargs-list .xarg-item').forEach(el => {
    el.classList.toggle('selected', state.xargSelected.has(Number(el.dataset.i)));
  });
}
function _showXargMenu(e, idx) {
  e.preventDefault();
  e.stopPropagation();
  const m = $('#ctxmenu');
  const delN = (state.xargSelected.has(idx) && state.xargSelected.size > 1) ? state.xargSelected.size : 0;
  const items = [
    { label: '编辑', fn: () => _editXarg(idx) },
    { label: delN ? `删除选中 (${delN})` : '删除', fn: () => _deleteXargAt(idx) },
  ];
  m.innerHTML = items.map((it, i) => `<button data-i="${i}">${it.label}</button>`).join('<hr>');
  m.querySelectorAll('button').forEach((b, i) => { b.onclick = () => { items[i].fn(); hideContextMenu(); }; });
  positionCtxMenu(m, e);
}
function _editXarg(idx) {
  const bg = document.createElement('div');
  bg.className = 'tm-editor-bg';
  bg.innerHTML = `
    <div class="tm-editor">
      <h3>编辑启动参数</h3>
      <div class="field"><label class="hint-label">值含空格需用引号包裹</label><input type="text" id="xarg-ed-input" value="${esc(state.llamaXargs[idx].map(t => /\s/.test(t) ? '"' + t + '"' : t).join(' '))}"/></div>
      <div class="tm-editor-foot">
        <button class="btn" id="xarg-ed-cancel">取消</button>
        <button class="btn primary" id="xarg-ed-save">确定</button>
      </div>
    </div>`;
  overlayHost().appendChild(bg);
  const input = $('#xarg-ed-input'); input.focus(); input.select();
  $('#xarg-ed-cancel').onclick = () => bg.remove();
  bg.addEventListener('keydown', e => { if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); bg.remove(); } });
  input.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); save(); }
  });
  $('#xarg-ed-save').onclick = save;
  function save() {
    const v = input.value.trim();
    if (!v) { input.focus(); return; }
    const group = _xargTokenize(v);
    if (!group.length) return;
    state.llamaXargs[idx] = group;
    bg.remove();
    renderLlamaXargsList();
    scheduleLlamaSave(true);
  }
}
async function _deleteXargAt(idx) {
  if (state.xargSelected.has(idx) && state.xargSelected.size > 1) {
    if (!await showConfirm(`确定删除选中的 ${state.xargSelected.size} 组参数？`, { okText: '删除' })) return;
    [...state.xargSelected].sort((a, b) => b - a).forEach(i => state.llamaXargs.splice(i, 1));
  } else {
    state.llamaXargs.splice(idx, 1);
  }
  state.xargSelected = new Set(); state.xargSelAnchor = null;
  renderLlamaXargsList();
  scheduleLlamaSave(true);
}
function renderLlamaXargsList() {
  const list = $('#llama-xargs-list');
  if (!list) return;
  if (!state.llamaXargs.length) { list.style.display = 'none'; list.replaceChildren(); return; }
  list.style.display = 'flex';
  list.innerHTML = state.llamaXargs.map((g, i) =>
    `<div class="xarg-item${state.xargSelected.has(i) ? ' selected' : ''}" data-i="${i}">` +
    g.map((x, j) => `<code class="${j > 0 ? 'xarg-val' : ''}">${esc(x)}</code>`).join('') +
    `</div>`).join('');
  list.querySelectorAll('.xarg-item').forEach(el => {
    const i = Number(el.dataset.i);
    el.addEventListener('click', e => _selectXarg(i, e));
    el.addEventListener('contextmenu', e => _showXargMenu(e, i));
  });
}
function addLlamaXarg() {
  const inp = $('#llama-extra');
  if (!inp) return;
  const v = inp.value.trim();
  if (!v) { inp.focus(); return; }
  const group = _xargTokenize(v);
  if (!group.length) { inp.focus(); return; }
  state.llamaXargs.push(group);
  inp.value = ''; inp.focus();
  renderLlamaXargsList();
  scheduleLlamaSave(true);
  const list = $('#llama-xargs-list');
  if (list && list.lastElementChild) {
    list.scrollTop = list.scrollHeight;
    list.scrollIntoView({ block: 'end', behavior: 'smooth' });
  }
}

const _EMPTY_OK_KEYS = new Set(['kv_quant', 'load_mode', 'mmproj',
                                'image_min_tokens', 'image_max_tokens', 'spec_draft_n']);
function _cfgGet(mcfg, cfg, k, fb) {
  const ok = v => v !== undefined && v !== null && (_EMPTY_OK_KEYS.has(k) || v !== '');
  const v = ok(mcfg[k]) ? mcfg[k] : cfg[k];
  return ok(v) ? v : fb;
}

function _samePath(a, b) {
  const norm = p => String(p || '').replace(/\//g, '\\').toLowerCase();
  return norm(a) === norm(b);
}

function _modelCfg(mcfgs, path) {
  if (!mcfgs) return {};
  if (mcfgs[path]) return mcfgs[path];
  const key = Object.keys(mcfgs).find(k => _samePath(k, path));
  return (key && mcfgs[key]) || {};
}

function _selectModelData(cfg, models) {
  return models.find(m => _samePath(m.path, cfg.model))
    || models.find(m => _samePath(m.path, cfg.last_model))
    || models[0] || null;
}

function _applyModelLimits(model) {
  if (!model) return false;
  const ctxMax = (model.ctx > 0) ? model.ctx : 65536;
  const nglMax = (model.layers > 0) ? model.layers : 999;
  let changed = _setSliderMax('#llama-ctx-range', '#llama-ctx', '#llama-ctx-val', ctxMax);
  changed = _setSliderMax('#llama-ngl-range', '#llama-ngl', '#llama-ngl-val', nglMax) || changed;
  const row = $('#llama-ot-row');
  if (row) {
    const isMoe = !!model.moe;
    if (isMoe) {
      _setSliderMax('#llama-moe-range', '#llama-moe', '#llama-moe-val',
                    Math.max(1, parseInt(model.layers, 10) || 128));
    } else {
      const r = $('#llama-moe-range'), h = $('#llama-moe'), v = $('#llama-moe-val');
      if (r) r.value = 0;
      if (h) h.value = '';
      _setValDisplay(v, '0');
    }
    row.style.display = isMoe ? '' : 'none';
    changed = true;
  }
  return changed;
}

function _applyModelParams(path, cfg, mcfgs, defaults) {
  const d = defaults || {};
  const mcfg = _modelCfg(mcfgs, path);
  const pv = (k, fb) => _cfgGet(mcfg, cfg, k, fb);
  const setVal = (id, v) => {
    const el = $(id);
    if (el && v !== undefined && v !== null) el.value = v;
  };
  setVal('#llama-host', pv('host', d.host));
  setVal('#llama-port', pv('port', d.port));
  setVal('#llama-threads', pv('threads', d.threads));
  setVal('#llama-batch', pv('batch', d.batch));
  setVal('#llama-tb', pv('threads_batch', d.threads_batch));
  setVal('#llama-ubatch', pv('ubatch', d.ubatch));
  setVal('#llama-parallel', pv('parallel', d.parallel));
  setVal('#llama-npredict', pv('npredict', d.npredict));
  setVal('#llama-timeout', pv('timeout', d.timeout));
  setVal('#llama-alias', pv('alias', d.alias || ''));
  state.llamaXargs = _xargsNormalize(pv('extra_args', d.extra_args || []));
  state.xargSelected = new Set();
  state.xargSelAnchor = null;
  renderLlamaXargsList();
  const kvDD = $('#llama-kv');
  if (kvDD) setDropdownValue(kvDD, _kvSelectVal(pv('kv_quant', d.kv_quant || '')));
  const lmDD = $('#llama-loadmode');
  if (lmDD) setDropdownValue(lmDD, _loadModeSelectVal(pv('load_mode', d.load_mode)));
  const imgMinDD = $('#llama-image-min');
  const imgMaxDD = $('#llama-image-max');
  if (imgMinDD) setDropdownValue(imgMinDD, _imgTokensSelectVal(pv('image_min_tokens', d.image_min_tokens)));
  if (imgMaxDD) setDropdownValue(imgMaxDD, _imgTokensSelectVal(pv('image_max_tokens', d.image_max_tokens)));
  _syncImgTokenLimits();
  const reasonDD = $('#llama-reasoning-dd');
  if (reasonDD) setDropdownValue(reasonDD, _reasoningSelectVal(pv('reasoning_mode', d.reasoning_mode || 'off')));
  const specDD = $('#llama-spec');
  if (specDD) setDropdownValue(specDD, _specSelectVal(pv('spec_draft_n', d.spec_draft_n || '')));
  const presetDD = $('#llama-kv-preset');
  if (presetDD) setDropdownValue(presetDD, _kvPresetSelectVal(pv('kv_preset', d.kv_preset || '')));
  const moeRow = $('#llama-ot-row');
  if (moeRow && moeRow.style.display !== 'none') {
    _setSliderVal('#llama-moe-range', '#llama-moe', '#llama-moe-val', _clampInt(pv('n_cpu_moe', 0), 0, 99999, 0));
    setVal('#llama-moe-cache', _clampInt(pv('moe_cache_mib', 0), 0, 999999, 0));
  }
  _setSliderVal('#llama-ctx-range', '#llama-ctx', '#llama-ctx-val', _clampInt(pv('ctx', d.ctx), 512, 999999, d.ctx));
  _setSliderVal('#llama-ngl-range', '#llama-ngl', '#llama-ngl-val', _nglSelectVal(pv('ngl', d.ngl), 99999));
}

function buildDdInner(opts, selVal) {
  const cur = opts.find(([v]) => v === selVal) || opts[0];
  return `<button class="dd-btn" type="button">
      <span class="dd-label">${esc(cur[1])}</span>${ddArrow()}
    </button>
    <div class="dd-panel">
      ${opts.map(([v, t]) => `<div class="dd-opt${v === cur[0] ? ' active' : ''}" data-value="${esc(v)}">${esc(t)}</div>`).join('')}
    </div>`;
}

const KV_TYPES = ['f32', 'f16', 'bf16', 'f8_e4m3', 'q8_0', 'q4_0', 'q4_1', 'iq4_nl', 'q5_0', 'q5_1'];
function _kvSelectVal(v) {
  const s = String(v || '').trim().toLowerCase();
  return (s === '' || KV_TYPES.includes(s)) ? s : '';
}
const KV_OPT_LABELS = [['', '不启用'], ['f32', 'F32'], ['f16', 'F16'], ['bf16', 'BF16'], ['f8_e4m3', 'F8_E4M3'], ['q8_0', 'Q8_0'], ['q4_0', 'Q4_0'], ['q4_1', 'Q4_1'], ['iq4_nl', 'Q4_NL'], ['q5_0', 'Q5_0'], ['q5_1', 'Q5_1']];
const _kvDdInner = sel => buildDdInner(KV_OPT_LABELS, sel);

const KV_PRESET_OPT_LABELS = [['kv_unified', '统一KV缓存--kv-unified'], ['no_kv_unified', '关闭统一KV缓存--no-kv-unified'], ['disable_reuse', '连续批处理提速']];
function _kvPresetSelectVal(v) {
  const s = String(v || '').trim();
  return KV_PRESET_OPT_LABELS.some(([val]) => val === s) ? s : 'kv_unified';
}
const _kvPresetDdInner = sel => buildDdInner(KV_PRESET_OPT_LABELS, sel);

const LOAD_MODES = ['none', 'mmap', 'mmap+mlock', 'mlock', 'dio'];
function _loadModeSelectVal(v) {
  const s = String(v || '').trim().toLowerCase();
  return (s === '' || LOAD_MODES.includes(s)) ? s : 'none';
}
const LOAD_MODE_OPT_LABELS = [['', '自动'], ['none', 'none'], ['mmap', 'mmap'], ['mmap+mlock', 'mmap+mlock'], ['mlock', 'mlock'], ['dio', 'dio']];
const _loadModeDdInner = sel => buildDdInner(LOAD_MODE_OPT_LABELS, sel);

const REASONING_OPT_LABELS = [['on', '启用思考'], ['off', '关闭思考'], ['auto', '自动'],
                              ['minimal', '思考深度 Minimal'], ['low', '思考深度 Low'],
                              ['medium', '思考深度 Medium'], ['high', '思考深度 High'],
                              ['xhigh', '思考深度 Xhigh'], ['max', '思考深度 Max']];
function _reasoningSelectVal(v) {
  const s = String(v || '').trim().toLowerCase();
  return REASONING_OPT_LABELS.some(([val]) => val === s) ? s : 'off';
}
const _reasoningDdInner = sel => buildDdInner(REASONING_OPT_LABELS, sel);

const SPEC_DRAFT_OPTS = [['', '不启用'], ['1', '[启用]草稿令牌数 1'], ['2', '[启用]草稿令牌数 2'],
                         ['3', '[启用]草稿令牌数 3'], ['4', '[启用]草稿令牌数 4'], ['5', '[启用]草稿令牌数 5']];
function _specSelectVal(v) {
  const s = String(v || '').trim();
  return SPEC_DRAFT_OPTS.some(([val]) => val === s) ? s : '';
}
const _specDdInner = sel => buildDdInner(SPEC_DRAFT_OPTS, sel);
const _mtpAvail = m => !!(m && (m.nextn > 0 || m.mtp_draft));

function _specDdHtml(m, sel) {
  return _mtpAvail(m)
    ? _specDdInner(_specSelectVal(sel))
    : buildDdInner([['', '不启用（模型无 MTP）']], '');
}

function _renderSpecDd(m, sel) {
  const dd = $('#llama-spec');
  if (!dd) return;
  const fresh = dd.cloneNode(false);
  fresh.innerHTML = _specDdHtml(m, sel);
  dd.replaceWith(fresh);
  initDropdown(fresh, () => scheduleLlamaSave(true));
}

const IMG_TOKEN_STR = ['96', '192', '256', '384', '512', '960'];
const _IMG_TOKEN_OPTS = [['', '自动']].concat(IMG_TOKEN_STR.map(t => [t, t]));
function _imgTokensSelectVal(v) {
  const s = String(v || '').trim();
  return (s === '' || IMG_TOKEN_STR.includes(s)) ? s : '';
}
const _imgTokensDdInner = sel => buildDdInner(_IMG_TOKEN_OPTS, sel);
function _syncImgTokenLimits() {
  const minDD = $('#llama-image-min');
  const maxDD = $('#llama-image-max');
  if (!minDD || !maxDD) return;
  const maxV = getDropdownValue(maxDD);
  const maxN = maxV ? parseInt(maxV, 10) : 0;
  IMG_TOKEN_STR.forEach(t => {
    setDropdownDisabled(minDD, t, !!maxN && parseInt(t, 10) > maxN);
  });
  const minV = getDropdownValue(minDD);
  if (maxN && minV && parseInt(minV, 10) > maxN) setDropdownValue(minDD, maxV);
}

function _mmprojDdInner(selVal, list, extraVal) {
  const baseName = p => String(p).split(/[\\/]/).pop();
  const opts = [['__auto__', '自动检测'], ['__auto_cpu__', '自动检测并使用CPU计算'], ['', '不使用']]
    .concat(list.map(p => [p, baseName(p)]));
  if (extraVal && !list.includes(extraVal)) opts.push([extraVal, '当前值: ' + baseName(extraVal)]);
  return buildDdInner(opts, selVal);
}
function _renderMmprojDd(selVal, list, extraVal) {
  const dd = $('#llama-mmproj');
  if (!dd) return;
  const fresh = dd.cloneNode(false);
  fresh.innerHTML = _mmprojDdInner(selVal, list, extraVal);
  dd.replaceWith(fresh);
  initDropdown(fresh, () => scheduleLlamaSave(true));
}

function _collectLlamaParams(extra) {
  const sel = $('#llama-model-dd');
  const mmprojEl = $('#llama-mmproj');
  const mmprojSel = mmprojEl ? getDropdownValue(mmprojEl) : '__auto__';
  const kvEl = $('#llama-kv');
  const kvSel = kvEl ? getDropdownValue(kvEl) : '';
  const kvPresetEl = $('#llama-kv-preset');
  const kvPresetSel = kvPresetEl ? getDropdownValue(kvPresetEl) : '';
  const base = {
    model: sel ? getDropdownValue(sel) : '',
    host: $('#llama-host').value,
    port: $('#llama-port').value,
    threads: $('#llama-threads').value,
    threads_batch: $('#llama-tb').value,
    ngl: $('#llama-ngl').value,
    ctx: $('#llama-ctx').value,
    batch: $('#llama-batch').value,
    ubatch: $('#llama-ubatch').value,
    parallel: $('#llama-parallel').value,
    npredict: $('#llama-npredict').value,
    timeout: $('#llama-timeout').value,
    kv_quant: kvSel,
    load_mode: $('#llama-loadmode') ? getDropdownValue($('#llama-loadmode')) : '',
    image_min_tokens: $('#llama-image-min') ? getDropdownValue($('#llama-image-min')) : '',
    image_max_tokens: $('#llama-image-max') ? getDropdownValue($('#llama-image-max')) : '',
    mmproj: (mmprojSel === '__auto__' || mmprojSel === '__auto_cpu__') ? '' : mmprojSel,
    mmproj_auto: mmprojSel === '__auto__' || mmprojSel === '__auto_cpu__',
    no_mmproj_offload: mmprojSel === '__auto_cpu__',
    spec_draft_n: $('#llama-spec') ? getDropdownValue($('#llama-spec')) : '',
    reasoning_mode: $('#llama-reasoning-dd') ? getDropdownValue($('#llama-reasoning-dd')) : 'off',
    kv_preset: kvPresetSel,
    extra_args: state.llamaXargs,
    alias: $('#llama-alias').value.trim(),
    n_cpu_moe: $('#llama-moe').value,
    moe_cache_mib: $('#llama-moe-cache') ? $('#llama-moe-cache').value : 0,
  };
  return Object.assign(base, extra || {});
}

async function rescanLlamaModels(toastMsg, presetInfo) {
  try {
    const r = await apiCall('scan_llama_models');
    if (r && r.ok) {
      let appliedPreset = false;
      if (presetInfo && presetInfo.preset && Array.isArray(r.models)) {
        const suffix = `${presetInfo.repo}/${presetInfo.files[0]}`.toLowerCase();
        const matched = r.models.find(m =>
          String(m.path || '').replace(/\\/g, '/').toLowerCase().endsWith('/' + suffix));
        if (matched) {
          await apiCall('set_llama_config', { model: matched.path, ...presetInfo.preset });
          appliedPreset = true;
        }
      }
      if (toastMsg) toast(toastMsg, 'ok');
      if (state.settings_tab !== 'llama') return;
      const st = await apiCall('get_llama_status');
      if (st && st.ok !== false) {
        renderLlamaTab(st, appliedPreset);
        return;
      }
    } else if (r && !r.ok) {
      toast('扫描失败: ' + (r.error || ''), 'err');
    }
  } catch (e) { toast('扫描失败', 'err'); }
  if (state.settings_tab === 'llama') renderSettings();
}

function _bindLlamaTabEvents(llamaStatus) {
  const cfg = llamaStatus.config || {};
  const defaults = llamaStatus.defaults || {};
  const toggleBtn = $('#btn-llama-toggle');
  if (toggleBtn) toggleBtn.addEventListener('click', () => {
    if (state.llamaRunning || state.llamaStarting) stopLlama();
    else if (!state.llamaRunning && !state.llamaStarting) launchLlama();
  });

  const webuiBtn = $('#btn-llama-webui');
  if (webuiBtn) webuiBtn.addEventListener('click', async () => {
    if (!state.llamaRunning) {
      toast(state.llamaStarting ? '服务正在启动中，请稍候…' : '请先启动本地推理服务');
      return;
    }
    const r = await apiCall('open_llama_webui');
    if (r && r.ok) toast('已在默认浏览器打开聊天界面', 'ok');
    else toast((r && r.error) || '打开失败', 'err');
  });

  const rescanBtn = $('#btn-llama-rescan');
  if (rescanBtn) rescanBtn.addEventListener('click', () => rescanLlamaModels('已重新扫描模型'));

  const dlBtn = $('#btn-llama-download');
  if (dlBtn) dlBtn.addEventListener('click', () => openHfDownloadDialog());

  _wireSlider('#llama-ctx-range', '#llama-ctx', '#llama-ctx-val', () => scheduleLlamaSave());
  _wireSlider('#llama-ngl-range', '#llama-ngl', '#llama-ngl-val', () => scheduleLlamaSave());
  _wireSlider('#llama-moe-range', '#llama-moe', '#llama-moe-val', () => scheduleLlamaSave());

  _applyModelLimits(_selectModelData(cfg, llamaStatus.models || []));

  const modelDD = $('#llama-model-dd');
  if (modelDD) {
    initDropdown(modelDD, (path) => {
      const m = (llamaStatus.models || []).find(x => x.path === path);
      const mcfg = _modelCfg(llamaStatus.model_configs || {}, path || '');
      const pvV = (k, fb) => _cfgGet(mcfg, cfg, k, fb);
      if ($('#llama-mmproj')) {
        const list = (m && m.mmprojs) || [];
        const mVal = pvV('mmproj', '');
        const mAuto = pvV('mmproj_auto', true) !== false;
        const mCpu = pvV('no_mmproj_offload', false) === true;
        const selVal = mVal || (mAuto ? (mCpu ? '__auto_cpu__' : '__auto__') : '');
        _renderMmprojDd(selVal, list, mVal);
        if (list.length) toast(`已切换模型，检测到 ${list.length} 个投影文件`, 'info');
      }
      _renderSpecDd(m, pvV('spec_draft_n', defaults.spec_draft_n || ''));
      _applyModelLimits(m || null);
      _applyModelParams(path, cfg, llamaStatus.model_configs || {}, defaults);
      scheduleLlamaSave(true);
    });
  }

  ['#llama-host', '#llama-port', '#llama-threads', '#llama-tb', '#llama-batch',
   '#llama-ubatch', '#llama-parallel', '#llama-npredict', '#llama-timeout', '#llama-alias',
   '#llama-moe-cache'].forEach(sel => {
    const el = $(sel);
    if (el) el.addEventListener('input', () => scheduleLlamaSave());
  });

  const mmprojDD = $('#llama-mmproj');
  if (mmprojDD) initDropdown(mmprojDD, () => scheduleLlamaSave(true));
  const kvDD = $('#llama-kv');
  if (kvDD) initDropdown(kvDD, () => scheduleLlamaSave(true));
  const lmDD = $('#llama-loadmode');
  if (lmDD) initDropdown(lmDD, () => scheduleLlamaSave(true));
  const reasonDD = $('#llama-reasoning-dd');
  if (reasonDD) initDropdown(reasonDD, () => scheduleLlamaSave(true));
  const specDD = $('#llama-spec');
  if (specDD) initDropdown(specDD, () => scheduleLlamaSave(true));
  const presetDD = $('#llama-kv-preset');
  if (presetDD) initDropdown(presetDD, () => scheduleLlamaSave(true));
  const imgMinDD = $('#llama-image-min');
  const imgMaxDD = $('#llama-image-max');
  if (imgMinDD) initDropdown(imgMinDD, () => { _syncImgTokenLimits(); scheduleLlamaSave(true); });
  if (imgMaxDD) initDropdown(imgMaxDD, () => { _syncImgTokenLimits(); scheduleLlamaSave(true); });
  _syncImgTokenLimits();

  const advToggle = $('#llama-adv-toggle');
  const advPanel = $('#llama-adv-panel');
  if (advToggle && advPanel) {
    if (state.settingsOpen.has('llama-adv')) advToggle.classList.add('open');
    advToggle.addEventListener('click', () => {
      const open = advPanel.style.display !== 'none';
      advPanel.style.display = open ? 'none' : '';
      advToggle.classList.toggle('open', !open);
      if (open) state.settingsOpen.delete('llama-adv');
      else state.settingsOpen.add('llama-adv');
    });
  }

  const xargInput = $('#llama-extra');
  const xargAddBtn = $('#btn-xarg-add');
  if (xargInput) xargInput.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); addLlamaXarg(); }
  });
  if (xargAddBtn) xargAddBtn.addEventListener('click', addLlamaXarg);
  renderLlamaXargsList();
}



document.addEventListener('click', (e) => {
  if (e.target.closest('#miniProgBox') && state.hfDownloading) {
    if (state.dlKind === 'transcribe') openTranscribeModelDialog();
    else openHfDownloadDialog();
  }
});

$('#modelDialog').addEventListener('click', e => {
  if (e.target.closest('#hfDlgClose')) {
    if (_hfDlApi.dl.active) _hfDlApi.close(true); else _hfDlApi.close();
  }
});
$('#modelDialog').addEventListener('cancel', () => {
  if ($('#modelDialog').classList.contains('wm-dialog')) {
    if (_wMgr.dlApi.dl.active) {
      _wMgr.dlApi.close(true);
      _wMgr.data = null;
    } else {
      _wMgr.dlApi.close();
    }
  } else if ($('#modelDialog').classList.contains('hf-dialog')) {
    if (_hfDlApi.dl.active) _hfDlApi.close(true); else _hfDlApi.close();
    _hfData = null;
  }
});

$('#modal-body').addEventListener('scroll', () => {
  $('#modal-body').classList.toggle('scrolled-past-hero', $('#modal-body').scrollTop > 10);
}, { passive: true });

function _renderRagVecSection(rvStatus) {
  const enabled = !!state.ragVecEnabled;
  const st = rvStatus || {};
  const cfg = st.cfg || {};
  const variant = st.variant || '';
  const flavor = st.ort_flavor || '';
  const variantNames = { gpu: 'GPU · FP32', cpu: 'CPU · int8' };
  let deviceNote;
  if (!st.venv_exists) {
    deviceNote = '模型 EmbeddingGemma-300m（ONNX）：点击「安装」选择运行设备（GPU / CPU），依赖与对应模型文件一并装好。';
  } else if (!variant) {
    deviceNote = '模型文件缺失：重新运行「安装」即可补齐（已装的依赖与 venv 会复用）。';
  } else if (flavor && flavor !== variant) {
    deviceNote = `模型变体（${variantNames[variant] || variant}）与已装的 onnxruntime 包（${flavor === 'gpu' ? 'GPU' : 'CPU'} 版）不一致：运行时会自动用另一变体兜底，建议卸载后重装依赖。`;
  } else {
    deviceNote = '';  // 正常状态不占面板：设备已展示在卡片徽标上
  }
  const stopBtn = st.dir_exists
    ? `<button class="ws-btn" id="btn-ragvec-stop" ${st.worker_running ? 'data-tip="停止嵌入后台进程，释放显存/内存；下次向量检索自动重启"' : 'disabled'}>释放资源</button>`
    : '';
  const deviceBadge = st.ready
    ? `<span class="exp-badge ok">${icon('check')} ${variantNames[variant] || variant}</span>`
    : _statusBadge(st);
  return `
    <div class="exp-card ${!enabled ? 'is-disabled' : ''}">
      <div class="exp-card-head">
        <label class="switch master-switch">
          <input type="checkbox" id="ragvec-enable-toggle" ${enabled ? 'checked' : ''} ${!st.ready ? 'disabled' : ''}/>
        </label>
        <div class="exp-head-main">
          <div class="exp-title-row"><strong>EmbeddingGemma 向量检索</strong>${deviceBadge}</div>
          <div class="exp-desc">增强档第二轮用嵌入模型按语义检索候选词条，暂时用处不大。</div>
        </div>
        <div class="exp-head-actions">
          ${stopBtn}
          ${_installBtns('ragvec', st)}
        </div>
      </div>
      <div id="ragvec-cfg-panel" class="exp-cfg-panel" style="display:${state.settingsOpen.has('ragvec-cfg') ? 'block' : 'none'}">
        <div class="exp-input-row">
          <div class="field">
            <label data-tip="向量候选的相似度下限：低于该值不采纳">相似度阈值</label>
            <input type="number" id="ragvec-threshold" min="0.3" max="0.8" step="0.01" value="${cfg.threshold != null ? cfg.threshold : 0.45}"/>
          </div>
          <div class="field">
            <label data-tip="向量检索找回的候选标签数量上限（关键词匹配之外的部分）">向量候选上限</label>
            <input type="number" id="ragvec-topn" min="1" max="100" value="${cfg.top_n != null ? cfg.top_n : 20}"/>
          </div>
        </div>
        ${deviceNote ? `<div class="exp-desc">${esc(deviceNote)}</div>` : ''}
      </div>
    </div>`;
}

function _bindRagVecEvents() {
  const toggle = $('#ragvec-enable-toggle');
  if (toggle) toggle.addEventListener('change', async () => {
    state.ragVecEnabled = toggle.checked;
    const card = toggle.closest('.exp-card');
    if (card) card.classList.toggle('is-disabled', !toggle.checked);
    scheduleExperimentalSave(true);
    if (!toggle.checked) {
      try { await apiCall('stop_rag_vec'); } catch (e) {}
    }
  });
  _bindCardToggle('ragvec');
  ['#ragvec-threshold', '#ragvec-topn'].forEach(sel => {
    const el = $(sel);
    if (el) el.addEventListener('input', () => scheduleExperimentalSave());
  });

  const stopBtn = $('#btn-ragvec-stop');
  if (stopBtn) stopBtn.addEventListener('click', async () => {
    stopBtn.disabled = true; stopBtn.textContent = '停止中…';
    const r = await apiCall('stop_rag_vec');
    if (r && r.ok) {
      toast(r.message || '已停止嵌入后台进程', 'ok');
      renderSettings();
    } else {
      toast('停止失败: ' + ((r && r.error) || ''), 'err');
      stopBtn.disabled = false; stopBtn.textContent = '释放资源';
    }
  });
}

async function startRagVecInstall(device) {
  await runInstallTask(
    () => apiCall('install_rag_vec', device || 'gpu'),
    async () => {
      await apiCall('save_config', { experimental: { rag_vec_enabled: true } });
      state.ragVecEnabled = true;
      toast('标签向量检索安装完成，已自动启用', 'ok');
    });
}
