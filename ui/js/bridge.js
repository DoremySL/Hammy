/* bridge.js — Tauri 适配层：Proxy 伪装 window.pywebview → invoke('api_call')（上游前端零改动的唯一注入点） */
(function () {
  'use strict';

  const { invoke } = window.__TAURI__.core;

  // 禁用输入框的浏览器自动填充/历史下拉（WebView2）
  function disableAutofill(root) {
    if (root.nodeType === 1 && root.tagName === 'INPUT') {
      root.setAttribute('autocomplete', 'off');
    }
    if (root.querySelectorAll) {
      root.querySelectorAll('input').forEach(function (el) {
        el.setAttribute('autocomplete', 'off');
      });
    }
  }
  document.addEventListener('DOMContentLoaded', function () {
    disableAutofill(document);
  });
  document.addEventListener('focusin', function (e) {
    if (e.target && e.target.tagName === 'INPUT') {
      e.target.setAttribute('autocomplete', 'off');
    }
  }, true);

  // 位置参数打包：pywebview 调用全是位置参数，Rust 端按下标取参
  function makeApi() {
    // then/catch/finally 不能伪装成 API：Promise 收养协议调 api.then 会永不 resolve
    const NON_METHODS = new Set(['then', 'catch', 'finally', 'toJSON']);
    return new Proxy({}, {
      get(_t, method) {
        if (typeof method !== 'string' || NON_METHODS.has(method)) {
          return undefined;
        }
        return function (...args) {
          return invoke('api_call', { method: method, args: args });
        };
      },
    });
  }

  const api = makeApi();
  window.pywebview = { api: api };

  // 就绪事件延派发：让后加载的 core.js 先挂监听（另有 40ms 轮询兜底）
  setTimeout(function () {
    try {
      window.dispatchEvent(new Event('pywebviewready'));
    } catch (e) {
      /* 忽略：轮询兜底会接管 */
    }
  }, 0);

  // 后端 → 前端 UI 事件：{method, args} → window.__ui.method(...args)
  window.addEventListener('DOMContentLoaded', async function () {
    const { listen } = window.__TAURI__.event;
    // 先挂监听再发 ui_ready：就绪前后端积压推送（Python js_push 入队/flush 对位）
    await listen('ui', function (e) {
      const payload = e.payload || {};
      if (typeof payload.method !== 'string') return;
      const fn = window.__ui && window.__ui[payload.method];
      if (typeof fn === 'function') {
        try {
          fn.apply(window.__ui, payload.args || []);
        } catch (err) {
          console.error('[bridge] __ui.' + payload.method + ' 异常:', err);
        }
      }
    });
    try {
      await invoke('api_call', { method: 'ui_ready', args: [] });
    } catch (err) {
      console.error('[bridge] ui_ready 失败:', err);
    }
  });
})();
