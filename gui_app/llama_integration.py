"""本地推理集成（可插拔）：开启后用本地 llama-server 的 OpenAI 兼容接口覆盖远程 API 参数，
只提供运行时覆盖值，磁盘上用户参数不动；需同时满足 llama 启用 + 集成开关 + 已安装才生效。"""

from typing import Any, Dict, Optional

DEFAULT_MODEL = "model"        # 与 config_store ai 段默认一致（llama-server 接受任意 model 名）
DEFAULT_API_KEY = "not-needed"  # 与 config_store ai 段默认一致（本地服务不校验密钥）


def is_active() -> bool:
    """集成是否生效：llama 模块启用 + 集成开关开启 + llama.cpp 已安装。"""
    from .config_store import load_llama_config
    llama = load_llama_config()
    if not llama.get("enabled", False) or not llama.get("integrate", False):
        return False
    from .llama_cpp import LLAMA_DIR, EXE_NAME
    return (LLAMA_DIR / EXE_NAME).is_file()


def build_override(host: str, port: int, parallel: int) -> Dict[str, Any]:
    """构建本地 llama-server 的 OpenAI 兼容覆盖参数。"""
    from .llama_cpp import _local_host
    return {
        "model": DEFAULT_MODEL,
        "api_key": DEFAULT_API_KEY,
        "base_url": f"http://{_local_host(host)}:{port}/v1",
        "ai_workers": max(1, int(parallel)),
    }


def ai_override() -> Optional[Dict[str, Any]]:
    """集成激活时返回 {model, base_url, api_key, ai_workers} 覆盖值；未激活返回 None。"""
    if not is_active():
        return None
    from .config_store import load_llama_config, load_llama_model_configs
    from .llama_cpp import DEFAULTS, _model_cfg_for
    llama = load_llama_config()
    target = str(llama.get("last_model") or "")
    model_cfg = _model_cfg_for(target, load_llama_model_configs())[1]
    host = str(model_cfg.get("host") or DEFAULTS["host"])
    port = int(model_cfg.get("port") or DEFAULTS["port"])
    try:
        workers = max(1, int(model_cfg.get("parallel") or DEFAULTS["parallel"]))
    except (TypeError, ValueError):
        workers = DEFAULTS["parallel"]
    return build_override(host, port, workers)
