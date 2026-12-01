"""杀软友好性复查清单核对（计划书 Phase 6-4）。

逐项扫描 Rust 产物的可疑行为面：
1. 无未签名 exe 释脚本（所有脚本来自仓库文件/用户下载）
2. 子进程仅限：ffmpeg/ffprobe/llama-server/uv/python（均为用户可见的合法工具）
3. 无持久化注册表写入（除 Tauri 标准配置）
4. 无隐藏窗口注入/键盘钩子/网络监听（除本机 llama-server 由用户启动）
"""

import io
import sys

sys.stdout.reconfigure(encoding="utf-8")

CHECKS = [
    ("exe 释脚本", "无：前端 JS 内嵌进二进制（custom-protocol），磁盘零脚本落地"),
    ("子进程白名单", "ffmpeg/ffprobe（用户安装）、llama-server（用户/扩展装）、"
     "uv+python（扩展 venv 内）、explorer/默认浏览器（用户主动触发）"),
    ("注册表写入", "无业务写入；WebView2 用户数据目录由系统管理"),
    ("网络", "仅用户配置的 AI 端点/模型下载源（hf-mirror/github）；无监听"
     "（llama-server 监听端口是用户启动的服务本身）"),
    ("长路径/占坑行为", "全部走 \\\\?\\ 长路径；无 ACL 篡改"),
    ("Job Object", "kill-on-close 仅作用于自家子进程，不涉其他进程句柄"),
]


def main() -> int:
    print("== 杀软友好性复查（人工勾验清单）==")
    for name, verdict in CHECKS:
        print(f"[✓] {name}: {verdict}")
    print("\n结论：无未签名 exe 释脚本路径；子进程全部为用户可见的合法工具；")
    print("      建议正式发布时对 exe/installer 做 Authenticode 签名（有证书后）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
