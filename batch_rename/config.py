"""配置数据类。"""
from dataclasses import dataclass
from typing import Any, Optional, TYPE_CHECKING

# openai 延迟导入，运行时回落为 Any
if TYPE_CHECKING:
    from openai import OpenAI as OpenAIClient
else:
    OpenAIClient = Any

@dataclass
class Config:
    """所有用户可配置参数，由 GUI config.json 填充。"""
    model: str = "gpt-4o"
    base_url: str = "http://localhost:8080/v1"
    api_key: str = "not-needed"
    sampling_points: int = 11
    frames_per_point: int = 2
    frame_max_side: int = 672
    frame_time_tags: int = 0  # 0=不添加 1=添加时间标签 2=添加并用于优化缩略图
    debug_log: bool = False  # debug 模式：日志界面放行引擎明细 + LLM 输入摘要
    ai_workers: int = 4
    retry_times: int = 2
    ai_timeout: int = 60
    enforce_json_mode: bool = True
    nfo_target_dir: Optional[str] = None
    # prompt / system_prompt 由 GUI 注入激活预设
    system_prompt: str = ""
    prompt: str = ""
    naming_mode: str = "date"  # date / original / both / none
    prompt_language: str = "zh"
    rag_top_k: int = 40
    llama_slots: int = 0
    rag_vec_enabled: bool = False
    rag_vec_device: str = ""          # 嵌入设备（安装时选定并写入：gpu / cpu；空 = 未安装）
    rag_vec_threshold: float = 0.45   # 余弦相似度阈值
    rag_vec_top_n: int = 20           # 向量候选上限

    def validate(self) -> None:
        """钳制所有数值参数到有效范围。"""
        self.sampling_points = max(1, self.sampling_points)
        # 错位探针每点位目标封顶 12 → per_point 有效上限 11
        self.frames_per_point = max(1, min(11, self.frames_per_point))
        self.frame_max_side = max(64, self.frame_max_side)
        self.ai_workers = max(1, self.ai_workers)
        self.ai_timeout = max(1, self.ai_timeout)
        self.retry_times = max(0, self.retry_times)
        self.prompt_language = "en" if str(self.prompt_language).lower() == "en" else "zh"
        self.rag_top_k = max(1, self.rag_top_k)
        self.llama_slots = max(0, self.llama_slots)
        self.rag_vec_threshold = max(0.0, min(1.0, self.rag_vec_threshold))
        self.rag_vec_top_n = max(1, self.rag_vec_top_n)
