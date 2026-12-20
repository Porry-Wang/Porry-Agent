"""Bash 工具使用说明：面向当前工具集的最小 shell 行为约束。"""

from __future__ import annotations

BASH_PROMPT = (
    "使用 Bash 工具执行 shell 命令时遵循以下约定：\n"
    "- 工作目录在命令间持久化，但 shell 状态（变量、函数、别名等）不跨调用保留；"
    "每次调用都从用户 profile 初始化环境。\n"
    "- 有依赖的命令用 && 串联在一条命令中；彼此独立的命令并行发起多个 Bash 调用，"
    "不要用换行拼成一次调用。\n"
    "- 路径包含空格时使用引号。\n"
    "- 创建文件前先用 ls 确认父目录存在。\n"
    "- 查找文件、搜索内容、读取或修改文件优先使用 find_files、search_content、"
    "read_file、edit_file、write_file，避免用 cat、head、tail、sed、awk、echo "
    "代替这些专用工具。\n"
    "- 需要后台执行时设置 run_in_background=true，返回 task_id 后用 TaskOutput "
    "查询状态与输出，必要时用 TaskStop 停止；也可从 output_path 读取完整输出。"
    "后台任务完成不会推送提醒，需主动查询。"
)
