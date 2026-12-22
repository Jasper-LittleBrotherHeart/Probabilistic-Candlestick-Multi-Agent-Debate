# 模型权重目录 (`checkpoints/`)

为避免提交包体积过大，本项目全部防泄露微调模型权重与预训练底座权重均已托管至公开 GitHub Release（含 SHA-256 完整性校验与加速镜像回退）：

- **远程托管主页**：https://github.com/Jasper-LittleBrotherHeart/fintech-ai-progress/releases/tag/v1.0.0-weights
- **清单与哈希校验文件**：`checkpoints/weights_manifest.json`

## 下载方法

1. **自动按需下载（无需手动操作）**：直接运行根目录 `python quickstart.py`（或双击 `run_quickstart.bat`）或运行各阶段脚本，程序会自动检测本地缺失的权重并下载解压至本目录。
2. **手动命令一键拉取**：
   ```bash
   python download_weights.py                 # 下载本组全部 4 套防泄露微调权重 (默认)
   python download_weights.py --quickstart    # 仅下载 quickstart.py 实时推理所需的 2 套核心权重 (~99 MB)
   python download_weights.py --all           # 下载全部 4 套微调权重 + 5 套官方预训练底座权重
   python download_weights.py --list          # 查看本地权重就绪状态
   ```
