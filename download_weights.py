# -*- coding: utf-8 -*-
"""
根目录便捷权重下载入口 (`python download_weights.py`) —— 直接转发调用 `src.download_weights.main()`。
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.download_weights import main

if __name__ == "__main__":
    main()
