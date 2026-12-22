# label_trainer.py
# 视觉标准化管理系统 - 标注与训练（纯 Python 训练端）入口/兼容门面。
# 界面代码位于 trainer_ui 包（theme / runtime / paths / widgets / dialogs / mixins / app），
# 领域与基础设施位于 ltcore 包；本文件仅负责组装入口与导出兼容符号。
# 运行：python label_trainer.py（或 output/windows/trainer/启动训练器.bat）
import sys
from pathlib import Path

import tkinter as tk

from trainer_ui.app import App
from trainer_ui.dialogs import (DirPickerDialog, ProjectDialog, VersionDialog,
                                VideoFrameDialog)
from trainer_ui.paths import BACKEND, HERE
from trainer_ui.runtime import enable_dpi_awareness
from trainer_ui.widgets import DarkCheck, DarkCombo

__all__ = [
    "App", "BACKEND", "DarkCheck", "DarkCombo", "DirPickerDialog", "HERE",
    "ProjectDialog", "VersionDialog", "VideoFrameDialog", "main",
]


def main():
    enable_dpi_awareness()
    root = tk.Tk()
    app = App(root)
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
        app.load_directory(Path(sys.argv[1]))
    root.mainloop()


if __name__ == "__main__":
    main()
