"""应用目录与部署资源路径（供界面层定位同级的 train_backend.py / pen.cur）。

trainer_ui 位于项目根 trainer/ 下，APP_DIR 指回该根目录，保证源码运行与部署目录一致。
"""
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
HERE = APP_DIR
BACKEND = APP_DIR / "train_backend.py"
