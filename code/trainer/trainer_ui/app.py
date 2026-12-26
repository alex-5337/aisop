"""组合根 App：按 MRO 组合各职责 Mixin，仅保留 __init__ 与 _px。"""

import os
import queue
import threading
from ltcore.config import CONSOLIDATE_PROMPT, DEFAULT_AI_PROMPT, DEFAULT_KEYFRAME_THR, DEFAULT_LLM_BASE, DEFAULT_LLM_MODEL, DEFAULT_WORKERS, INVENTORY_PROMPT, LOCATE_PROMPT, UNLIMITED
from ltcore.db import Database, LlmConfigStore, ProjectStore
from ltcore.paths import TrainerPaths
from ltcore.projects import ProjectService

from . import theme
from .mixins.ai_mixin import AiMixin
from .mixins.canvas_mixin import CanvasMixin
from .mixins.dataset_mixin import DatasetMixin
from .mixins.editor_mixin import EditorMixin
from .mixins.layout_mixin import LayoutMixin
from .mixins.library_mixin import LibraryMixin
from .mixins.material_mixin import MaterialMixin
from .mixins.reference_mixin import ReferenceMixin
from .mixins.theme_mixin import ThemeMixin
from .mixins.verify_train_mixin import VerifyTrainMixin
from .runtime import pen_cursor_spec
from .theme import FONT, apply_theme_globals


class App(ThemeMixin, LayoutMixin, LibraryMixin, ReferenceMixin, MaterialMixin, DatasetMixin, AiMixin, EditorMixin, CanvasMixin, VerifyTrainMixin):
    """应用组合根：初始化界面状态与服务引用，其余行为由各职责 Mixin 提供。"""

    def __init__(self, root):
        self.root = root
        root.title("视觉标准化管理系统 - 标注与训练")
        self.scale = max(1.0, root.winfo_fpixels("1i") / 96.0)
        px = self._px
        w, h = px(1330), px(860)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w = min(w, max(px(900), sw - px(20)))
        h = min(h, max(px(600), sh - px(60)))
        root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 2)}")
        root.minsize(px(1120), px(760))
        root.configure(bg=theme.BG)
        root.option_add("*Font", FONT)

        self.image_dir = None
        self.dataset_root = None
        self.project_root = None
        self.images = []
        self.cur = -1
        self.pil = None
        self.photo = None
        self.disp = (0, 0, 0, 0)  # ox, oy, dw, dh
        self.boxes = []  # [cls, nx, ny, nw, nh]
        self.sel_box = -1
        self.classes = []
        self.material_descs = {}  # 物料名 → 说明（与 self.classes 同源，统一物料清单）
        self.material_metas = {}  # 物料名 → 本体元数据（本质属性 kind/material/form/structure/function）
        self.sel_class = 0
        self.counts = []
        self.unlabeled = 0
        self.dirty = False
        self.mode = "select"
        self.drag = None
        self._cls_drag = None  # 物料列表拖动排序状态
        self._undo = []       # 当前图片的标注撤销栈
        self.poly = []        # 闭合线顶点（归一化坐标）
        self.poly_hover = None
        self.verify = False
        self.onnx_path = None
        self.verify_boxes = []
        self.track_hl = []      # 图片列表播放时高亮的所选物料框（归一化 x,y,w,h）
        self._img_play_job = None
        self._img_play_playing = False
        self._img_play_nav = False  # 播放自身切帧标记：load_image 不打断播放
        self.verify_busy = False
        self._vmodel = {}
        self.cfg = {"epochs": 100, "imgsz": 640, "batch": 16,
                    "model": "yolo11m.pt", "device": "auto",
                    "keyframes_only": False}
        self.train_proc = None
        self._train_model_exported = False
        self.train_stage = "等待开始训练..."
        self._no_class_tip = False
        self._sash = None
        self._pen_cursor = pen_cursor_spec()
        self._tip_job = None
        self._tip_win = None
        self._marquee = {}       # 列表跑马灯状态：key → {full, trunc, active, off, avail}
        self._marquee_job = None
        self._fit_job = None
        self._fit_key = None
        self._vext = None
        self._ai_busy = False
        self._ai_mode = ""
        self._ai_cancel = threading.Event()
        self.ai_manifest = None
        self.ai_flow_v2 = os.environ.get("AISOP_AI_FLOW", "").strip().lower() != "v1"
        # 批量标注幻灯片：哪张完成就切到哪张展示（队列匀速播放 + 扫描入场动画）
        self._slide_queue = []
        self._slide_job = None
        self._slide_fx_job = None
        self._slide_playing = False
        self._slide_reveal = None
        self._batch_done_n = 0
        self._batch_total = 0
        # 大项目（上千张图）列表/标注状态缓存：避免每次刷新都重读上千个标注文件或重建整张列表
        self._annot_cache = {}
        self._label_boxes_cache = {}
        self._refreshing_list = False
        self._img_pos = {}
        # 核心服务（持久化 / 项目生命周期），界面层只持有引用与展示状态
        self.paths = TrainerPaths.default()
        self.db = Database(self.paths.db_path())
        self.llm_store = LlmConfigStore(self.db)
        self.project_store = ProjectStore(self.db)
        self.projects = ProjectService(self.paths, self.project_store)
        try:
            self.llm_cfg = self.llm_store.load()
        except Exception:
            self.llm_cfg = {"base_url": DEFAULT_LLM_BASE, "model": DEFAULT_LLM_MODEL,
                            "api_key": "", "prompt": DEFAULT_AI_PROMPT,
                            "inventory_prompt": INVENTORY_PROMPT,
                            "consolidate_prompt": CONSOLIDATE_PROMPT,
                            "locate_prompt": LOCATE_PROMPT,
                            "workers": DEFAULT_WORKERS,
                            "manifest_cap": UNLIMITED,
                            "keyframe_thr": DEFAULT_KEYFRAME_THR,
                            "anchor_sec": 0.25}
        self.ai_workers = int(self.llm_cfg.get("workers", DEFAULT_WORKERS))
        self.q = queue.Queue()

        try:
            saved_theme = self.project_store.get_app_state("ui_theme") or "dark"
        except Exception:
            saved_theme = "dark"
        apply_theme_globals(saved_theme)
        self.root.configure(bg=theme.BG)  # 按已保存主题设置窗口底色（之前漏设，重启后底色仍是黑）

        self._build_style()
        self._build_ui()
        self._sync_theme_btn()
        self.set_mode("select")  # 默认选择模式：浏览/选中/移动/改物料，不误画框
        self._restore_last_project()
        self.log("系统就绪")
        self.log("请通过「项目管理」新建或打开项目")
        threading.Thread(target=self._cuda_check, daemon=True).start()
        root.after(100, self._poll)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _px(self, v):
        s = getattr(self, "scale", 1.0)
        return int(round(v * s))
