"""Windows DirectShow 摄像头控件取值范围探测（IAMCameraControl / IAMVideoProcAmp）。

OpenCV 只能读写控件值，无法查询硬件支持的取值范围；这里用 pygrabber 打开设备
滤镜，通过 COM 接口读取各控件的最小值、最大值、步长、默认值与能力标志，
用于切换摄像头后按实际硬件范围调整界面滑块，并判定对焦/自动对焦是否受支持。
探测失败或无 pygrabber 时返回空字典，调用方沿用默认范围。
"""
from __future__ import annotations

_PROBE_KEYS = ("focus", "exposure", "brightness", "contrast", "saturation", "gain")

try:
    from ctypes import POINTER, c_long
    from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

    class _IAMVideoProcAmp(IUnknown):
        _iid_ = GUID("{C6E13360-30AC-11d0-A18C-00A0C9118956}")
        _methods_ = [
            COMMETHOD([], HRESULT, "GetRange", (["in"], c_long, "Property"),
                      (["out"], POINTER(c_long), "pMin"),
                      (["out"], POINTER(c_long), "pMax"),
                      (["out"], POINTER(c_long), "pSteppingDelta"),
                      (["out"], POINTER(c_long), "pDefault"),
                      (["out"], POINTER(c_long), "pCapsFlags")),
            COMMETHOD([], HRESULT, "Set", (["in"], c_long, "Property"),
                      (["in"], c_long, "lValue"), (["in"], c_long, "Flags")),
            COMMETHOD([], HRESULT, "Get", (["in"], c_long, "Property"),
                      (["out"], POINTER(c_long), "lValue"),
                      (["out"], POINTER(c_long), "Flags")),
        ]

    class _IAMCameraControl(IUnknown):
        _iid_ = GUID("{C6E13370-30AC-11d0-A18C-00A0C9118956}")
        _methods_ = [
            COMMETHOD([], HRESULT, "GetRange", (["in"], c_long, "Property"),
                      (["out"], POINTER(c_long), "pMin"),
                      (["out"], POINTER(c_long), "pMax"),
                      (["out"], POINTER(c_long), "pSteppingDelta"),
                      (["out"], POINTER(c_long), "pDefault"),
                      (["out"], POINTER(c_long), "pCapsFlags")),
            COMMETHOD([], HRESULT, "Set", (["in"], c_long, "Property"),
                      (["in"], c_long, "lValue"), (["in"], c_long, "Flags")),
            COMMETHOD([], HRESULT, "Get", (["in"], c_long, "Property"),
                      (["out"], POINTER(c_long), "lValue"),
                      (["out"], POINTER(c_long), "Flags")),
        ]
except Exception:  # 无 comtypes 或非 Windows 环境：探测不可用
    _IAMVideoProcAmp = None
    _IAMCameraControl = None

_VIDEO_PROC_PROPS = (("brightness", 0), ("contrast", 1), ("saturation", 3), ("gain", 9))
_CAMERA_PROPS = (("exposure", 4), ("focus", 6))


def _query_range(ctl, prop):
    mn, mx, step, default, caps = ctl.GetRange(prop)
    if mx < mn:
        return None
    return {"min": int(mn), "max": int(mx), "step": max(1, int(step) or 1),
            "default": int(default), "auto": bool(int(caps) & 1)}


def probe_camera_controls(camera_index):
    """探测指定序号的摄像头控件范围；返回
    {key: {min,max,step,default,auto}, "autofocus": bool}，失败返回 {}。"""
    if _IAMCameraControl is None or _IAMVideoProcAmp is None:
        return {}
    comtypes = None
    try:
        import comtypes
        from pygrabber.dshow_graph import FilterGraph, FilterType
    except Exception:
        return {}
    graph = None
    initialized = False
    try:
        try:
            comtypes.CoInitialize()
            initialized = True
        except Exception:
            initialized = False
        graph = FilterGraph()
        graph.add_video_input_device(int(camera_index))
        filt = graph.filters[FilterType.video_input].instance
        out = {}
        for iface, props in ((_IAMVideoProcAmp, _VIDEO_PROC_PROPS),
                             (_IAMCameraControl, _CAMERA_PROPS)):
            try:
                ctl = filt.QueryInterface(iface)
            except Exception:
                continue
            for key, prop in props:
                try:
                    info = _query_range(ctl, prop)
                except Exception:
                    info = None
                if info is not None:
                    out[key] = info
        if "focus" in out:
            out["autofocus"] = out["focus"]["auto"]
        return out
    except Exception:
        return {}
    finally:
        if graph is not None:
            try:
                graph.remove_filters()
            except Exception:
                pass
        if initialized:
            try:
                comtypes.CoUninitialize()
            except Exception:
                pass
