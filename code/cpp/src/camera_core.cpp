// camera_core.cpp
// 采集 + 识别 + 防抖的实现，与 UI 解耦。
#include "camera_core.h"

#include "app_settings.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>

#include <opencv2/imgcodecs.hpp>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <initguid.h>
#  include <dshow.h>
#  include <dvdmedia.h> // VIDEOINFOHEADER2 / FORMAT_VideoInfo2
#else
#  include <linux/videodev2.h>
#  include <sys/ioctl.h>
#  include <fcntl.h>
#  include <unistd.h>
#endif

// -----------------------------------------------------------------------------
// 小工具
// -----------------------------------------------------------------------------
static std::string FourccToString(int cc)
{
    char s[5];
    s[0] = (char)(cc & 0xFF);
    s[1] = (char)((cc >> 8) & 0xFF);
    s[2] = (char)((cc >> 16) & 0xFF);
    s[3] = (char)((cc >> 24) & 0xFF);
    s[4] = 0;
    for (int i = 0; i < 4; ++i) {
        if ((unsigned char)s[i] < 32 || (unsigned char)s[i] > 126) s[i] = '?';
    }
    return std::string(s);
}

std::string NowTimeString()
{
    const std::time_t t = std::time(nullptr);
    std::tm tmBuf;
#ifdef _WIN32
    localtime_s(&tmBuf, &t);
#else
    localtime_r(&t, &tmBuf);
#endif
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d", tmBuf.tm_hour, tmBuf.tm_min, tmBuf.tm_sec);
    return std::string(buf);
}

// -----------------------------------------------------------------------------
// 扫描日志（调试用，默认关闭）
// 设置环境变量 AISOP_SCAN_LOG=1 才逐帧记录；写到 <运行根>/common/runtime/logs/scan_YYYYMMDD.log，
// 按天切分，过期文件由审计模块统一清理。审计所需的识别记录不走这里。
// -----------------------------------------------------------------------------
static std::mutex g_scanLogMutex;

static bool ScanLogEnabled()
{
    static const bool on = []() {
        const char* v = std::getenv("AISOP_SCAN_LOG");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

static std::string ScanLogCurrentPath()
{
    const std::time_t t = std::time(nullptr);
    std::tm tmBuf{};
#ifdef _WIN32
    localtime_s(&tmBuf, &t);
#else
    localtime_r(&t, &tmBuf);
#endif
    char name[32];
    std::snprintf(name, sizeof(name), "scan_%04d%02d%02d.log", tmBuf.tm_year + 1900,
                  tmBuf.tm_mon + 1, tmBuf.tm_mday);
    return (std::filesystem::path(SettingsDirectory()) / "logs" / name).string();
}

static void ScanLog(const char* fmt, ...)
{
    if (!ScanLogEnabled()) return;
    std::lock_guard<std::mutex> lk(g_scanLogMutex);
    std::error_code ec;
    const std::filesystem::path path = ScanLogCurrentPath();
    std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::binary | std::ios::app);
    if (!out) return;
    out << NowTimeString() << " ";
    va_list ap;
    va_start(ap, fmt);
    char buf[2048];
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    out << buf << "\n";
}

// 画面指纹（定义在识别实现附近，Poll 里自动变焦后需要重置它）
static SceneRef MakeSceneRef(const cv::Mat& frame);

// -----------------------------------------------------------------------------
// 设备枚举
// -----------------------------------------------------------------------------
#ifdef _WIN32
static std::string WideToUtf8(const wchar_t* w)
{
    if (!w || !*w) return std::string();
    int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 1) return std::string();
    std::string s((size_t)(len - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], len, nullptr, nullptr);
    return s;
}

std::vector<DeviceInfo> EnumerateDevices()
{
    std::vector<DeviceInfo> devices;
    ICreateDevEnum* devEnum = nullptr;
    HRESULT hr = CoCreateInstance(CLSID_SystemDeviceEnum, nullptr, CLSCTX_INPROC_SERVER,
                                  IID_ICreateDevEnum, (void**)&devEnum);
    if (FAILED(hr) || !devEnum) return devices;

    IEnumMoniker* enumMoniker = nullptr;
    if (devEnum->CreateClassEnumerator(CLSID_VideoInputDeviceCategory, &enumMoniker, 0) == S_OK &&
        enumMoniker) {
        int index = 0;
        IMoniker* moniker = nullptr;
        while (enumMoniker->Next(1, &moniker, nullptr) == S_OK && moniker) {
            std::string name = "(unnamed)";
            IPropertyBag* bag = nullptr;
            if (SUCCEEDED(moniker->BindToStorage(nullptr, nullptr, IID_IPropertyBag, (void**)&bag)) &&
                bag) {
                VARIANT v;
                VariantInit(&v);
                if (SUCCEEDED(bag->Read(L"FriendlyName", &v, nullptr)) && v.vt == VT_BSTR &&
                    v.bstrVal) {
                    name = WideToUtf8(v.bstrVal);
                }
                VariantClear(&v);
                bag->Release();
            }
            DeviceInfo d;
            d.index = index++;
            d.name = name;
            devices.push_back(d);
            moniker->Release();
        }
        enumMoniker->Release();
    }
    devEnum->Release();
    return devices;
}

// 按设备索引取 IAMCameraControl 接口（硬件变焦用）
static IAMCameraControl* OpenCameraControlByIndex(int index)
{
    ICreateDevEnum* devEnum = nullptr;
    if (FAILED(CoCreateInstance(CLSID_SystemDeviceEnum, nullptr, CLSCTX_INPROC_SERVER,
                                IID_ICreateDevEnum, (void**)&devEnum)) ||
        !devEnum) {
        return nullptr;
    }
    IAMCameraControl* ctrl = nullptr;
    IEnumMoniker* enumMoniker = nullptr;
    if (devEnum->CreateClassEnumerator(CLSID_VideoInputDeviceCategory, &enumMoniker, 0) == S_OK &&
        enumMoniker) {
        IMoniker* moniker = nullptr;
        int i = 0;
        while (enumMoniker->Next(1, &moniker, nullptr) == S_OK && moniker) {
            const bool target = (i++ == index);
            if (target) {
                moniker->BindToObject(nullptr, nullptr, IID_IAMCameraControl, (void**)&ctrl);
            }
            moniker->Release();
            if (target) break;
        }
        enumMoniker->Release();
    }
    devEnum->Release();
    return ctrl;
}

// 按设备索引取 IAMStreamConfig 接口（枚举采集能力用）。
// 多数驱动只在采集输出引脚上提供该接口，先找引脚，再退回过滤器本身。
static IAMStreamConfig* OpenStreamConfigByIndex(int index)
{
    ICreateDevEnum* devEnum = nullptr;
    if (FAILED(CoCreateInstance(CLSID_SystemDeviceEnum, nullptr, CLSCTX_INPROC_SERVER,
                                IID_ICreateDevEnum, (void**)&devEnum)) ||
        !devEnum) {
        return nullptr;
    }
    IAMStreamConfig* result = nullptr;
    IEnumMoniker* enumMoniker = nullptr;
    if (devEnum->CreateClassEnumerator(CLSID_VideoInputDeviceCategory, &enumMoniker, 0) == S_OK &&
        enumMoniker) {
        IMoniker* moniker = nullptr;
        int i = 0;
        while (enumMoniker->Next(1, &moniker, nullptr) == S_OK && moniker) {
            const bool target = (i++ == index);
            if (target) {
                IBaseFilter* filter = nullptr;
                if (SUCCEEDED(moniker->BindToObject(nullptr, nullptr, IID_IBaseFilter,
                                                    (void**)&filter)) &&
                    filter) {
                    IEnumPins* pins = nullptr;
                    if (SUCCEEDED(filter->EnumPins(&pins)) && pins) {
                        IPin* pin = nullptr;
                        while (pins->Next(1, &pin, nullptr) == S_OK && pin) {
                            PIN_DIRECTION dir = PINDIR_INPUT;
                            pin->QueryDirection(&dir);
                            if (dir == PINDIR_OUTPUT) {
                                IAMStreamConfig* cfg = nullptr;
                                if (SUCCEEDED(pin->QueryInterface(IID_IAMStreamConfig,
                                                                  (void**)&cfg)) &&
                                    cfg) {
                                    result = cfg;
                                    pin->Release();
                                    break;
                                }
                            }
                            pin->Release();
                        }
                        pins->Release();
                    }
                    if (!result) {
                        filter->QueryInterface(IID_IAMStreamConfig, (void**)&result);
                    }
                    filter->Release();
                }
            }
            moniker->Release();
            if (target) break;
        }
        enumMoniker->Release();
    }
    devEnum->Release();
    return result;
}

// DirectShow 媒体类型转可读格式名（标准 RGB 类型不是 FourCC）
static std::string FourccNameFromSubtype(const GUID& subtype)
{
    if (subtype == MEDIASUBTYPE_MJPG) return "MJPG";
    if (subtype == MEDIASUBTYPE_YUY2) return "YUY2";
    if (subtype == MEDIASUBTYPE_NV12) return "NV12";
    if (subtype == MEDIASUBTYPE_RGB24) return "RGB24";
    if (subtype == MEDIASUBTYPE_RGB32) return "RGB32";
    return FourccToString((int)subtype.Data1);
}
#else
std::vector<DeviceInfo> EnumerateDevices()
{
    std::vector<DeviceInfo> devices;
    for (int i = 0; i < 32; ++i) {
        const std::string path = "/dev/video" + std::to_string(i);
        int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK);
        if (fd < 0) continue;

        v4l2_capability cap;
        memset(&cap, 0, sizeof(cap));
        if (ioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) {
            uint32_t caps = cap.capabilities;
            if (caps & V4L2_CAP_DEVICE_CAPS) caps = cap.device_caps;
            const bool canCapture =
                (caps & V4L2_CAP_VIDEO_CAPTURE) || (caps & V4L2_CAP_VIDEO_CAPTURE_MPLANE);
            if (canCapture && (caps & V4L2_CAP_STREAMING)) {
                DeviceInfo d;
                d.index = i;
                d.name = (const char*)cap.card;
                devices.push_back(d);
            }
        }
        ::close(fd);
    }
    return devices;
}

// 通用 V4L2 控制项查询 / 读写（变焦、对焦共用）
static bool QueryV4l2CtrlRange(int index, int id, int& vmin, int& vmax, int& vstep, int& vdef)
{
    const std::string path = "/dev/video" + std::to_string(index);
    const int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) return false;
    v4l2_queryctrl qc;
    std::memset(&qc, 0, sizeof(qc));
    qc.id = (uint32_t)id;
    bool ok = false;
    if (ioctl(fd, VIDIOC_QUERYCTRL, &qc) == 0 && !(qc.flags & V4L2_CTRL_FLAG_DISABLED) &&
        qc.maximum > qc.minimum) {
        vmin = (int)qc.minimum;
        vmax = (int)qc.maximum;
        vstep = qc.step > 0 ? (int)qc.step : 1;
        vdef = (int)qc.default_value;
        ok = true;
    }
    ::close(fd);
    return ok;
}

static bool GetV4l2Ctrl(int index, int id, int& value)
{
    const std::string path = "/dev/video" + std::to_string(index);
    const int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) return false;
    v4l2_control c;
    std::memset(&c, 0, sizeof(c));
    c.id = (uint32_t)id;
    const bool ok = ioctl(fd, VIDIOC_G_CTRL, &c) == 0;
    if (ok) value = c.value;
    ::close(fd);
    return ok;
}

static bool SetV4l2Ctrl(int index, int id, int value)
{
    const std::string path = "/dev/video" + std::to_string(index);
    const int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) return false;
    v4l2_control c;
    std::memset(&c, 0, sizeof(c));
    c.id = (uint32_t)id;
    c.value = value;
    const bool ok = ioctl(fd, VIDIOC_S_CTRL, &c) == 0;
    ::close(fd);
    return ok;
}

// 查询 V4L2 变焦范围（V4L2_CID_ZOOM_ABSOLUTE）
static bool QueryV4l2Zoom(int index, int& vmin, int& vmax, int& vstep)
{
    int def = 0;
    return QueryV4l2CtrlRange(index, V4L2_CID_ZOOM_ABSOLUTE, vmin, vmax, vstep, def);
}

static bool ApplyV4l2Zoom(int index, int value)
{
    return SetV4l2Ctrl(index, V4L2_CID_ZOOM_ABSOLUTE, value);
}
#endif

// -----------------------------------------------------------------------------
// 采集格式 / 变焦能力
// -----------------------------------------------------------------------------
static ZoomCapability MakeZoomCapability(bool supported, long hwMin, long hwMax)
{
    ZoomCapability z;
    z.hardware = supported;
    if (supported && hwMax > hwMin) {
        // 常见 UVC 摄像头用 100 表示 1x；否则把 0..N 当作 1x..(N+1)x
        const float a = (float)hwMin / 100.0f;
        const float b = (float)hwMax / 100.0f;
        if (a >= 0.5f && b > a && b <= 20.0f) {
            z.min = a;
            z.max = b;
        } else if (hwMin <= 0 && hwMax <= 20) {
            z.min = 1.0f;
            z.max = 1.0f + (float)hwMax;
        } else {
            z.min = 1.0f;
            z.max = 4.0f;
        }
    }
    if (!(z.max > z.min)) {
        z.hardware = false;
        z.min = 1.0f;
        z.max = 4.0f;
    }
    const float span = z.max - z.min;
    z.step = span >= 2.0f ? 0.25f : (span >= 0.8f ? 0.1f : 0.05f);
    return z;
}

static void AddCameraFormat(std::vector<CameraFormat>& formats, const CameraFormat& f)
{
    if (f.width <= 0 || f.height <= 0) return;
    for (size_t i = 0; i < formats.size(); ++i) {
        if (formats[i].fourcc == f.fourcc && formats[i].width == f.width &&
            formats[i].height == f.height && std::fabs(formats[i].fps - f.fps) < 0.51) {
            return;
        }
    }
    formats.push_back(f);
}

std::vector<CameraFormat> EnumerateCameraFormats(int deviceIndex)
{
    std::vector<CameraFormat> formats;
#ifdef _WIN32
    IAMStreamConfig* cfg = OpenStreamConfigByIndex(deviceIndex);
    if (!cfg) return formats;

    int count = 0;
    int size = 0;
    if (SUCCEEDED(cfg->GetNumberOfCapabilities(&count, &size)) && count > 0 && size > 0) {
        std::vector<BYTE> buf((size_t)size);
        for (int i = 0; i < count; ++i) {
            AM_MEDIA_TYPE* mt = nullptr;
            if (FAILED(cfg->GetStreamCaps(i, &mt, buf.data())) || !mt) continue;
            if (mt->majortype == MEDIATYPE_Video && mt->pbFormat &&
                (mt->formattype == FORMAT_VideoInfo ||
                 mt->formattype == FORMAT_VideoInfo2)) {
                int w = 0;
                int h = 0;
                double fps = 0.0;
                if (mt->formattype == FORMAT_VideoInfo) {
                    const VIDEOINFOHEADER* vih = (const VIDEOINFOHEADER*)mt->pbFormat;
                    w = (int)vih->bmiHeader.biWidth;
                    h = std::abs((int)vih->bmiHeader.biHeight);
                    if (vih->AvgTimePerFrame > 0) fps = 1e7 / (double)vih->AvgTimePerFrame;
                } else {
                    const VIDEOINFOHEADER2* vih = (const VIDEOINFOHEADER2*)mt->pbFormat;
                    w = (int)vih->bmiHeader.biWidth;
                    h = std::abs((int)vih->bmiHeader.biHeight);
                    if (vih->AvgTimePerFrame > 0) fps = 1e7 / (double)vih->AvgTimePerFrame;
                }
                CameraFormat f;
                f.fourcc = (int)mt->subtype.Data1;
                f.name = FourccNameFromSubtype(mt->subtype);
                f.width = w;
                f.height = h;
                f.fps = fps;
                AddCameraFormat(formats, f);
            }
            if (mt->pbFormat) CoTaskMemFree(mt->pbFormat);
            CoTaskMemFree(mt);
        }
    }
    cfg->Release();
#else
    const std::string path = "/dev/video" + std::to_string(deviceIndex);
    const int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) return formats;

    v4l2_fmtdesc desc;
    std::memset(&desc, 0, sizeof(desc));
    desc.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    for (desc.index = 0; ioctl(fd, VIDIOC_ENUM_FMT, &desc) == 0; ++desc.index) {
        CameraFormat base;
        base.fourcc = (int)desc.pixelformat;
        base.name = FourccToString(base.fourcc);

        v4l2_frmsizeenum fs;
        std::memset(&fs, 0, sizeof(fs));
        fs.pixel_format = desc.pixelformat;
        std::vector<std::pair<int, int> > sizes;
        for (fs.index = 0; ioctl(fd, VIDIOC_ENUM_FRAMESIZES, &fs) == 0; ++fs.index) {
            if (fs.type == V4L2_FRMSIZE_TYPE_DISCRETE) {
                sizes.push_back(std::make_pair((int)fs.discrete.width, (int)fs.discrete.height));
            } else {
                // 连续/步进范围：取最高档 + 常见分辨率
                const int wmin = (int)fs.stepwise.min_width;
                const int wmax = (int)fs.stepwise.max_width;
                const int hmin = (int)fs.stepwise.min_height;
                const int hmax = (int)fs.stepwise.max_height;
                sizes.push_back(std::make_pair(wmax, hmax));
                static const int kCommon[][2] = {{3840, 2160}, {2560, 1440}, {1920, 1080},
                                                 {1280, 720},   {640, 480}};
                for (size_t k = 0; k < sizeof(kCommon) / sizeof(kCommon[0]); ++k) {
                    if (kCommon[k][0] >= wmin && kCommon[k][0] <= wmax && kCommon[k][1] >= hmin &&
                        kCommon[k][1] <= hmax) {
                        sizes.push_back(std::make_pair(kCommon[k][0], kCommon[k][1]));
                    }
                }
            }
        }

        for (size_t s = 0; s < sizes.size(); ++s) {
            bool any = false;
            v4l2_frmivalenum fi;
            std::memset(&fi, 0, sizeof(fi));
            fi.pixel_format = desc.pixelformat;
            fi.width = (uint32_t)sizes[s].first;
            fi.height = (uint32_t)sizes[s].second;
            for (fi.index = 0; ioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, &fi) == 0; ++fi.index) {
                double fps = 0.0;
                if (fi.type == V4L2_FRMIVAL_TYPE_DISCRETE) {
                    if (fi.discrete.numerator > 0) {
                        fps = (double)fi.discrete.denominator / (double)fi.discrete.numerator;
                    }
                } else if (fi.stepwise.min.numerator > 0) {
                    // 步进范围取最高帧率
                    fps = (double)fi.stepwise.min.denominator / (double)fi.stepwise.min.numerator;
                }
                CameraFormat f = base;
                f.width = sizes[s].first;
                f.height = sizes[s].second;
                f.fps = fps;
                AddCameraFormat(formats, f);
                any = true;
                if (fi.type != V4L2_FRMIVAL_TYPE_DISCRETE) break;
            }
            if (!any) {
                CameraFormat f = base;
                f.width = sizes[s].first;
                f.height = sizes[s].second;
                AddCameraFormat(formats, f);
            }
        }
    }
    ::close(fd);
#endif
    return formats;
}

ZoomCapability QueryZoomCapability(int deviceIndex)
{
#ifdef _WIN32
    IAMCameraControl* ctrl = OpenCameraControlByIndex(deviceIndex);
    if (ctrl) {
        long lo = 0;
        long hi = 0;
        long step = 1;
        long def = 0;
        long flags = 0;
        const bool ok = SUCCEEDED(ctrl->GetRange(CameraControl_Zoom, &lo, &hi, &step, &def,
                                                 &flags)) &&
                        hi > lo;
        ctrl->Release();
        if (ok) return MakeZoomCapability(true, lo, hi);
    }
    return MakeZoomCapability(false, 0, 0);
#else
    int vmin = 0;
    int vmax = 0;
    int vstep = 1;
    if (QueryV4l2Zoom(deviceIndex, vmin, vmax, vstep)) {
        return MakeZoomCapability(true, vmin, vmax);
    }
    return MakeZoomCapability(false, 0, 0);
#endif
}

FocusCapability QueryFocusCapability(int deviceIndex)
{
    FocusCapability cap;
#ifdef _WIN32
    IAMCameraControl* ctrl = OpenCameraControlByIndex(deviceIndex);
    if (!ctrl) return cap;
    long lo = 0;
    long hi = 0;
    long step = 1;
    long def = 0;
    long flags = 0;
    if (SUCCEEDED(ctrl->GetRange(CameraControl_Focus, &lo, &hi, &step, &def, &flags)) &&
        hi > lo) {
        cap.supported = true;
        cap.autoSupported = (flags & CameraControl_Flags_Auto) != 0;
        cap.min = (int)lo;
        cap.max = (int)hi;
        cap.step = (int)std::max(1L, step);
        cap.defaultValue = (int)def;
        cap.currentValue = (int)def;
        long cur = 0;
        long curFlags = 0;
        if (SUCCEEDED(ctrl->Get(CameraControl_Focus, &cur, &curFlags))) {
            cap.currentValue = (int)cur;
            cap.currentAuto = (curFlags & CameraControl_Flags_Auto) != 0;
        } else {
            cap.currentAuto = cap.autoSupported;
        }
    }
    ctrl->Release();
#else
    int lo = 0;
    int hi = 0;
    int step = 1;
    int def = 0;
    if (QueryV4l2CtrlRange(deviceIndex, V4L2_CID_FOCUS_ABSOLUTE, lo, hi, step, def)) {
        cap.supported = true;
        cap.min = lo;
        cap.max = hi;
        cap.step = std::max(1, step);
        cap.defaultValue = def;
        cap.currentValue = def;

        int amin = 0;
        int amax = 0;
        int astep = 1;
        int adef = 0;
        cap.autoSupported =
            QueryV4l2CtrlRange(deviceIndex, V4L2_CID_FOCUS_AUTO, amin, amax, astep, adef) &&
            amax >= 1;

        int cur = 0;
        if (GetV4l2Ctrl(deviceIndex, V4L2_CID_FOCUS_ABSOLUTE, cur)) cap.currentValue = cur;
        if (cap.autoSupported) {
            int autoValue = 0;
            if (GetV4l2Ctrl(deviceIndex, V4L2_CID_FOCUS_AUTO, autoValue)) {
                cap.currentAuto = (autoValue != 0);
            }
        }
    }
#endif
    return cap;
}

// -----------------------------------------------------------------------------
// 识别器
// -----------------------------------------------------------------------------
const std::vector<std::string>& AllBarcodeSymbologies()
{
    // 只列当前 zbar 版本确实支持、且设置页用得到的类型；
    // GS1 DataBar 不提供（会在噪声画面上触发 zbar 内部断言刷屏）
    static const std::vector<std::string> kList = {
        "CODE-128", "CODE-39", "CODE-93", "CODABAR", "I2/5",
        "EAN-13",   "EAN-8",   "UPC-A",   "UPC-E",  "QR-Code",
        "PDF417"};
    return kList;
}

#ifdef HAS_ZBAR
// 设置页的条码名称 → zbar 符号枚举
struct SymbologyType
{
    const char* name;
    int type;
};

static const SymbologyType kSymbologyTypes[] = {
    {"CODE-128", ZBAR_SCOPE ZBAR_CODE128}, {"CODE-39", ZBAR_SCOPE ZBAR_CODE39},
    {"CODE-93", ZBAR_SCOPE ZBAR_CODE93},   {"CODABAR", ZBAR_SCOPE ZBAR_CODABAR},
    {"I2/5", ZBAR_SCOPE ZBAR_I25},         {"EAN-13", ZBAR_SCOPE ZBAR_EAN13},
    {"EAN-8", ZBAR_SCOPE ZBAR_EAN8},       {"UPC-A", ZBAR_SCOPE ZBAR_UPCA},
    {"UPC-E", ZBAR_SCOPE ZBAR_UPCE},       {"QR-Code", ZBAR_SCOPE ZBAR_QRCODE},
    {"PDF417", ZBAR_SCOPE ZBAR_PDF417}};

static int ZbarTypeByName(const std::string& name)
{
    for (size_t i = 0; i < sizeof(kSymbologyTypes) / sizeof(kSymbologyTypes[0]); ++i) {
        if (name == kSymbologyTypes[i].name) return kSymbologyTypes[i].type;
    }
    return 0;
}

// 创建一个配置好的 ZBar 扫描器：并行识别时每个线程各用一个，避免共享状态
static ZBAR_SCOPE zbar_image_scanner_t* CreateZbarScanner(
    const std::vector<std::string>& enabled)
{
    ZBAR_SCOPE zbar_image_scanner_t* scanner = ZBAR_SCOPE zbar_image_scanner_create();
    if (!scanner) return nullptr;
    // 先全部关闭，再按设置逐个打开（ZBAR_NONE 表示作用于所有符号类型）
    ZBAR_SCOPE zbar_image_scanner_set_config(scanner, ZBAR_SCOPE ZBAR_NONE,
                                             ZBAR_SCOPE ZBAR_CFG_ENABLE, 0);
    for (size_t i = 0; i < enabled.size(); ++i) {
        const int type = ZbarTypeByName(enabled[i]);
        if (type != 0) {
            ZBAR_SCOPE zbar_image_scanner_set_config(
                scanner, (ZBAR_SCOPE zbar_symbol_type_t)type, ZBAR_SCOPE ZBAR_CFG_ENABLE, 1);
        }
    }
    // 不要设 X/Y_DENSITY：抽行会明显降低二维码识别率
    return scanner;
}
#endif

CodeScanner::CodeScanner()
{
    if (symbologies_.empty()) symbologies_ = AllBarcodeSymbologies();
#ifdef HAS_ZBAR
    zbar_ = CreateZbarScanner(symbologies_);
#endif
}

CodeScanner::~CodeScanner()
{
#ifdef HAS_ZBAR
    if (zbar_) ZBAR_SCOPE zbar_image_scanner_destroy(zbar_);
#endif
}

void CodeScanner::SetRoi(float wRatio, float hRatio)
{
    roiW_ = std::max(0.2f, std::min(1.0f, wRatio));
    roiH_ = std::max(0.2f, std::min(1.0f, hRatio));
}

void CodeScanner::SetSymbologies(const std::vector<std::string>& names)
{
    // 空列表 = 全部；同时过滤设置文件里可能残留的未知名称
    const std::vector<std::string>& all = AllBarcodeSymbologies();
    std::vector<std::string> filtered;
    if (names.empty()) {
        filtered = all;
    } else {
        for (size_t i = 0; i < names.size(); ++i) {
            if (std::find(all.begin(), all.end(), names[i]) != all.end()) {
                filtered.push_back(names[i]);
            }
        }
        if (filtered.empty()) filtered = all;
    }
    symbologies_.swap(filtered);
#ifdef HAS_ZBAR
    if (zbar_) ZBAR_SCOPE zbar_image_scanner_destroy(zbar_);
    zbar_ = CreateZbarScanner(symbologies_);
#endif
}

bool CodeScanner::HasZbar() const
{
#ifdef HAS_ZBAR
    return zbar_ != nullptr;
#else
    return false;
#endif
}

bool CodeScanner::HasQrFallback() const
{
#ifdef HAS_CV_QR
    return true;
#else
    return false;
#endif
}

#ifdef HAS_ZBAR
// 一维码可信度过滤：checksum 通过只能说明“可能是真码”，斜扫 / 运动模糊的帧上
// 仍会偶发把长码误读成一两个字符的脏结果（实测出现过 CODE-128 只解出 "!"）。
// 真实条码不会这么短，一维码短于 4 个字符或全是标点的直接丢弃。
static bool PlausibleLinearCode(const Detection& d)
{
    if (d.type != "CODE-128" && d.type != "CODE-39" && d.type != "CODE-93" &&
        d.type != "I2/5" && d.type != "CODABAR") {
        return true; // EAN / UPC 长度由编码规则保证，二维码也有自身校验
    }
    if (d.data.size() < 4) return false;
    for (size_t i = 0; i < d.data.size(); ++i) {
        if (std::isalnum((unsigned char)d.data[i])) return true;
    }
    return false;
}

// 多方向扫描会得到同一码的重复结果：框重叠且内容相同的只保留框大的一个
static void MergeSameCode(std::vector<Detection>& results)
{
    for (size_t i = 0; i < results.size(); ++i) {
        for (size_t j = i + 1; j < results.size();) {
            if (results[i].type != results[j].type || results[i].data != results[j].data) {
                ++j;
                continue;
            }
            const cv::Rect a = cv::boundingRect(results[i].pts);
            const cv::Rect b = cv::boundingRect(results[j].pts);
            const cv::Rect overlap = a & b;
            const int minArea = std::min(a.area(), b.area());
            if (minArea > 0 && overlap.area() * 2 >= minArea) {
                if (b.area() > a.area()) results[i].pts = results[j].pts;
                results.erase(results.begin() + (long)j);
                continue;
            }
            ++j;
        }
    }
}

// 用指定扫描器扫一张灰度图（并行识别时每个线程用自己的扫描器）
static void ScanZbarWith(ZBAR_SCOPE zbar_image_scanner_t* scanner, const cv::Mat& gray,
                         std::vector<Detection>& out)
{
    if (!scanner || gray.empty() || !gray.isContinuous()) return;

    ZBAR_SCOPE zbar_image_t* img = ZBAR_SCOPE zbar_image_create();
    if (!img) return;
    ZBAR_SCOPE zbar_image_set_format(img, 0x30303859UL); // 'Y800'
    ZBAR_SCOPE zbar_image_set_size(img, (unsigned)gray.cols, (unsigned)gray.rows);
    ZBAR_SCOPE zbar_image_set_data(img, (const void*)gray.data, (unsigned long)gray.total(), nullptr);

    int n = ZBAR_SCOPE zbar_scan_image(scanner, img);
    if (n > 0) {
        const ZBAR_SCOPE zbar_symbol_t* sym = ZBAR_SCOPE zbar_image_first_symbol(img);
        for (; sym; sym = ZBAR_SCOPE zbar_symbol_next(sym)) {
            Detection d;
            const char* type =
                ZBAR_SCOPE zbar_get_symbol_name(ZBAR_SCOPE zbar_symbol_get_type(sym));
            d.type = type ? type : "UNKNOWN";
            const char* data = ZBAR_SCOPE zbar_symbol_get_data(sym);
            const unsigned int len = ZBAR_SCOPE zbar_symbol_get_data_length(sym);
            if (data && len > 0) d.data.assign(data, data + len);

            const unsigned int loc = ZBAR_SCOPE zbar_symbol_get_loc_size(sym);
            for (unsigned int i = 0; i < loc; ++i) {
                d.pts.push_back(cv::Point2f((float)ZBAR_SCOPE zbar_symbol_get_loc_x(sym, i),
                                            (float)ZBAR_SCOPE zbar_symbol_get_loc_y(sym, i)));
            }
            out.push_back(d);
        }
    }
    ZBAR_SCOPE zbar_image_destroy(img);
}

#endif // HAS_ZBAR

#ifdef HAS_ZBAR
// 任意角度旋转扫描得到的坐标映射回原图（invM 为旋转矩阵的逆）
static void MapAffineResults(std::vector<Detection>& results, const cv::Mat& invM)
{
    for (size_t i = 0; i < results.size(); ++i) {
        for (size_t k = 0; k < results[i].pts.size(); ++k) {
            const float x = results[i].pts[k].x;
            const float y = results[i].pts[k].y;
            results[i].pts[k].x = (float)(invM.at<double>(0, 0) * x + invM.at<double>(0, 1) * y +
                                          invM.at<double>(0, 2));
            results[i].pts[k].y = (float)(invM.at<double>(1, 0) * x + invM.at<double>(1, 1) * y +
                                          invM.at<double>(1, 2));
        }
    }
}

// ZBar 对一维码给出的定位点经常是一条线甚至两端的几个点，直接
// boundingRect 会画出很大的斜框。这里用识别点连线当条码长轴，再用局部梯度
// 剖面估计条码厚度，生成贴合条码的旋转四角框。
static void RefineDetectionBox(const cv::Mat& gray, Detection& d)
{
    if (d.pts.empty()) return;
    // 二维码类本身就有准确的四角，不处理
    if (d.type == "QR-Code" || d.type == "DataMatrix" || d.type == "PDF417" ||
        d.type == "Aztec") {
        return;
    }

    const cv::Rect bb = cv::boundingRect(d.pts);
    // 已经是贴合的四角框就不用再校准
    if (d.pts.size() == 4 && bb.area() > 0 &&
        std::abs(cv::contourArea(d.pts)) > (double)bb.area() * 0.6) {
        return;
    }
    if (d.pts.size() < 2) return;

    // 最远的两个点当作条码长轴的两个端点
    size_t ia = 0;
    size_t ib = 1;
    double best = -1.0;
    for (size_t i = 0; i < d.pts.size(); ++i) {
        for (size_t j = i + 1; j < d.pts.size(); ++j) {
            const cv::Point2f v = d.pts[j] - d.pts[i];
            const double dist2 = (double)v.x * v.x + (double)v.y * v.y;
            if (dist2 > best) {
                best = dist2;
                ia = i;
                ib = j;
            }
        }
    }
    const cv::Point2f a = d.pts[ia];
    const cv::Point2f b = d.pts[ib];
    cv::Point2f dir = b - a;
    const double len = std::sqrt((double)dir.x * dir.x + (double)dir.y * dir.y);
    if (len < 20.0) return;
    dir.x = (float)(dir.x / len);
    dir.y = (float)(dir.y / len);
    const cv::Point2f nrm(-dir.y, dir.x);
    const cv::Point2f mid((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f);

    // 只看条码附近：窗口在长轴两端各留一点余量
    const int halfW = (int)std::min(200.0, std::max(40.0, len * 0.45));
    const int pad = halfW + 24;
    cv::Rect win((int)mid.x - pad, (int)mid.y - pad, pad * 2, pad * 2);
    win &= cv::Rect(0, 0, gray.cols, gray.rows);
    if (win.width < 24 || win.height < 24) return;

    cv::Mat gx;
    cv::Mat gy;
    cv::Mat mag;
    cv::Sobel(gray(win), gx, CV_32F, 1, 0, 3);
    cv::Sobel(gray(win), gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, mag);

    // 沿垂直于长轴的方向逐条取样，得到梯度能量剖面
    const cv::Point2f c(mid.x - win.x, mid.y - win.y);
    const int samples = std::max(8, std::min(64, (int)(len / 4)));
    std::vector<float> prof((size_t)(halfW * 2 + 1), 0.0f);
    for (int t = -halfW; t <= halfW; ++t) {
        double sum = 0.0;
        int cnt = 0;
        for (int s = 0; s < samples; ++s) {
            const float u = (s + 0.5f) / samples - 0.5f;
            const float px = c.x + nrm.x * (float)t + dir.x * (u * (float)len);
            const float py = c.y + nrm.y * (float)t + dir.y * (u * (float)len);
            const int ix = (int)std::lround(px);
            const int iy = (int)std::lround(py);
            if (ix < 0 || iy < 0 || ix >= mag.cols || iy >= mag.rows) continue;
            sum += mag.at<float>(iy, ix);
            ++cnt;
        }
        prof[(size_t)(t + halfW)] = cnt > 0 ? (float)(sum / cnt) : 0.0f;
    }

    // 平滑后取包含中心的一段高梯度带，作为条码厚度
    std::vector<float> sm = prof;
    for (size_t i = 1; i + 1 < prof.size(); ++i) {
        sm[i] = (prof[i - 1] + prof[i] + prof[i + 1]) / 3.0f;
    }
    float maxV = 0.0f;
    for (size_t i = 0; i < sm.size(); ++i) maxV = std::max(maxV, sm[i]);
    if (maxV < 1.0f) return;
    const float thr = maxV * 0.45f;
    int l = halfW;
    int r = halfW;
    while (l > 0 && sm[(size_t)(l - 1)] > thr) --l;
    while (r < halfW * 2 && sm[(size_t)(r + 1)] > thr) ++r;
    int width = r - l + 1;
    if (width < 4) return;
    if (width > (int)len) width = (int)len;

    constexpr float kMargin = 4.0f;
    const float hl = (float)len * 0.5f + kMargin;
    const float hw = (float)width * 0.5f + kMargin;
    const float tc = (float)((l + r) * 0.5) - (float)halfW;
    const cv::Point2f cc(c.x + nrm.x * tc, c.y + nrm.y * tc);
    const cv::Point2f ex(dir.x * hl, dir.y * hl);
    const cv::Point2f ey(nrm.x * hw, nrm.y * hw);
    d.pts.clear();
    d.pts.push_back(
        cv::Point2f(cc.x - ex.x - ey.x + win.x, cc.y - ex.y - ey.y + win.y));
    d.pts.push_back(
        cv::Point2f(cc.x + ex.x - ey.x + win.x, cc.y + ex.y - ey.y + win.y));
    d.pts.push_back(
        cv::Point2f(cc.x + ex.x + ey.x + win.x, cc.y + ex.y + ey.y + win.y));
    d.pts.push_back(
        cv::Point2f(cc.x - ex.x + ey.x + win.x, cc.y - ex.y + ey.y + win.y));
}

#endif

// 在若干旋转角度上并行解码：按完整画布旋转，结果映射回 gray 坐标。
// 4K / 4.7K 帧如果按原分辨率转几十个角度，会把 CPU 和内存带宽占满，
// 连摄像头取帧都抢不到时间；多角度这一层把长边限制在 2560。
static void DecodeRotatedViews(const cv::Mat& gray, const std::vector<double>& angles,
                               const std::vector<std::string>& symbologies,
                               std::vector<Detection>& out)
{
    const int kMaxSweepSide = 2560;
    cv::Mat base = gray;
    double scale = 1.0;
    const int longSide = std::max(gray.cols, gray.rows);
    if (longSide > kMaxSweepSide) {
        scale = (double)kMaxSweepSide / longSide;
        cv::resize(gray, base, cv::Size(), scale, scale, cv::INTER_AREA);
    }

    const cv::Point2f center(base.cols * 0.5f, base.rows * 0.5f);
    const size_t count = angles.size();
    std::vector<std::vector<Detection> > angleHits(count);

    auto runAngle = [&](size_t a) {
        cv::Mat rotatedGray;
        cv::Mat invM;
        const bool noRotate = std::abs(angles[a]) < 1e-6;
        if (noRotate) {
            rotatedGray = base; // 0° 直接扫原图，省一次整图拷贝
        } else {
            cv::Mat rotM = cv::getRotationMatrix2D(center, angles[a], 1.0);
            // 保留完整画布：按旋转后外接矩形扩大输出，避免裁掉画面边缘
            const cv::Point2f corners[4] = {
                cv::Point2f(0.0f, 0.0f),
                cv::Point2f((float)base.cols, 0.0f),
                cv::Point2f((float)base.cols, (float)base.rows),
                cv::Point2f(0.0f, (float)base.rows)};
            double minX = 1e9, minY = 1e9, maxX = -1e9, maxY = -1e9;
            for (int k = 0; k < 4; ++k) {
                const double x = rotM.at<double>(0, 0) * corners[k].x +
                                 rotM.at<double>(0, 1) * corners[k].y + rotM.at<double>(0, 2);
                const double y = rotM.at<double>(1, 0) * corners[k].x +
                                 rotM.at<double>(1, 1) * corners[k].y + rotM.at<double>(1, 2);
                minX = std::min(minX, x);
                minY = std::min(minY, y);
                maxX = std::max(maxX, x);
                maxY = std::max(maxY, y);
            }
            rotM.at<double>(0, 2) -= minX;
            rotM.at<double>(1, 2) -= minY;
            const cv::Size rotSize((int)std::ceil(maxX - minX), (int)std::ceil(maxY - minY));
            cv::warpAffine(base, rotatedGray, rotM, rotSize, cv::INTER_LINEAR,
                           cv::BORDER_CONSTANT, cv::Scalar(255));
            cv::invertAffineTransform(rotM, invM);
        }

        std::vector<Detection> hits;
        ZBAR_SCOPE zbar_image_scanner_t* scanner = CreateZbarScanner(symbologies);
        ScanZbarWith(scanner, rotatedGray, hits);
        if (scanner) ZBAR_SCOPE zbar_image_scanner_destroy(scanner);
        if (hits.empty()) return;

        if (!noRotate) MapAffineResults(hits, invM);
        if (scale < 0.999) {
            const float inv = (float)(1.0 / scale);
            for (size_t i = 0; i < hits.size(); ++i) {
                for (size_t k = 0; k < hits[i].pts.size(); ++k) hits[i].pts[k] *= inv;
            }
        }
        angleHits[a].swap(hits);
    };

    unsigned hw = std::thread::hardware_concurrency();
    // 只占一半核心，给取帧 / MJPG 解码 / 界面留余量
    const size_t budget = std::max<size_t>(1, (size_t)(hw == 0 ? 2 : hw) / 2);
    const size_t workers = std::max<size_t>(1, std::min(count, budget));
    if (workers <= 1) {
        for (size_t a = 0; a < count; ++a) runAngle(a);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(workers);
        for (size_t w = 0; w < workers; ++w) {
            threads.emplace_back([&runAngle, count, w, workers]() {
                for (size_t a = w; a < count; a += workers) runAngle(a);
            });
        }
        for (size_t w = 0; w < workers; ++w) threads[w].join();
    }
    for (size_t a = 0; a < count; ++a) {
        out.insert(out.end(), angleHits[a].begin(), angleHits[a].end());
    }
}

// 倾角列表：不含 0°，每 15° 一档，-90°~60°
// +90° 与 -90° 只差 180°（一张正、一张倒），zbar 能解倒置的一维码，实测冗余
static const std::vector<double>& AllRotateAngles()
{
    static const std::vector<double> kAngles = []() {
        std::vector<double> angles;
        for (int deg = -90; deg < 90; deg += 15) {
            if (deg != 0) angles.push_back((double)deg);
        }
        return angles;
    }();
    return kAngles;
}

// 完整扫描角度：0° 放首位，快速和兜底都在同一轮里扫完
static const std::vector<double>& SweepAngles()
{
    static const std::vector<double> kAngles = []() {
        std::vector<double> angles(1, 0.0);
        const std::vector<double>& tilts = AllRotateAngles();
        angles.insert(angles.end(), tilts.begin(), tilts.end());
        return angles;
    }();
    return kAngles;
}

// 扫描耗时 / 模式 / 结果的日志守卫，函数退出时统一落盘
namespace
{
struct ScanLogGuard
{
    const cv::Mat& img;
    const std::vector<Detection>& out;
    float roiW;
    float roiH;
    std::chrono::steady_clock::time_point t0;

    ScanLogGuard(const cv::Mat& i, const std::vector<Detection>& o, float rw, float rh)
        : img(i), out(o), roiW(rw), roiH(rh), t0(std::chrono::steady_clock::now())
    {
    }

    ~ScanLogGuard()
    {
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        std::string hits;
        for (size_t k = 0; k < out.size(); ++k) {
            hits += " [" + out[k].type + " <" + out[k].data + ">]";
        }
        ScanLog("%dx%d roi=%.2fx%.2f %5.0fms hits=%u%s", img.cols, img.rows, roiW, roiH, ms,
                (unsigned)out.size(), hits.c_str());
    }
};
} // namespace

void CodeScanner::Scan(const cv::Mat& bgrOrGray, std::vector<Detection>& out)
{
    out.clear();
    ScanLogGuard log(bgrOrGray, out, roiW_, roiH_);
#ifdef HAS_ZBAR
    if (zbar_) {
        // 只识别待检区：取画面中心一块，识别坐标最后平移回整帧
        cv::Mat view = bgrOrGray;
        int offX = 0;
        int offY = 0;
        if (roiW_ < 0.999f || roiH_ < 0.999f) {
            const int rw = std::max(1, (int)std::lround(bgrOrGray.cols * roiW_));
            const int rh = std::max(1, (int)std::lround(bgrOrGray.rows * roiH_));
            offX = (bgrOrGray.cols - rw) / 2;
            offY = (bgrOrGray.rows - rh) / 2;
            view = bgrOrGray(cv::Rect(offX, offY, rw, rh));
        }

        cv::Mat gray;
        if (view.channels() == 3) cv::cvtColor(view, gray, cv::COLOR_BGR2GRAY);
        else gray = view;

        // 统一收尾：丢掉空内容、把识别框校准到实际条码区域，再去重，最后映射回整帧坐标
        auto finalize = [&]() {
            out.erase(std::remove_if(out.begin(), out.end(),
                                     [](const Detection& d) {
                                         return d.data.empty() || !PlausibleLinearCode(d);
                                     }),
                      out.end());
            for (size_t i = 0; i < out.size(); ++i) RefineDetectionBox(gray, out[i]);
            MergeSameCode(out);
            if (offX != 0 || offY != 0) {
                for (size_t i = 0; i < out.size(); ++i) {
                    for (size_t k = 0; k < out[i].pts.size(); ++k) {
                        out[i].pts[k].x += (float)offX;
                        out[i].pts[k].y += (float)offY;
                    }
                }
            }
        };

        // 直接在原始灰度上扫：CLAHE + σ=2 锐化会在条线两侧产生振铃，
        // 4K 条线约 2px/模块，二值化后条线粘连，实测命中率 62% → 0，故不做增强。
        DecodeRotatedViews(gray, SweepAngles(), symbologies_, out);
        finalize();
        if (!out.empty()) return;
    }
#endif
#ifdef HAS_CV_QR
    // 用户关闭二维码类型时，不再走 OpenCV 二维码兜底
    if (std::find(symbologies_.begin(), symbologies_.end(), std::string("QR-Code")) !=
        symbologies_.end()) {
        ScanQr(bgrOrGray, out);
    }
#else
    (void)bgrOrGray;
#endif
}

#ifdef HAS_CV_QR
void CodeScanner::ScanQr(const cv::Mat& bgr, std::vector<Detection>& out)
{
    std::vector<std::string> infos;
    std::vector<cv::Point2f> points;
    bool ok = false;
    try {
        ok = qr_.detectAndDecodeMulti(bgr, infos, points);
    } catch (const cv::Exception&) {
        return;
    }
    if (!ok) return;

    for (size_t i = 0; i < infos.size() && i * 4 + 3 < points.size(); ++i) {
        if (infos[i].empty()) continue;
        Detection d;
        d.type = "QR-Code";
        d.data = infos[i];
        for (int k = 0; k < 4; ++k) d.pts.push_back(points[i * 4 + (size_t)k]);

        bool dup = false;
        for (size_t j = 0; j < out.size(); ++j) {
            if (out[j].type == d.type && out[j].data == d.data) dup = true;
        }
        if (!dup) out.push_back(d);
    }
}
#endif

// -----------------------------------------------------------------------------
// 防抖
// -----------------------------------------------------------------------------
long long Debouncer::GapMs(const std::chrono::steady_clock::time_point& now,
                           const std::chrono::steady_clock::time_point& then)
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(now - then).count();
}

// 防抖键：ZBar 对 UPC-A 的命名可能是 UPC-A，也可能按 EAN-13 报（前补 0），
// 统一成一种写法，避免同一个码在两种类型之间来回“重新识别”
static std::string DebounceKey(const Detection& d)
{
    std::string type = d.type;
    std::string data = d.data;
    if (type == "UPC-A" && data.size() == 12) {
        type = "EAN-13";
        data = "0" + data;
    }
    return type + "\x1f" + data;
}

void Debouncer::Update(std::vector<Detection>& results, int resetMs)
{
    const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();

    std::set<std::string> present;
    for (size_t i = 0; i < results.size(); ++i) {
        const std::string key = DebounceKey(results[i]);
        present.insert(key);

        std::map<std::string, SeenInfo>::iterator it = lastSeen_.find(key);
        bool announce = false;
        if (it == lastSeen_.end()) {
            announce = true;
            it = lastSeen_.insert(std::make_pair(key, SeenInfo())).first;
        } else if (!it->second.presentLast &&
                   GapMs(now, it->second.absentSince) > resetMs) {
            // 必须是“离开画面”超过 resetMs，而不是两次识别间隔超过 resetMs：
            // 4K / 多候选识别较慢时间隔会被拉长，不能再把它当成新码
            announce = true;
        }
        results[i].fresh = announce;

        it->second.lastSeen = now;
        it->second.presentLast = true;
    }

    // 本帧没出现的码：记录它开始离开画面的时间
    for (std::map<std::string, SeenInfo>::iterator it = lastSeen_.begin();
         it != lastSeen_.end(); ++it) {
        if (present.find(it->first) != present.end()) continue;
        if (it->second.presentLast) {
            it->second.presentLast = false;
            it->second.absentSince = now;
        }
    }

    const long long keepMs = (long long)resetMs * 2 + 5000;
    for (std::map<std::string, SeenInfo>::iterator it = lastSeen_.begin();
         it != lastSeen_.end();) {
        if (!it->second.presentLast && GapMs(now, it->second.lastSeen) > keepMs) {
            it = lastSeen_.erase(it);
        } else {
            ++it;
        }
    }
}

// 镜头调整期间：只刷新“在场”状态，不判定新码，避免调整结束后整屏码被重复上报
void Debouncer::Touch(std::vector<Detection>& results)
{
    const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    std::set<std::string> present;
    for (size_t i = 0; i < results.size(); ++i) {
        const std::string key = DebounceKey(results[i]);
        present.insert(key);
        SeenInfo& info = lastSeen_[key];
        info.lastSeen = now;
        info.presentLast = true;
        results[i].fresh = false;
    }
    for (std::map<std::string, SeenInfo>::iterator it = lastSeen_.begin();
         it != lastSeen_.end(); ++it) {
        if (present.find(it->first) != present.end()) continue;
        if (it->second.presentLast) {
            it->second.presentLast = false;
            it->second.absentSince = now;
        }
    }
}

// -----------------------------------------------------------------------------
// 后台识别线程
// -----------------------------------------------------------------------------
struct CameraSession::ScanWorker
{
    ScanWorker(CodeScanner* s, bool ocrOn, const std::string& modelDir, float scale, bool multi,
               bool yoloOn = false, const std::string& yoloDir = std::string(), float yoloConf = 0.25f)
        : scanner(s), ocrEnabled(ocrOn), ocrModelDir(modelDir), ocrScale(scale), multiScale(multi),
          yoloEnabled(yoloOn), yoloModelDir(yoloDir), yoloConf(yoloConf)
    {
        ocrStatus = ocrOn ? "加载中…" : "未启用";
        yoloStatus = yoloOn ? "加载中…" : "未启用";
    }
    ~ScanWorker() { Stop(); }

    // 一次采样的结果：同一帧上的条码 + 文字 + 目标
    struct Output
    {
        std::vector<Detection> codes;
        std::vector<OcrLine> lines;
        std::vector<YoloBox> boxes;
        bool manual = false; // 手动触发：结果强制上报
    };

    void Start()
    {
        thread = std::thread(&ScanWorker::Run, this);
    }

    void Stop()
    {
        if (!thread.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv.notify_all();
        thread.join();
    }

    void Submit(const cv::Mat& frame, bool manual = false)
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (stop || busy) return;
        pending = frame;
        pendingManual = manual;
        hasPending = true;
        busy = true;
        cv.notify_one();
    }

    // 后台正在识别时调用方不必再做灰度转换，省掉一次大图处理
    bool Busy()
    {
        std::lock_guard<std::mutex> lk(mtx);
        return busy;
    }

    // 文字识别进度（供界面显示，不让用户干等）
    bool OcrActive() const { return ocrActive.load(); }
    int VoteDone() const { return voteDone.load(); }
    int VoteTotal() const { return voteTotal.load(); }

    bool Take(Output& out)
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (!hasResult) return false;
        out = std::move(result);
        result = Output();
        hasResult = false;
        return true;
    }

    std::string Status()
    {
        std::lock_guard<std::mutex> lk(mtx);
        return ocrStatus;
    }

    std::string YoloStatus()
    {
        std::lock_guard<std::mutex> lk(mtx);
        return yoloStatus;
    }

    // 单帧多尺度识别：原图 / 2x / 5x / 10x 分别放大 + 锐化后各识别一次，取置信度最高的一票。
    // 受引擎检测输入长边上限 3840 约束，折算后重复的倍数自动跳过。
    // 输出的识别框已还原到待检区坐标（未加整帧偏移）。
    void RecognizeMultiScale(const cv::Mat& frame, const cv::Rect& roi,
                             std::vector<OcrLine>& outLines)
    {
        struct Vote
        {
            float scale = 1.0f;
            std::vector<OcrLine> lines;
            double avg = 0.0;
            size_t chars = 0;
        };
        const cv::Mat view = frame(roi);
        const float longSide = (float)std::max(view.cols, view.rows);
        const float candidates[] = {1.0f, 2.0f, 5.0f, 10.0f};
        // 先算有效尺度：受引擎检测输入长边上限 3840 约束，重复的倍数跳过
        std::vector<float> scales;
        for (int i = 0; i < 4; ++i) {
            float s = candidates[i];
            if (longSide > 1.0f && longSide * s > 3840.0f) s = 3840.0f / longSide;
            if (s < 1.0f) s = 1.0f;
            bool dup = false;
            for (size_t k = 0; k < scales.size(); ++k) {
                if (std::fabs(scales[k] - s) < 0.05f) {
                    dup = true;
                    break;
                }
            }
            if (!dup) scales.push_back(s);
        }
        voteTotal = (int)scales.size();
        voteDone = 0;
        std::vector<Vote> votes;
        for (size_t i = 0; i < scales.size(); ++i) {
            const float s = scales[i];

            cv::Mat img;
            if (s > 1.01f) {
                cv::resize(view, img, cv::Size(), s, s, cv::INTER_LANCZOS4);
                // 放大后做非锐化掩模，强化文字边缘（纯软件增强）
                cv::Mat blur;
                cv::Mat sharp;
                const double sigma = std::min(2.0, 1.0 + 0.15 * (double)s);
                cv::GaussianBlur(img, blur, cv::Size(0, 0), sigma);
                cv::addWeighted(img, 1.6, blur, -0.6, 0.0, sharp);
                img = sharp;
            } else {
                img = view;
            }

            Vote v;
            v.scale = s;
            ocr.Recognize(img, v.lines);
            voteDone = (int)i + 1;
            if (v.lines.empty()) continue;
            double sum = 0.0;
            for (size_t k = 0; k < v.lines.size(); ++k) {
                sum += v.lines[k].score;
                v.chars += v.lines[k].text.size();
                for (size_t p = 0; p < v.lines[k].pts.size(); ++p) {
                    v.lines[k].pts[p].x /= s;
                    v.lines[k].pts[p].y /= s;
                }
            }
            v.avg = sum / (double)v.lines.size();
            ScanLog("ocr vote scale=%.2f rows=%zu avg=%.3f chars=%zu", v.scale, v.lines.size(),
                    v.avg, v.chars);
            votes.push_back(std::move(v));
            // 已经有两票、且后一票置信度足够高、行数不减少时，不再跑更慢的放大票；
            // 置信度低时会继续跑完全部有效倍数，以准确为先
            size_t maxRowsSoFar = 0;
            for (size_t k = 0; k < votes.size(); ++k) {
                maxRowsSoFar = std::max(maxRowsSoFar, votes[k].lines.size());
            }
            if (votes.size() >= 2 && votes.back().avg >= 0.96 &&
                votes.back().lines.size() >= maxRowsSoFar) {
                break;
            }
        }
        if (votes.empty()) return;

        // 行数明显偏少的票（只认出一两个字符）不参与比较，避免“少而高分”胜出
        size_t maxRows = 0;
        for (size_t i = 0; i < votes.size(); ++i) {
            maxRows = std::max(maxRows, votes[i].lines.size());
        }
        const size_t minRows = std::max<size_t>(1, (size_t)std::ceil((double)maxRows * 0.6));
        size_t best = 0;
        for (size_t i = 1; i < votes.size(); ++i) {
            if (votes[i].lines.size() < minRows) continue;
            if (votes[best].lines.size() < minRows || votes[i].avg > votes[best].avg ||
                (votes[i].avg == votes[best].avg && votes[i].chars > votes[best].chars)) {
                best = i;
            }
        }
        ScanLog("ocr vote best scale=%.2f rows=%zu avg=%.3f", votes[best].scale,
                votes[best].lines.size(), votes[best].avg);
        outLines = std::move(votes[best].lines);
    }

    void Run()
    {
        if (ocrEnabled) {
            std::string err;
            const bool ok = ocr.Load(ocrModelDir, err);
            std::lock_guard<std::mutex> lk(mtx);
            ocrStatus = ok ? "就绪" : ("不可用：" + err);
        }
        if (yoloEnabled) {
            std::string err;
            const bool ok = yolo.Load(yoloModelDir, err);
            std::lock_guard<std::mutex> lk(mtx);
            yoloStatus = ok ? "就绪" : ("不可用：" + err);
        }

        for (;;) {
            cv::Mat frame;
            bool manual = false;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [this]() { return stop || hasPending; });
                if (stop) return;
                frame = pending;
                manual = pendingManual;
                pending = cv::Mat();
                hasPending = false;
                pendingManual = false;
            }

            Output out;
            out.manual = manual;
            cv::Mat gray;
            if (frame.channels() == 3) cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
            else gray = frame;

            // 同一帧：先扫条码，再识别待检区里的文字
            scanner->Scan(gray, out.codes);
            if (ocrEnabled && ocr.Ready()) {
                ocrActive = true;
                voteTotal = 1;
                voteDone = 0;
                const int w = frame.cols;
                const int h = frame.rows;
                const int rw = std::max(1, (int)std::lround(w * kInspectionRoiWidth));
                const int rh = std::max(1, (int)std::lround(h * kInspectionRoiHeight));
                const int offX = (w - rw) / 2;
                const int offY = (h - rh) / 2;
                const cv::Rect roi(offX, offY, rw, rh);
                float usedScale = 1.0f;
                if (multiScale) {
                    RecognizeMultiScale(frame, roi, out.lines);
                } else {
                    cv::Mat view = frame(roi);
                    cv::Mat scaled;
                    if (ocrScale < 0.999f) {
                        cv::resize(view, scaled, cv::Size(), ocrScale, ocrScale, cv::INTER_AREA);
                        view = scaled;
                        usedScale = ocrScale;
                    } else if (ocrScale > 1.001f) {
                        // 放大后再识别：小字占更多像素（代价是更慢）
                        cv::resize(view, scaled, cv::Size(), ocrScale, ocrScale, cv::INTER_CUBIC);
                        view = scaled;
                        usedScale = ocrScale;
                    }
                    ocr.Recognize(view, out.lines);
                    voteDone = 1;
                }
                // 识别框换算回整帧坐标（截图标注用）
                for (size_t i = 0; i < out.lines.size(); ++i) {
                    for (size_t k = 0; k < out.lines[i].pts.size(); ++k) {
                        out.lines[i].pts[k].x = out.lines[i].pts[k].x / usedScale + (float)offX;
                        out.lines[i].pts[k].y = out.lines[i].pts[k].y / usedScale + (float)offY;
                    }
                }
                ocrActive = false;
            }

            // 目标检测走整帧：工件可能落在待检区之外，裁剪反而会漏检
            if (yoloEnabled && yolo.Ready()) {
                yolo.Detect(frame, yoloConf, out.boxes);
            }

            std::lock_guard<std::mutex> lk(mtx);
            result = std::move(out);
            hasResult = true;
            busy = false;
        }
    }

    CodeScanner* scanner;
    OcrEngine ocr;
    YoloEngine yolo;
    bool ocrEnabled = false;
    bool multiScale = true;
    std::atomic<bool> ocrActive{false};
    std::atomic<int> voteDone{0};
    std::atomic<int> voteTotal{0};
    std::string ocrModelDir;
    float ocrScale = 1.0f;
    std::string ocrStatus = "未启用";
    bool yoloEnabled = false;
    std::string yoloModelDir;
    float yoloConf = 0.25f;
    std::string yoloStatus = "未启用";

    std::thread thread;
    std::mutex mtx;
    std::condition_variable cv;
    cv::Mat pending;
    Output result;
    bool hasPending = false;
    bool pendingManual = false;
    bool hasResult = false;
    bool busy = false;
    bool stop = false;
};

// -----------------------------------------------------------------------------
// 摄像头打开
// -----------------------------------------------------------------------------
bool OpenCameraStream(cv::VideoCapture& cap, int index, const CameraConfig& cfg, std::string& err,
                      std::string* actualDesc)
{
#ifdef _WIN32
    const int backend = cv::CAP_DSHOW;
#else
    const int backend = cv::CAP_V4L2;
#endif

    // 用界面选中的采集格式打开；未指定时默认 MJPG
    const int wantFourcc =
        cfg.fourcc != 0 ? cfg.fourcc : (int)cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
    std::vector<int> params;
    params.push_back(cv::CAP_PROP_FRAME_WIDTH);
    params.push_back(cfg.width);
    params.push_back(cv::CAP_PROP_FRAME_HEIGHT);
    params.push_back(cfg.height);
    params.push_back(cv::CAP_PROP_FOURCC);
    params.push_back(wantFourcc);
    params.push_back(cv::CAP_PROP_FPS);
    params.push_back(cfg.fps);

    if (!cap.open(index, backend, params)) {
        err = "打开摄像头索引 " + std::to_string(index) + " 失败";
        return false;
    }

    int fourcc = (int)cap.get(cv::CAP_PROP_FOURCC);
    if (fourcc != wantFourcc) {
        // 个别后端不认参数列表，退回逐个设置再试一次
        cap.set(cv::CAP_PROP_FRAME_WIDTH, (double)cfg.width);
        cap.set(cv::CAP_PROP_FRAME_HEIGHT, (double)cfg.height);
        cap.set(cv::CAP_PROP_FOURCC, (double)wantFourcc);
        cap.set(cv::CAP_PROP_FPS, (double)cfg.fps);
        fourcc = (int)cap.get(cv::CAP_PROP_FOURCC);
    }
#ifndef _WIN32
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
#endif

    if (actualDesc) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%dx%d %s", (int)cap.get(cv::CAP_PROP_FRAME_WIDTH),
                      (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT), FourccToString(fourcc).c_str());
        *actualDesc = buf;
    }
    err.clear();
    return true;
}

// -----------------------------------------------------------------------------
// 会话
// -----------------------------------------------------------------------------
CameraSession::~CameraSession()
{
    Close();
}

void CameraSession::InitCameraControls(int index)
{
    ReleaseCameraControls();
    hwZoomSupported_ = false;
    hwZoomActive_ = false;
    hwZoomIndex_ = index;
    hwZoomMin_ = 0;
    hwZoomMax_ = 0;
    hwZoomStep_ = 1;
    zoomCap_ = MakeZoomCapability(false, 0, 0); // 默认数字变焦
    focusCap_ = FocusCapability();
    focusAuto_ = false;
    focusValue_ = 0;

#ifdef _WIN32
    IAMCameraControl* ctrl = OpenCameraControlByIndex(index);
    if (!ctrl) return;
    bool keep = false;
    long flags = 0;
    long def = 0;
    if (SUCCEEDED(ctrl->GetRange(CameraControl_Zoom, &hwZoomMin_, &hwZoomMax_, &hwZoomStep_,
                                 &def, &flags)) &&
        hwZoomMax_ > hwZoomMin_) {
        hwZoomSupported_ = true;
        zoomCap_ = MakeZoomCapability(true, hwZoomMin_, hwZoomMax_);
        keep = true;
    }

    long flo = 0;
    long fhi = 0;
    long fstep = 1;
    long fdef = 0;
    long fflags = 0;
    if (SUCCEEDED(ctrl->GetRange(CameraControl_Focus, &flo, &fhi, &fstep, &fdef, &fflags)) &&
        fhi > flo) {
        focusCap_.supported = true;
        focusCap_.autoSupported = (fflags & CameraControl_Flags_Auto) != 0;
        focusCap_.min = (int)flo;
        focusCap_.max = (int)fhi;
        focusCap_.step = (int)std::max(1L, fstep);
        focusCap_.defaultValue = (int)fdef;
        focusCap_.currentValue = (int)fdef;
        long cur = 0;
        long curFlags = 0;
        if (SUCCEEDED(ctrl->Get(CameraControl_Focus, &cur, &curFlags))) {
            focusCap_.currentValue = (int)cur;
            focusCap_.currentAuto = (curFlags & CameraControl_Flags_Auto) != 0;
        } else {
            focusCap_.currentAuto = focusCap_.autoSupported;
        }
        focusAuto_ = focusCap_.currentAuto;
        focusValue_ = focusCap_.currentValue;
        keep = true;
    }
    if (keep) {
        hwCtrl_ = ctrl;
    } else {
        ctrl->Release();
    }
#else
    int vmin = 0;
    int vmax = 0;
    int vstep = 1;
    if (QueryV4l2Zoom(index, vmin, vmax, vstep)) {
        hwZoomMin_ = vmin;
        hwZoomMax_ = vmax;
        hwZoomStep_ = vstep;
        hwZoomSupported_ = true;
        zoomCap_ = MakeZoomCapability(true, hwZoomMin_, hwZoomMax_);
    }

    int flo = 0;
    int fhi = 0;
    int fstep = 1;
    int fdef = 0;
    if (QueryV4l2CtrlRange(index, V4L2_CID_FOCUS_ABSOLUTE, flo, fhi, fstep, fdef)) {
        focusCap_.supported = true;
        focusCap_.min = flo;
        focusCap_.max = fhi;
        focusCap_.step = std::max(1, fstep);
        focusCap_.defaultValue = fdef;
        focusCap_.currentValue = fdef;

        int amin = 0;
        int amax = 0;
        int astep = 1;
        int adef = 0;
        focusCap_.autoSupported =
            QueryV4l2CtrlRange(index, V4L2_CID_FOCUS_AUTO, amin, amax, astep, adef) && amax >= 1;

        int cur = 0;
        if (GetV4l2Ctrl(index, V4L2_CID_FOCUS_ABSOLUTE, cur)) {
            focusCap_.currentValue = cur;
        }
        if (focusCap_.autoSupported) {
            int autoValue = 0;
            if (GetV4l2Ctrl(index, V4L2_CID_FOCUS_AUTO, autoValue)) {
                focusCap_.currentAuto = (autoValue != 0);
            }
        }
        focusAuto_ = focusCap_.currentAuto;
        focusValue_ = focusCap_.currentValue;
    }
#endif
}

void CameraSession::ReleaseCameraControls()
{
#ifdef _WIN32
    if (hwCtrl_) {
        static_cast<IAMCameraControl*>(hwCtrl_)->Release();
        hwCtrl_ = nullptr;
    }
#endif
    hwZoomActive_ = false;
}

void CameraSession::SetZoom(float zoom)
{
    // 用户手动调变焦：自动变焦立即让位，保持用户设置
    if (autoZoom_) SetAutoZoom(false);
    ApplyZoom(zoom);
}

// 真正把变焦应用到设备；返回硬件设置是否成功（失败时由 Poll 做数字裁剪）
bool CameraSession::ApplyZoom(float zoom)
{
    // 按设备实际能力限制范围（硬件范围或数字变焦 1x–4x）
    const float lo = zoomCap_.min;
    const float hi = zoomCap_.max > lo ? zoomCap_.max : lo;
    zoom_ = zoom < lo ? lo : (zoom > hi ? hi : zoom);
    hwZoomActive_ = false;
    if (!hwZoomSupported_ || hwZoomMax_ <= hwZoomMin_) return false;

    // 把可选倍数线性映射到硬件变焦范围
    const float span = (hi - lo) > 0.0001f ? (hi - lo) : 1.0f;
    long value = hwZoomMin_ + (long)((hwZoomMax_ - hwZoomMin_) * (zoom_ - lo) / span);
    if (hwZoomStep_ > 1) {
        value = hwZoomMin_ + ((value - hwZoomMin_) / hwZoomStep_) * hwZoomStep_;
    }
    if (value > hwZoomMax_) value = hwZoomMax_;
    if (value < hwZoomMin_) value = hwZoomMin_;

    bool applied = false;
#ifdef _WIN32
    if (IAMCameraControl* ctrl = static_cast<IAMCameraControl*>(hwCtrl_)) {
        applied = SUCCEEDED(ctrl->Set(CameraControl_Zoom, value, CameraControl_Flags_Manual));
    }
#else
    applied = ApplyV4l2Zoom(hwZoomIndex_, (int)value);
#endif
    // 硬件设置失败则退回软件裁剪（Poll 中按 zoom_ 裁剪）
    hwZoomActive_ = applied && zoom_ > 1.001f;
    return applied;
}

void CameraSession::SetFocusAuto(bool autoMode)
{
    // 用户手动切硬件自动对焦：自动对焦立即让位
    if (autoFocus_) SetAutoFocus(false);
    ApplyFocusAuto(autoMode);
}

void CameraSession::ApplyFocusAuto(bool autoMode)
{
    if (!focusCap_.supported) return;
    focusAuto_ = autoMode && focusCap_.autoSupported;
#ifdef _WIN32
    if (IAMCameraControl* ctrl = static_cast<IAMCameraControl*>(hwCtrl_)) {
        ctrl->Set(CameraControl_Focus, (long)focusValue_,
                  focusAuto_ ? CameraControl_Flags_Auto : CameraControl_Flags_Manual);
    }
#else
    if (focusCap_.autoSupported) {
        SetV4l2Ctrl(hwZoomIndex_, V4L2_CID_FOCUS_AUTO, focusAuto_ ? 1 : 0);
    }
#endif
}

void CameraSession::SetFocus(int value)
{
    // 用户手动调对焦：自动对焦立即让位
    if (autoFocus_) SetAutoFocus(false);
    ApplyFocus(value);
}

void CameraSession::ApplyFocus(int value)
{
    if (!focusCap_.supported) return;
    if (value < focusCap_.min) value = focusCap_.min;
    if (value > focusCap_.max) value = focusCap_.max;
    focusValue_ = value;
    focusAuto_ = false;
#ifdef _WIN32
    if (IAMCameraControl* ctrl = static_cast<IAMCameraControl*>(hwCtrl_)) {
        ctrl->Set(CameraControl_Focus, (long)focusValue_, CameraControl_Flags_Manual);
    }
#else
    SetV4l2Ctrl(hwZoomIndex_, V4L2_CID_FOCUS_AUTO, 0);
    SetV4l2Ctrl(hwZoomIndex_, V4L2_CID_FOCUS_ABSOLUTE, focusValue_);
#endif
}

bool CameraSession::Open(int index, const CameraConfig& cfg, std::string& err)
{
    Close();
    std::string desc;
    if (!OpenCameraStream(cap_, index, cfg, err, &desc)) return false;

    InitCameraControls(index);

    opened_ = true;
    desc_ = desc;
    scanner_.SetRoi(kInspectionRoiWidth, kInspectionRoiHeight); // 与检测页的待检区取景框一致
    worker_ = new ScanWorker(&scanner_, ocrEnabled_, ocrModelDir_, ocrScale_, ocrMultiScale_,
                             yoloEnabled_, yoloModelDir_, yoloConf_);
    worker_->Start();
    // 手动识别：独立扫描器 + 独立线程，和自动识别互不排队
    manualScanner_.SetRoi(kInspectionRoiWidth, kInspectionRoiHeight);
    manualWorker_ = new ScanWorker(&manualScanner_, ocrEnabled_, ocrModelDir_, ocrScale_, ocrMultiScale_,
                                   yoloEnabled_, yoloModelDir_, yoloConf_);
    manualWorker_->Start();

    frameNo_ = 0;
    statFrames_ = 0;
    fps_ = 0.0;
    statTime_ = std::chrono::steady_clock::now();
    lost_ = false;
    hadDetection_ = false;
    lastSubmit_ = std::chrono::steady_clock::time_point();
    ocrLines_.clear();
    yoloBoxes_.clear();
    sceneThumb_ = SceneRef();
    autoThumb_ = SceneRef();
    manualThumb_ = SceneRef();
    lastTextTime_ = std::chrono::steady_clock::time_point();
    textAbsent_ = false;
    results_.clear();
    history_.clear();
    newEvents_.clear();
    debouncer_.Reset();
    return true;
}

bool CameraSession::OpenFile(const std::string& path, std::string& err)
{
    Close();
    if (!cap_.open(path, cv::CAP_ANY) || !cap_.isOpened()) {
        err = "无法打开输入文件: " + path;
        return false;
    }
    ReleaseCameraControls();
    hwZoomSupported_ = false;
    hwZoomActive_ = false;

    opened_ = true;
    desc_ = path;
    scanner_.SetRoi(1.0f, 1.0f); // 文件 / 回放不限制待检区
    manualScanner_.SetRoi(1.0f, 1.0f);
    worker_ = new ScanWorker(&scanner_, false, std::string(), 1.0f, false); // 文件模式不做文字识别
    worker_->Start();
    manualWorker_ = new ScanWorker(&manualScanner_, false, std::string(), 1.0f, false);
    manualWorker_->Start();

    frameNo_ = 0;
    statFrames_ = 0;
    fps_ = 0.0;
    statTime_ = std::chrono::steady_clock::now();
    lost_ = false;
    hadDetection_ = false;
    lastSubmit_ = std::chrono::steady_clock::time_point();
    ocrLines_.clear();
    yoloBoxes_.clear();
    sceneThumb_ = SceneRef();
    autoThumb_ = SceneRef();
    manualThumb_ = SceneRef();
    lastTextTime_ = std::chrono::steady_clock::time_point();
    textAbsent_ = false;
    results_.clear();
    history_.clear();
    newEvents_.clear();
    debouncer_.Reset();
    return true;
}

void CameraSession::Close()
{
    if (worker_) {
        worker_->Stop();
        delete worker_;
        worker_ = nullptr;
    }
    if (manualWorker_) {
        manualWorker_->Stop();
        delete manualWorker_;
        manualWorker_ = nullptr;
    }
    if (cap_.isOpened()) cap_.release();
    ReleaseCameraControls();
    hwZoomSupported_ = false;
    opened_ = false;
    results_.clear();
    ocrLines_.clear();
    yoloBoxes_.clear();
    sceneThumb_ = SceneRef();
    autoThumb_ = SceneRef();
    manualThumb_ = SceneRef();
    lastTextTime_ = std::chrono::steady_clock::time_point();
    textAbsent_ = false;
    manualRequest_ = false;
    manualInFlight_ = false;
    analysisPaused_ = false;
    lost_ = false;
    ResetAutoOptics(); // 文件 / 回放模式与重新打开设备时不保留自动状态
}

bool CameraSession::Poll(cv::Mat& frame)
{
    if (!opened_) return false;
    if (!cap_.read(frame) || frame.empty()) {
        lost_ = true;
        return false;
    }
    lost_ = false;

    // 数字变焦：中心裁剪（硬件变焦生效时不裁剪）
    if (!hwZoomActive_ && zoom_ > 1.001f) {
        const int w = frame.cols;
        const int h = frame.rows;
        int cw = (int)(w / zoom_);
        int ch = (int)(h / zoom_);
        if (cw < 2) cw = 2;
        if (ch < 2) ch = 2;
        const cv::Rect roi((w - cw) / 2, (h - ch) / 2, cw, ch);
        frame = frame(roi).clone();
    }

    // 自动变焦 / 自动对焦：暂停与结束期间不推进
    if ((autoZoom_ || autoFocus_ || autoRestart_) && !analysisPaused_) StepAutoOptics(frame);
    if (autoNeedLockThumb_) {
        // 镜头刚锁定：等画面稳定（曝光 / 对焦收敛）后再采基线，避免基线偏高
        const long long settleMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now() - autoLastScanEnd_)
                                       .count();
        if (settleMs >= 300) {
            autoNeedLockThumb_ = false;
            autoLockThumb_ = MakeSceneRef(frame);
            const double lockSharp = SharpnessScore(frame, nullptr);
            if (lockSharp > 0.0) autoBaseline_ = lockSharp;
        }
    }

    ++frameNo_;
    ++statFrames_;

    SubmitIfNeeded(frame);
    CollectResults();

    const std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    const double dt =
        std::chrono::duration_cast<std::chrono::duration<double> >(now - statTime_).count();
    if (dt >= 1.0) {
        fps_ = statFrames_ / dt;
        statFrames_ = 0;
        statTime_ = now;
    }
    return true;
}

void CameraSession::SetOcr(bool enabled, const std::string& modelDir, float scale)
{
    ocrEnabled_ = enabled;
    ocrModelDir_ = modelDir;
    // 0.25~1.0 = 缩小识别，1.0~2.0 = 放大后再识别
    ocrScale_ = std::max(0.25f, std::min(2.0f, scale));
}

std::string CameraSession::OcrStatus() const
{
    if (!ocrEnabled_) return "未启用";
    if (!worker_) return "未启动";
    return worker_->Status();
}

void CameraSession::SetYolo(bool enabled, const std::string& modelDir, float conf)
{
    yoloEnabled_ = enabled;
    yoloModelDir_ = modelDir;
    yoloConf_ = std::max(0.05f, std::min(0.95f, conf));
}

std::string CameraSession::YoloStatus() const
{
    if (!yoloEnabled_) return "未启用";
    if (!worker_) return "未启动";
    return worker_->YoloStatus();
}

bool CameraSession::OcrBusy() const
{
    return worker_ && worker_->OcrActive();
}

int CameraSession::OcrVoteDone() const
{
    return worker_ ? worker_->VoteDone() : 0;
}

int CameraSession::OcrVoteTotal() const
{
    return worker_ ? worker_->VoteTotal() : 0;
}

bool CameraSession::ScanBusy() const
{
    return worker_ && worker_->Busy();
}

// 画面指纹：待检区按 32x32 分块，每块去均值（抵消整体曝光变化）。
// 空白块只记范数不存像素，省内存；比对时它照样参与“有没有东西”的判断。
static const int kSceneBlockSize = 32;
static const double kSceneBlockTexture = 10.0; // 块内标准差低于这个值算空白背景

static SceneRef MakeSceneRef(const cv::Mat& frame)
{
    SceneRef ref;
    const int w = frame.cols;
    const int h = frame.rows;
    if (w < 16 || h < 16) return ref;
    const int rw = std::max(8, (int)std::lround(w * kInspectionRoiWidth));
    const int rh = std::max(8, (int)std::lround(h * kInspectionRoiHeight));
    const cv::Rect roi((w - rw) / 2, (h - rh) / 2, rw, rh);
    cv::Mat gray;
    if (frame.channels() == 1) gray = frame(roi);
    else cv::cvtColor(frame(roi), gray, cv::COLOR_BGR2GRAY);
    cv::Mat f;
    gray.convertTo(f, CV_32F);
    ref.size = f.size();
    const double flat = kSceneBlockSize * kSceneBlockTexture;
    for (int y = 0; y + kSceneBlockSize <= f.rows; y += kSceneBlockSize) {
        for (int x = 0; x + kSceneBlockSize <= f.cols; x += kSceneBlockSize) {
            cv::Mat b = f(cv::Rect(x, y, kSceneBlockSize, kSceneBlockSize)).clone();
            b -= cv::mean(b)[0];
            const double n = cv::norm(b);
            ref.norms.push_back(n);
            ref.blocks.push_back(n >= flat ? b : cv::Mat());
        }
    }
    return ref;
}

// 两幅指纹的差异，0 = 完全一致，越大越不像。
// 两条判据取大值：
// 1) 两边都有纹理的块，逐块算归一化互相关，取最差 10% 分位（1 - 相关系数）。
//    不取"最差的一块"：线缆边缘那些块的标准差本来就在门限附近晃，
//    差半个像素、来点噪声就会翻进翻出，取最大值等于永远判成"画面变了"。
// 2) 过半纹理块出现或消失 -> 直接算 1.0，覆盖工件被拿走 / 放上来的情况。
static double SceneDiff(const SceneRef& a, const SceneRef& b)
{
    if (a.empty() || b.empty() || a.size != b.size || a.norms.size() != b.norms.size()) return 2.0;
    const double flat = kSceneBlockSize * kSceneBlockTexture;
    std::vector<double> diffs;
    int textured = 0, flipped = 0;
    for (size_t i = 0; i < a.norms.size(); ++i) {
        const bool ta = a.norms[i] >= flat;
        const bool tb = b.norms[i] >= flat;
        if (!ta && !tb) continue; // 两边都是空白桌面，不参与判定
        ++textured;
        if (ta != tb) { ++flipped; continue; }
        const double denom = a.norms[i] * b.norms[i];
        const double corr = denom > 1e-6 ? a.blocks[i].dot(b.blocks[i]) / denom : 0.0;
        diffs.push_back(1.0 - corr);
    }
    if (textured == 0) return 0.0; // 两边都是空画面
    if (flipped * 2 >= textured) return 1.0;
    if (diffs.empty()) return 0.0;
    std::sort(diffs.begin(), diffs.end());
    const size_t idx = std::min(diffs.size() - 1, (size_t)(diffs.size() * 0.90));
    return diffs[idx];
}

static const double kSceneChangeDiff = 0.40; // 画面变化阈值（实测同一目标 <0.10，挪 3 像素 0.46，换目标 1.0）

// -----------------------------------------------------------------------------
// 自动变焦 / 自动对焦
// -----------------------------------------------------------------------------
// 待检区矩形（取景框、条码与文字识别、清晰度评估共用同一块）
static cv::Rect InspectionRoiRect(int w, int h)
{
    const int rw = std::max(8, (int)std::lround(w * kInspectionRoiWidth));
    const int rh = std::max(8, (int)std::lround(h * kInspectionRoiHeight));
    return cv::Rect((w - rw) / 2, (h - rh) / 2, rw, rh);
}

// 中位数（空列表返回 -1）
static double Median(std::vector<double> v)
{
    if (v.empty()) return -1.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) * 0.5;
}

// 围绕 bestValue 生成细扫候选（两侧各 2 档），落在 [lo, hi] 内且不与 bestValue 重复
static std::vector<float> FineCandidates(float bestValue, float step, float lo, float hi)
{
    std::vector<float> out;
    const float offs[4] = {-2.0f, -1.0f, 1.0f, 2.0f};
    for (int i = 0; i < 4; ++i) {
        float v = bestValue + offs[i] * step;
        if (v < lo) v = lo;
        if (v > hi) v = hi;
        if (std::fabs(v - bestValue) < 0.0005f) continue;
        bool dup = false;
        for (size_t k = 0; k < out.size(); ++k) {
            if (std::fabs(out[k] - v) < 0.0005f) {
                dup = true;
                break;
            }
        }
        if (!dup) out.push_back(v);
    }
    return out;
}

static const int kAutoSettleFrames = 4;         // 每个候选至少等 4 帧
static const int kAutoSettleMs = 250;           // 且至少等 250ms
static const int kAutoHwAfSettleMs = 1200;      // 硬件自动对焦收敛等待
static const int kAutoSampleFrames = 5;         // 每个候选取 5 帧中位数
static const int kAutoMonitorIntervalMs = 200;  // 锁定后的监控间隔
static const long long kAutoNoResultMs = 8000;      // 这么久没有新记录才开始找原因
static const long long kAutoRescanMinMs = 20000;    // 两次自动重扫至少间隔
static const double kAutoRescanSceneDiff = 0.60;     // 画面明显变化（换了目标 / 距离变了）
static const double kAutoRescanSharpDrop = 0.75;    // 清晰度跌到锁定基线的 75%（明显失焦）
static const long long kAutoMinScanIntervalMs = 6000;
static const double kAutoAfFallbackGain = 1.25; // 软件最好结果高出硬件 AF 这么多才兜底
static const double kAutoTextureMin = 8.0;      // 灰度方差低于此值判为“无纹理”
static const float kAutoMaxZoomFactor = 2.0f;   // 自动变焦最多放到 2 倍，避免视场过窄

// 清晰度：待检区 → 固定 320x256 → 轻微高斯模糊压噪声 → Laplacian 方差 / 灰度方差。
// 除以灰度方差是为了抵消自动曝光 / 增益与内容变化；无纹理返回 -1
double CameraSession::SharpnessScore(const cv::Mat& frame, double* varImg)
{
    if (varImg) *varImg = 0.0;
    if (frame.empty() || frame.cols < 32 || frame.rows < 32) return -1.0;
    const cv::Rect roi = InspectionRoiRect(frame.cols, frame.rows);
    cv::Mat gray;
    if (frame.channels() == 1) {
        gray = frame(roi);
    } else {
        cv::cvtColor(frame(roi), gray, cv::COLOR_BGR2GRAY);
    }
    const int dw = 320;
    const int dh = 256;
    const bool shrink = gray.cols > dw || gray.rows > dh;
    cv::Mat small;
    cv::resize(gray, small, cv::Size(dw, dh), 0.0, 0.0, shrink ? cv::INTER_AREA : cv::INTER_LINEAR);
    cv::Mat blur;
    cv::GaussianBlur(small, blur, cv::Size(3, 3), 0.8);
    cv::Mat lap;
    cv::Laplacian(blur, lap, CV_32F, 3);
    cv::Scalar mu, sigma;
    cv::meanStdDev(blur, mu, sigma);
    const double varGray = sigma[0] * sigma[0];
    cv::meanStdDev(lap, mu, sigma);
    const double varLap = sigma[0] * sigma[0];
    if (varImg) *varImg = varGray;
    if (varGray < kAutoTextureMin) return -1.0;
    return varLap / (varGray + 4.0);
}

void CameraSession::ResetAutoOptics()
{
    autoZoom_ = false;
    autoFocus_ = false;
    autoScanBusy_ = false;
    autoRestart_ = false;
    autoRestartNow_ = false;
    autoPhase_ = kAutoIdle;
    autoLockThumb_ = SceneRef();
    autoNeedLockThumb_ = false;
    autoRescanCount_ = 0;
    autoLastRecordAt_ = std::chrono::steady_clock::time_point();
    autoFineRound_ = 0;
    autoCandidates_.clear();
    autoRoundIndex_ = 0;
    autoGroupValues_.clear();
    autoGroupScores_.clear();
    autoSamples_.clear();
    autoMonitorSamples_.clear();
    autoWaitFrames_ = 0;
    autoWaitMs_ = kAutoSettleMs;
    autoBest_ = -1.0;
    autoBestValue_ = 0.0f;
    autoHwScore_ = -1.0;
    autoHwMeasured_ = false;
    autoBaseline_ = -1.0;
    autoPrevBest_ = -1.0;
    autoRescanFails_ = 0;
    autoBackoff_ = 0;
    autoLastScanEnd_ = std::chrono::steady_clock::time_point();
    autoMonitorAt_ = std::chrono::steady_clock::time_point();
    autoLowSince_ = std::chrono::steady_clock::time_point();
    autoFocusText_.clear();
    autoFailText_.clear();
    autoStatus_ = AutoOpticsStatus();
}

void CameraSession::SetAutoZoom(bool on)
{
    // 数字变焦只是裁剪、不增加细节，清晰度几乎不变，不做自动
    if (on && !hwZoomSupported_) on = false;
    if (on == autoZoom_) return;
    autoZoom_ = on;
    RequestAutoRestart(true);
}

void CameraSession::SetAutoFocus(bool on)
{
    if (on && !focusCap_.supported) on = false;
    if (on == autoFocus_) return;
    autoFocus_ = on;
    RequestAutoRestart(true);
}

// 打断当前扫描并要求重新开始整条流水线（immediate：用户开关触发，不受最小间隔限制）
void CameraSession::RequestAutoRestart(bool immediate)
{
    if (autoScanBusy_) {
        // 扫描中途打断：画面已被变焦 / 对焦改过，识别数据面从零开始
        autoThumb_ = SceneRef();
        sceneThumb_ = SceneRef();
        lastTextTime_ = std::chrono::steady_clock::time_point();
        textAbsent_ = true;
    }
    autoScanBusy_ = false;
    autoPhase_ = kAutoIdle;
    if (immediate) autoRescanCount_ = 0; // 用户主动重调后，恢复“首次可早扫”
    autoCandidates_.clear();
    autoSamples_.clear();
    autoMonitorSamples_.clear();
    autoLowSince_ = std::chrono::steady_clock::time_point();
    autoRestart_ = autoZoom_ || autoFocus_;
    autoRestartNow_ = immediate;
    if (!autoRestart_) autoStatus_ = AutoOpticsStatus();
}

// 中止扫描：保持镜头当前值，直接进入锁定（手动拍照前调用，避免拍到失焦画面）
void CameraSession::AbortAutoScan()
{
    if (!autoScanBusy_) return;
    autoScanBusy_ = false;
    autoPhase_ = kAutoLocked;
    autoRestart_ = false;
    autoRestartNow_ = false;
    autoCandidates_.clear();
    autoSamples_.clear();
    autoMonitorSamples_.clear();
    const auto now = std::chrono::steady_clock::now();
    autoLastScanEnd_ = now;
    autoMonitorAt_ = now;
    autoLowSince_ = std::chrono::steady_clock::time_point();
    autoBaseline_ = autoBest_ > 0.0 ? autoBest_ : -1.0;
    // 镜头在扫描中途停住：识别数据面从零开始
    autoThumb_ = SceneRef();
    sceneThumb_ = SceneRef();
    lastTextTime_ = std::chrono::steady_clock::time_point();
    textAbsent_ = true;
    autoStatus_.scanning = false;
    autoStatus_.text = "镜头调整已中止，识别恢复";
    autoNeedLockThumb_ = true; // 中止处就是新的基线
}

long long CameraSession::MinScanIntervalMs() const
{
    if (autoBackoff_ >= 2) return 60000;
    if (autoBackoff_ == 1) return 30000;
    return kAutoMinScanIntervalMs;
}

void CameraSession::BeginPipeline()
{
    autoRestart_ = false;
    autoRestartNow_ = false;
    autoScanBusy_ = true;
    autoGroupValues_.clear();
    autoGroupScores_.clear();
    autoBest_ = -1.0;
    autoHwScore_ = -1.0;
    autoHwMeasured_ = false;
    autoBaseline_ = -1.0;
    autoMonitorSamples_.clear();
    autoLowSince_ = std::chrono::steady_clock::time_point();
    autoFocusText_.clear();
    autoFailText_.clear();
    if (autoZoom_) {
        BeginZoomCoarse();
    } else {
        BeginFocusStage();
    }
}

void CameraSession::BeginZoomCoarse()
{
    autoPhase_ = kAutoZoomCoarse;
    autoFineRound_ = 0;
    autoGroupValues_.clear();
    autoGroupScores_.clear();
    autoBest_ = -1.0;
    const float lo = zoomCap_.min;
    float hi = zoomCap_.max > lo ? zoomCap_.max : lo;
    if (hi > lo * kAutoMaxZoomFactor) hi = lo * kAutoMaxZoomFactor;
    const float base = zoomCap_.step > 0.01f ? zoomCap_.step : 0.25f;
    float step = (hi - lo) / 8.0f; // 粗扫 8 档
    if (step < base) step = base;
    autoCandidates_.clear();
    const int count = (int)std::floor((hi - lo) / step + 0.0001f) + 1;
    for (int i = 0; i < count; ++i) {
        float v = lo + (float)i * step;
        if (v > hi) v = hi;
        if (!autoCandidates_.empty() && std::fabs(autoCandidates_.back() - v) < 0.0005f) continue;
        autoCandidates_.push_back(v);
    }
    if (autoCandidates_.empty()) autoCandidates_.push_back(lo);
    autoRoundIndex_ = 0;
    autoWaitMs_ = kAutoSettleMs;
    ApplyCandidate(autoCandidates_[0]);
}

void CameraSession::BeginZoomFine()
{
    autoPhase_ = kAutoZoomFine;
    const float lo = zoomCap_.min;
    float hi = zoomCap_.max > lo ? zoomCap_.max : lo;
    if (hi > lo * kAutoMaxZoomFactor) hi = lo * kAutoMaxZoomFactor;
    const float base = zoomCap_.step > 0.01f ? zoomCap_.step : 0.25f;
    float coarse = (hi - lo) / 8.0f;
    if (coarse < base) coarse = base;
    autoCandidates_ = FineCandidates(autoBestValue_, coarse * 0.5f, lo, hi);
    if (autoCandidates_.empty()) {
        ApplyZoom(autoBestValue_);
        if (autoFocus_) {
            BeginFocusStage();
        } else {
            EnterLocked();
        }
        return;
    }
    autoRoundIndex_ = 0;
    autoWaitMs_ = kAutoSettleMs;
    ApplyCandidate(autoCandidates_[0]);
}

void CameraSession::BeginFocusStage()
{
    autoGroupValues_.clear();
    autoGroupScores_.clear();
    autoBest_ = -1.0;
    autoFocusText_.clear();
    if (focusCap_.autoSupported) {
        // 硬件优先：先打开硬件自动对焦并测一次清晰度
        autoPhase_ = kAutoFocusHw;
        ApplyFocusAuto(true);
        autoWaitFrames_ = 0;
        autoWaitMs_ = kAutoHwAfSettleMs;
        autoWaitStart_ = std::chrono::steady_clock::now();
        autoSamples_.clear();
        autoStatus_.text = "自动对焦 硬件AF测量中（识别暂停）";
        return;
    }
    BeginFocusCoarse();
}

void CameraSession::BeginFocusCoarse()
{
    autoPhase_ = kAutoFocusCoarse;
    autoFineRound_ = 0;
    autoGroupValues_.clear();
    autoGroupScores_.clear();
    autoBest_ = -1.0;
    ApplyFocusAuto(false);
    const int lo = focusCap_.min;
    const int hi = focusCap_.max;
    int step = focusCap_.step > 0 ? focusCap_.step : 1;
    if (hi > lo) {
        const int times = std::max(1, (hi - lo) / (step * 10)); // 约 10 档，且对齐设备步长
        step *= times;
    }
    autoCandidates_.clear();
    for (int v = lo; v <= hi; v += step) autoCandidates_.push_back((float)v);
    if (autoCandidates_.empty() || (float)hi > autoCandidates_.back() + 0.5f) {
        autoCandidates_.push_back((float)hi);
    }
    autoRoundIndex_ = 0;
    autoWaitMs_ = kAutoSettleMs;
    ApplyCandidate(autoCandidates_[0]);
}

void CameraSession::BeginFocusFine(int round)
{
    autoPhase_ = kAutoFocusFine;
    autoFineRound_ = round;
    int step = focusCap_.step > 0 ? focusCap_.step : 1;
    if (round >= 2) step = std::max(1, step / 2);
    autoCandidates_ =
        FineCandidates(autoBestValue_, (float)step, (float)focusCap_.min, (float)focusCap_.max);
    if (autoCandidates_.empty()) {
        DecideFocus();
        return;
    }
    autoRoundIndex_ = 0;
    autoWaitMs_ = kAutoSettleMs;
    ApplyCandidate(autoCandidates_[0]);
}

// 把候选值应用到设备并重置采样等待
void CameraSession::ApplyCandidate(float value)
{
    if (autoPhase_ == kAutoZoomCoarse || autoPhase_ == kAutoZoomFine) {
        if (!ApplyZoom(value)) {
            // 硬件变焦设置失败：自动变焦不可用
            autoZoom_ = false;
            autoFailText_ = "自动变焦不可用：硬件变焦设置失败";
            if (autoFocus_) {
                BeginFocusStage();
            } else {
                EnterLocked();
            }
            return;
        }
    } else {
        ApplyFocus((int)std::lround(value));
    }
    autoWaitFrames_ = 0;
    autoWaitStart_ = std::chrono::steady_clock::now();
    autoSamples_.clear();
}

// 推进当前候选的采样；返回 true 表示该候选已测完（score 为中位数，无纹理为 -1）
bool CameraSession::SampleCandidate(const cv::Mat& frame, double& score)
{
    const long long waited = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - autoWaitStart_)
                                 .count();
    if (autoWaitFrames_ < kAutoSettleFrames || waited < autoWaitMs_) {
        ++autoWaitFrames_;
        return false;
    }
    const double s = SharpnessScore(frame, nullptr);
    if (s <= 0.0) {
        score = -1.0; // 无纹理：这个候选作废
        return true;
    }
    autoSamples_.push_back(s);
    if (autoSamples_.size() < (size_t)kAutoSampleFrames) return false;
    score = Median(autoSamples_);
    autoSamples_.clear();
    return true;
}

void CameraSession::StepScan(const cv::Mat& frame)
{
    if (autoRoundIndex_ >= autoCandidates_.size()) {
        FinishRound();
        return;
    }
    double score = 0.0;
    const bool done = SampleCandidate(frame, score);
    if (done) {
        const float value = autoCandidates_[autoRoundIndex_];
        autoGroupValues_.push_back(value);
        autoGroupScores_.push_back(score);
        ScanLog("auto phase=%d value=%.3f nlv=%.4f", (int)autoPhase_, value, score);
        ++autoRoundIndex_;
        if (autoRoundIndex_ < autoCandidates_.size()) {
            ApplyCandidate(autoCandidates_[autoRoundIndex_]);
            // ApplyCandidate 可能因硬件失败切走了阶段
            if (autoPhase_ != kAutoZoomCoarse && autoPhase_ != kAutoZoomFine &&
                autoPhase_ != kAutoFocusCoarse && autoPhase_ != kAutoFocusFine) {
                return;
            }
        } else {
            FinishRound();
            if (autoPhase_ != kAutoZoomCoarse && autoPhase_ != kAutoZoomFine &&
                autoPhase_ != kAutoFocusCoarse && autoPhase_ != kAutoFocusFine) {
                return;
            }
        }
    }
    const char* name =
        (autoPhase_ == kAutoZoomCoarse || autoPhase_ == kAutoZoomFine) ? "自动变焦" : "自动对焦";
    const double last = autoGroupScores_.empty() ? 0.0 : std::max(0.0, autoGroupScores_.back());
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%s 调整中 %zu/%zu（识别暂停）", name,
                  autoRoundIndex_ + 1, autoCandidates_.size());
    autoStatus_.text = buf;
    autoStatus_.sharpness = (float)last;
}

void CameraSession::StepHwFocus(const cv::Mat& frame)
{
    double score = 0.0;
    if (!SampleCandidate(frame, score)) return;
    autoHwScore_ = score;
    autoHwMeasured_ = true;
    ScanLog("auto focus hwAF nlv=%.4f", score);
    BeginFocusCoarse();
}

void CameraSession::StepMonitor(const cv::Mat& frame)
{
    const auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(now - autoMonitorAt_).count() <
        kAutoMonitorIntervalMs) {
        return;
    }
    autoMonitorAt_ = now;

    double varImg = 0.0;
    const double s = SharpnessScore(frame, &varImg);
    if (s > 0.0) autoStatus_.sharpness = (float)s;

    // 区分“没有新记录”的原因，只在确实能靠调镜头改善时才重扫：
    // 1) 画面里没有内容（无纹理）          -> 不重扫
    // 2) 同一目标静置、已经记录过          -> 画面没变，不重扫
    // 3) 换了目标 / 距离变了但认不出来      -> 重扫
    // 4) 镜头被碰、明显失焦                -> 重扫
    const std::chrono::steady_clock::time_point base =
        autoLastRecordAt_ > autoLastScanEnd_ ? autoLastRecordAt_ : autoLastScanEnd_;
    if (base.time_since_epoch().count() == 0) return;
    const long long noResultMs =
        std::chrono::duration_cast<std::chrono::milliseconds>(now - base).count();
    if (noResultMs < kAutoNoResultMs) return;
    if (varImg < kAutoTextureMin) return; // 空画面：调镜头也没有可认的东西
    if (autoRescanCount_ > 0 &&
        std::chrono::duration_cast<std::chrono::milliseconds>(now - autoLastScanEnd_).count() <
            kAutoRescanMinMs) {
        return; // 首次允许早一点，之后拉长间隔
    }

    bool needRescan = false;
    if (autoBaseline_ > 0.0 && s > 0.0 && s < autoBaseline_ * kAutoRescanSharpDrop) {
        needRescan = true; // 明显变糊：失焦或拍摄距离变了
    } else if (!autoLockThumb_.empty()) {
        const SceneRef thumb = MakeSceneRef(frame);
        if (SceneDiff(autoLockThumb_, thumb) >= kAutoRescanSceneDiff) {
            needRescan = true; // 画面明显换了内容，但一直认不出
        }
    }
    if (needRescan) {
        ++autoRescanCount_;
        ScanLog("auto rescan: noResult=%lldms sharp=%.4f base=%.4f", noResultMs, s,
                autoBaseline_);
        RequestAutoRestart(false);
    }
}

void CameraSession::FinishRound()
{
    int best = -1;
    for (size_t i = 0; i < autoGroupScores_.size(); ++i) {
        if (autoGroupScores_[i] > 0.0 &&
            (best < 0 || autoGroupScores_[i] > autoGroupScores_[(size_t)best])) {
            best = (int)i;
        }
    }
    if (best < 0) {
        // 全部候选都无纹理：保持当前设置并锁定
        autoFailText_ = "画面无纹理，无法评估清晰度";
        if (autoPhase_ == kAutoZoomCoarse || autoPhase_ == kAutoZoomFine) {
            if (autoFocus_) {
                BeginFocusStage();
                return;
            }
        } else if (focusCap_.autoSupported) {
            ApplyFocusAuto(true);
        }
        EnterLocked();
        return;
    }
    autoBest_ = autoGroupScores_[(size_t)best];
    autoBestValue_ = autoGroupValues_[(size_t)best];
    if (autoPhase_ == kAutoZoomCoarse) {
        BeginZoomFine();
        return;
    }
    if (autoPhase_ == kAutoZoomFine) {
        ApplyZoom(autoBestValue_);
        if (autoFocus_) {
            BeginFocusStage();
        } else {
            EnterLocked();
        }
        return;
    }
    if (autoPhase_ == kAutoFocusCoarse) {
        BeginFocusFine(1);
        return;
    }
    if (autoPhase_ == kAutoFocusFine) {
        if (autoFineRound_ == 1 && focusCap_.step >= 2) {
            BeginFocusFine(2);
            return;
        }
        DecideFocus();
    }
}

void CameraSession::DecideFocus()
{
    if (autoBest_ <= 0.0) {
        autoFailText_ = "画面无纹理，无法评估清晰度";
        if (focusCap_.autoSupported) ApplyFocusAuto(true);
        EnterLocked();
        return;
    }
    const int bestValue = (int)std::lround(autoBestValue_);
    if (autoHwMeasured_ && autoHwScore_ > 0.0 && autoBest_ < autoHwScore_ * kAutoAfFallbackGain) {
        ApplyFocusAuto(true); // 硬件自动对焦已经够清晰
        autoFocusText_ = "自动对焦 硬件AF已满足";
    } else {
        ApplyFocus(bestValue); // 软件兜底
        char buf[64];
        std::snprintf(buf, sizeof(buf), "自动对焦 %s → %d",
                      autoHwMeasured_ ? "软件兜底" : "软件对焦", bestValue);
        autoFocusText_ = buf;
    }
    EnterLocked();
}

void CameraSession::EnterLocked()
{
    autoPhase_ = kAutoLocked;
    autoScanBusy_ = false;
    autoLastScanEnd_ = std::chrono::steady_clock::now();
    autoMonitorAt_ = autoLastScanEnd_;
    autoMonitorSamples_.clear();
    autoLowSince_ = std::chrono::steady_clock::time_point();
    autoBaseline_ = autoBest_ > 0.0 ? autoBest_ : -1.0;
    autoNeedLockThumb_ = true; // 下一帧记录锁定基线
    // 镜头已经变了：识别数据面从零开始，重新确认并记录当前画面内容
    autoThumb_ = SceneRef();
    sceneThumb_ = SceneRef();
    lastTextTime_ = std::chrono::steady_clock::time_point();
    textAbsent_ = true;
    // 连续重扫没有明显收益时退避，延长两次扫描的最小间隔
    if (autoPrevBest_ > 0.0 && autoBest_ > 0.0 && autoBest_ < autoPrevBest_ * 1.05) {
        if (++autoRescanFails_ >= 3) {
            autoBackoff_ = std::min(autoBackoff_ + 1, 2);
            autoRescanFails_ = 0;
        }
    } else {
        autoRescanFails_ = 0;
    }
    if (autoBest_ > 0.0) autoPrevBest_ = autoBest_;
    autoStatus_.scanning = false;
    autoStatus_.bestSharpness = (float)(autoBest_ > 0.0 ? autoBest_ : 0.0);
    std::string text;
    if (!autoFailText_.empty()) {
        text = autoFailText_;
    } else {
        if (autoZoom_ && autoBest_ > 0.0) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "自动变焦 %.2fx · 清晰度 %.3f", zoom_, autoBest_);
            text += buf;
        }
        if (autoFocus_ && !autoFocusText_.empty()) {
            if (!text.empty()) text += " ｜ ";
            text += autoFocusText_;
        }
        if (text.empty()) text = "自动调整已锁定";
    }
    autoStatus_.text = text;
}

void CameraSession::StepAutoOptics(const cv::Mat& frame)
{
    autoStatus_.zoomAuto = autoZoom_;
    autoStatus_.focusAuto = autoFocus_;
    if (!autoZoom_ && !autoFocus_) {
        autoScanBusy_ = false;
        autoPhase_ = kAutoIdle;
        autoStatus_.scanning = false;
        autoStatus_.text.clear();
        return;
    }
    if (autoRestart_) {
        const auto now = std::chrono::steady_clock::now();
        const long long since = autoLastScanEnd_.time_since_epoch().count() == 0
                                    ? (1LL << 60)
                                    : std::chrono::duration_cast<std::chrono::milliseconds>(
                                          now - autoLastScanEnd_)
                                          .count();
        if (!autoRestartNow_ && since < MinScanIntervalMs()) {
            autoStatus_.scanning = false;
            autoStatus_.text = "自动调整等待中";
            return;
        }
        BeginPipeline();
    }
    switch (autoPhase_) {
    case kAutoZoomCoarse:
    case kAutoZoomFine:
    case kAutoFocusCoarse:
    case kAutoFocusFine:
        StepScan(frame);
        break;
    case kAutoFocusHw:
        StepHwFocus(frame);
        break;
    case kAutoLocked:
        StepMonitor(frame);
        break;
    default:
        break;
    }
    autoStatus_.scanning = autoScanBusy_;
}

void CameraSession::SubmitIfNeeded(const cv::Mat& frame)
{
    if (!worker_) return;

    // 手动识别：走独立线程，立即提交，不等采样节拍、不排在自动识别后面
    if (manualRequest_) {
        manualRequest_ = false;
        if (manualWorker_ && !manualWorker_->Busy()) {
            // 镜头正在自动调整：先停下并保持当前值，避免手动拍到失焦 / 变焦中的画面
            if (autoScanBusy_) AbortAutoScan();
            cv::Mat sample;
            if (ocrEnabled_) sample = frame.clone();
            else if (frame.channels() == 3) cv::cvtColor(frame, sample, cv::COLOR_BGR2GRAY);
            else sample = frame;
            manualWorker_->Submit(sample, true);
            manualThumb_ = MakeSceneRef(frame);
            manualInFlight_ = true;
            return;
        }
    }

    if (worker_->Busy()) return;
    if (analysisPaused_) return; // 暂停期间只响应手动识别
    if (autoScanBusy_) return;   // 镜头调整期间不跑自动识别（画面在变，结果不可用）
    // 统一采样：每 intervalMs 取一帧，条码与文字共用；0 表示逐帧（不建议）
    if (intervalMs_ > 0 && lastSubmit_.time_since_epoch().count() != 0) {
        const long long gap = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - lastSubmit_)
                                  .count();
        if (gap < intervalMs_) return;
    }

    // 画面没变就不重复识别：同一帧的结果不会更新，白白占用 CPU
    const SceneRef thumb = MakeSceneRef(frame);
    if (!autoThumb_.empty() && SceneDiff(autoThumb_, thumb) < kSceneChangeDiff) {
        lastSubmit_ = std::chrono::steady_clock::now(); // 按采样节拍检查，不逐帧算
        return;
    }

    cv::Mat sample;
    if (ocrEnabled_) {
        sample = frame.clone(); // 文字识别要彩色原图
    } else if (frame.channels() == 3) {
        cv::cvtColor(frame, sample, cv::COLOR_BGR2GRAY);
    } else {
        sample = frame;
    }
    worker_->Submit(sample, false);
    // 模型还在加载时不要锁定画面指纹，加载完成后还要再识别一次
    if (!(ocrEnabled_ && worker_->Status() == "加载中…")) autoThumb_ = thumb;
    lastSubmit_ = std::chrono::steady_clock::now();
}

// 把框重合的重复结果合并（UPC-A / EAN-13 是同一个码的两种表达）
static std::string NormalizeCode(const std::string& type, const std::string& data)
{
    if (type == "UPC-A" && data.size() == 12) return "0" + data;
    return data;
}

static cv::Rect DetectionRect(const Detection& d)
{
    if (d.pts.empty()) return cv::Rect();
    return cv::boundingRect(d.pts);
}

static void MergeDetections(std::vector<Detection>& results)
{
    for (size_t i = 0; i < results.size(); ++i) {
        for (size_t j = i + 1; j < results.size();) {
            const cv::Rect a = DetectionRect(results[i]);
            const cv::Rect b = DetectionRect(results[j]);
            if (a.width <= 0 || b.width <= 0) {
                ++j;
                continue;
            }
            const cv::Rect inter = a & b;
            const double minArea = std::min((double)a.area(), (double)b.area());
            const bool samePlace = minArea > 0 && (double)inter.area() / minArea > 0.5;
            if (!samePlace) {
                ++j;
                continue;
            }
            Detection& keep = results[i];
            const Detection& drop = results[j];
            if (NormalizeCode(drop.type, drop.data).size() >
                NormalizeCode(keep.type, keep.data).size()) {
                keep.type = drop.type;
                keep.data = drop.data;
            }
            if (b.area() > a.area()) keep.pts = drop.pts;
            results.erase(results.begin() + (long)j);
        }
    }
}

// JSON 字符串转义
static std::string JsonEscape(const std::string& s)
{
    std::string out;
    out.reserve(s.size() + 8);
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = (unsigned char)s[i];
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out += (char)c;
            }
        }
    }
    return out;
}

// 识别结果统一输出 JSON：{"codes":[{"type","data"}],"ocr":[{"text","score","box"}]}
static std::string BuildRecognitionJson(const std::vector<Detection>& codes,
                                        const std::vector<OcrLine>& lines,
                                        const std::vector<size_t>& used)
{
    std::string json = "{";
    bool firstSection = true;
    if (!codes.empty()) {
        json += "\"codes\":[";
        for (size_t i = 0; i < codes.size(); ++i) {
            if (i > 0) json += ",";
            json += "{\"type\":\"" + JsonEscape(codes[i].type) + "\",\"data\":\"" +
                    JsonEscape(codes[i].data) + "\"}";
        }
        json += "]";
        firstSection = false;
    }
    if (!used.empty()) {
        if (!firstSection) json += ",";
        json += "\"ocr\":[";
        for (size_t k = 0; k < used.size(); ++k) {
            const OcrLine& line = lines[used[k]];
            float minX = 0, minY = 0, maxX = 0, maxY = 0;
            if (!line.pts.empty()) {
                minX = maxX = line.pts[0].x;
                minY = maxY = line.pts[0].y;
                for (size_t p = 1; p < line.pts.size(); ++p) {
                    minX = std::min(minX, line.pts[p].x);
                    maxX = std::max(maxX, line.pts[p].x);
                    minY = std::min(minY, line.pts[p].y);
                    maxY = std::max(maxY, line.pts[p].y);
                }
            }
            char score[16];
            std::snprintf(score, sizeof(score), "%.2f", line.score);
            char box[96];
            std::snprintf(box, sizeof(box), "[%d,%d,%d,%d]", (int)std::lround(minX),
                          (int)std::lround(minY), (int)std::lround(maxX - minX),
                          (int)std::lround(maxY - minY));
            if (k > 0) json += ",";
            json += "{\"text\":\"" + JsonEscape(line.text) + "\",\"score\":" + score +
                    ",\"box\":" + box + "}";
        }
        json += "]";
    }
    json += "}";
    return json;
}

// 一行文字里有效字符的数量：多字节（中文等）按有效内容算，单字符碎片丢弃
static int MeaningfulChars(const std::string& text)
{
    int n = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        const unsigned char c = (unsigned char)text[i];
        if (c >= 0x80) n += 2;
        else if (std::isalnum(c)) ++n;
    }
    return n;
}

void CameraSession::CollectResults()
{
    if (!worker_) return;
    ScanWorker::Output out;
    // 自动识别的结果优先，手动识别的结果下一帧再取
    if (!worker_->Take(out)) {
        if (!manualWorker_ || !manualWorker_->Take(out)) return;
    }

    results_.swap(out.codes);
    MergeDetections(results_);
    if (autoScanBusy_ && !out.manual) {
        // 镜头调整期间画面一直在变：只更新叠加框，保持“码还在画面里”的状态，不做记录
        debouncer_.Touch(results_);
        ocrLines_.swap(out.lines);
        yoloBoxes_.swap(out.boxes);
        return;
    }
    debouncer_.Update(results_, debounceMs_);
    // 手动触发：本次识别到的内容全部算新，强制上报一次
    if (out.manual) {
        for (size_t i = 0; i < results_.size(); ++i) results_[i].fresh = true;
        manualInFlight_ = false;
    }
    ocrLines_.swap(out.lines);
    yoloBoxes_.swap(out.boxes);

    // 本次新上报的条码
    std::vector<Detection> fresh;
    for (size_t i = 0; i < results_.size(); ++i) {
        if (results_[i].fresh) fresh.push_back(results_[i]);
    }

    // 本次识别到的文字：去掉首尾空白和单字符碎片
    std::vector<std::string> lineTexts;
    std::vector<size_t> lineIdx;
    for (size_t i = 0; i < ocrLines_.size(); ++i) {
        std::string t = ocrLines_[i].text;
        size_t b = 0;
        size_t e = t.size();
        while (b < e && (unsigned char)t[b] <= ' ') ++b;
        while (e > b && (unsigned char)t[e - 1] <= ' ') --e;
        t = t.substr(b, e - b);
        if (t.empty() || MeaningfulChars(t) < 2) continue;
        ocrLines_[i].text = t;
        lineTexts.push_back(t);
        lineIdx.push_back(i);
    }

    // 条码和文字来自同一帧，合成一条识别记录
    const std::string now = NowTimeString();
    const std::chrono::steady_clock::time_point nowTp = std::chrono::steady_clock::now();
    const SceneRef& curThumb = out.manual ? manualThumb_ : autoThumb_;

    // 单帧多尺度识别已选出置信度最高的一票，这里直接拼接
    std::string text;
    std::vector<size_t> usedLines;
    if (lineTexts.empty()) {
        textAbsent_ = true;
    } else {
        for (size_t k = 0; k < lineTexts.size(); ++k) {
            usedLines.push_back(lineIdx[k]);
            if (!text.empty()) text += " ｜ ";
            text += lineTexts[k];
        }
    }

    // 文字去抖：按待检区画面指纹判断——同一画面即使 OCR 文字有抖动也不重复记录；
    // 画面变化且距上次记录超过静默时间，才记新的一次
    bool textIsNew = false;
    if (!text.empty()) {
        const long long sinceMs =
            lastTextTime_.time_since_epoch().count()
                ? std::chrono::duration_cast<std::chrono::milliseconds>(nowTp - lastTextTime_)
                      .count()
                : (1LL << 60);
        const bool sceneChanged =
            sceneThumb_.empty() || SceneDiff(sceneThumb_, curThumb) >= kSceneChangeDiff;
        textIsNew = (out.manual || sceneChanged || textAbsent_) && sinceMs >= debounceMs_;
    }
    if (out.manual && !text.empty()) textIsNew = true; // 手动触发：文字强制上报

    // 文字框状态：刚记入的标绿，静默中的标黄
    for (size_t i = 0; i < ocrLines_.size(); ++i) ocrLines_[i].fresh = false;
    const bool textRecorded = !text.empty() && (textIsNew || !fresh.empty());
    if (textRecorded) {
        for (size_t k = 0; k < usedLines.size(); ++k) ocrLines_[usedLines[k]].fresh = true;
        textAbsent_ = false;
    }
    // 文字写进记录（单独一条或随条码）才更新画面基线；纯条码记录不影响文字去抖
    if (textRecorded) {
        sceneThumb_ = curThumb;
        lastTextTime_ = nowTp;
    }

    if (!fresh.empty()) {
        HistoryEntry e;
        e.time = now;
        e.type = "识别";
        e.data = BuildRecognitionJson(fresh, ocrLines_, usedLines);
        history_.push_back(e);
        newEvents_.push_back(e);
        if (history_.size() > 200) history_.pop_front();
        autoLastRecordAt_ = nowTp; // 有产出：不需要重新调整镜头
    } else if (!text.empty() && textIsNew) {
        HistoryEntry e;
        e.time = now;
        e.type = "文字";
        e.data = BuildRecognitionJson(std::vector<Detection>(), ocrLines_, usedLines);
        history_.push_back(e);
        newEvents_.push_back(e);
        if (history_.size() > 200) history_.pop_front();
        autoLastRecordAt_ = nowTp;
    }

    const bool has = !results_.empty();
    if (!has && hadDetection_) {
        HistoryEntry e;
        e.time = NowTimeString();
        e.type = "INFO";
        e.data = "未发现条码 / 二维码";
        newEvents_.push_back(e);
    }
    hadDetection_ = has;
}

std::vector<HistoryEntry> CameraSession::TakeNewEvents()
{
    std::vector<HistoryEntry> out;
    out.swap(newEvents_);
    return out;
}

void CameraSession::AppendHistoryEntry(const HistoryEntry& e)
{
    history_.push_back(e);
    if (history_.size() > 200) history_.pop_front();
}

void CameraSession::AttachSnapshotPath(int backIndex, const std::string& path)
{
    if (backIndex < 0 || (size_t)backIndex >= history_.size()) return;
    history_[history_.size() - 1 - (size_t)backIndex].snapshotPath = path;
}
