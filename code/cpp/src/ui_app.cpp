// ui_app.cpp
// 两个页面：开始页（设备 / 配置）和检测页（视频 + 识别记录）。
// 页面之间只通过 AppState 通信，后续加 ACL 等页面时照此新增一个 DrawXxxPage 即可。
#include "ui_app.h"

#include "app_settings.h"
#include "audit_log.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <system_error>
#include <thread>
#include <utility>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

// -----------------------------------------------------------------------------
// 主题
// -----------------------------------------------------------------------------
static float g_uiScale = 1.0f;

// 语义色：绿=识别中/开始识别，蓝=已识别/历史记录，红=报错/停止，黄=异常/暂停
static const ImVec4 kGreen(0.16f, 0.55f, 0.36f, 1.0f);
static const ImVec4 kGreenHover(0.21f, 0.68f, 0.46f, 1.0f);
static const ImVec4 kGreenActive(0.25f, 0.78f, 0.54f, 1.0f);

static const ImVec4 kBlue(0.14f, 0.36f, 0.62f, 1.0f);
static const ImVec4 kBlueHover(0.20f, 0.46f, 0.74f, 1.0f);
static const ImVec4 kBlueActive(0.25f, 0.55f, 0.86f, 1.0f);

static const ImVec4 kRed(0.62f, 0.20f, 0.20f, 1.0f);
static const ImVec4 kRedHover(0.75f, 0.26f, 0.26f, 1.0f);
static const ImVec4 kRedActive(0.85f, 0.30f, 0.30f, 1.0f);

static const ImVec4 kYellow(0.62f, 0.50f, 0.16f, 1.0f);
static const ImVec4 kYellowHover(0.75f, 0.62f, 0.20f, 1.0f);
static const ImVec4 kYellowActive(0.85f, 0.70f, 0.24f, 1.0f);

static const ImVec4 kNeutral(0.22f, 0.25f, 0.30f, 1.0f);
static const ImVec4 kNeutralHover(0.28f, 0.32f, 0.38f, 1.0f);
static const ImVec4 kNeutralActive(0.33f, 0.38f, 0.45f, 1.0f);

static const ImVec4 kTextGreen(0.45f, 0.92f, 0.62f, 1.0f);
static const ImVec4 kTextBlue(0.55f, 0.78f, 1.0f, 1.0f);
static const ImVec4 kTextRed(0.95f, 0.45f, 0.45f, 1.0f);
static const ImVec4 kTextYellow(0.95f, 0.82f, 0.42f, 1.0f);

static void PushButtonPalette(const ImVec4& base, const ImVec4& hover, const ImVec4& active)
{
    ImGui::PushStyleColor(ImGuiCol_Button, base);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hover);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, active);
}

void ApplyTheme(float uiScale)
{
    g_uiScale = (uiScale > 0.1f) ? uiScale : 1.0f;
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 0.0f;
    style.ChildRounding = 6.0f;
    style.FrameRounding = 5.0f;
    style.GrabRounding = 5.0f;
    style.ItemSpacing = ImVec2(10, 8);
    style.WindowPadding = ImVec2(16, 14);

    ImVec4* c = style.Colors;
    c[ImGuiCol_WindowBg] = ImVec4(0.09f, 0.10f, 0.12f, 1.00f);
    c[ImGuiCol_ChildBg] = ImVec4(0.12f, 0.13f, 0.16f, 1.00f);
    c[ImGuiCol_Border] = ImVec4(0.24f, 0.26f, 0.30f, 1.00f);
    c[ImGuiCol_FrameBg] = ImVec4(0.16f, 0.18f, 0.22f, 1.00f);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.22f, 0.25f, 0.30f, 1.00f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.26f, 0.30f, 0.36f, 1.00f);
    c[ImGuiCol_Button] = kNeutral;
    c[ImGuiCol_ButtonHovered] = kNeutralHover;
    c[ImGuiCol_ButtonActive] = kNeutralActive;
    // 列表 / 历史选中项用蓝色
    c[ImGuiCol_Header] = ImVec4(0.16f, 0.32f, 0.50f, 1.00f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.22f, 0.42f, 0.64f, 1.00f);
    c[ImGuiCol_HeaderActive] = ImVec4(0.26f, 0.50f, 0.76f, 1.00f);
    c[ImGuiCol_Text] = ImVec4(0.90f, 0.92f, 0.94f, 1.00f);
    c[ImGuiCol_TextDisabled] = ImVec4(0.55f, 0.57f, 0.60f, 1.00f);
    c[ImGuiCol_PlotLines] = ImVec4(0.35f, 0.85f, 0.60f, 1.00f);

    // 控件尺寸随 DPI 放大（字体在平台层按同一系数加载）
    if (g_uiScale != 1.0f) style.ScaleAllSizes(g_uiScale);
}

// -----------------------------------------------------------------------------
// 公共
// -----------------------------------------------------------------------------
// -----------------------------------------------------------------------------
// 摄像头能力：格式 / 分辨率 / 帧率 / 变焦（全部来自设备实际枚举）
// -----------------------------------------------------------------------------
static std::vector<std::string> FormatNames(const std::vector<CameraFormat>& formats)
{
    std::vector<std::string> names;
    for (size_t i = 0; i < formats.size(); ++i) {
        if (std::find(names.begin(), names.end(), formats[i].name) == names.end()) {
            names.push_back(formats[i].name);
        }
    }
    // MJPG 排最前，其余未压缩格式靠后
    auto rank = [](const std::string& s) {
        if (s == "MJPG") return 0;
        if (s == "YUY2" || s == "NV12" || s == "I420") return 1;
        return 2;
    };
    std::stable_sort(names.begin(), names.end(),
                     [&rank](const std::string& a, const std::string& b) {
                         return rank(a) < rank(b);
                     });
    return names;
}

static std::vector<std::pair<int, int> > ResolutionList(const std::vector<CameraFormat>& formats,
                                                        const std::string& format)
{
    std::vector<std::pair<int, int> > sizes;
    for (size_t i = 0; i < formats.size(); ++i) {
        if (formats[i].name != format) continue;
        const std::pair<int, int> s(formats[i].width, formats[i].height);
        if (std::find(sizes.begin(), sizes.end(), s) == sizes.end()) sizes.push_back(s);
    }
    std::sort(sizes.begin(), sizes.end(),
              [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                  return (long long)a.first * a.second > (long long)b.first * b.second;
              });
    return sizes;
}

static std::vector<double> FpsList(const std::vector<CameraFormat>& formats,
                                   const std::string& format, int w, int h)
{
    std::vector<double> list;
    for (size_t i = 0; i < formats.size(); ++i) {
        const CameraFormat& f = formats[i];
        if (f.name != format || f.width != w || f.height != h || f.fps < 1.0) continue;
        bool dup = false;
        for (size_t k = 0; k < list.size(); ++k) {
            if (std::fabs(list[k] - f.fps) < 0.5) {
                dup = true;
                break;
            }
        }
        if (!dup) list.push_back(f.fps);
    }
    std::sort(list.begin(), list.end(), [](double a, double b) { return a > b; });
    return list;
}

// 分辨率括号里的 K 标注（按横向像素）
static std::string ResolutionKName(int w)
{
    switch (w) {
    case 3840: return "4K";
    case 1920: return "2K";
    case 2560: return "2.5K";
    case 2592: return "2.6K";
    case 1280: return "1.3K";
    case 1024: return "1K";
    case 960: return "1K";
    case 640: return "0.6K";
    default: break;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1fK", (double)w / 1000.0);
    return std::string(buf);
}

static std::string ResolutionLabel(int w, int h)
{
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%d x %d（%s）", w, h, ResolutionKName(w).c_str());
    return std::string(buf);
}

static std::string FpsLabel(double fps)
{
    char buf[32];
    if (std::fabs(fps - std::floor(fps + 0.5)) < 0.05) {
        std::snprintf(buf, sizeof(buf), "%.0f fps", fps);
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f fps", fps);
    }
    return std::string(buf);
}

static std::vector<float> ZoomOptions(const ZoomCapability& cap)
{
    std::vector<float> values;
    const float step = cap.step > 0.01f ? cap.step : 0.25f;
    for (float v = cap.min; v <= cap.max + 0.0001f; v += step) values.push_back(v);
    if (values.empty() || values.back() < cap.max - 0.001f) values.push_back(cap.max);
    return values;
}

static const char* StringListGetter(void* data, int idx)
{
    const std::vector<std::string>* list = (const std::vector<std::string>*)data;
    if (!list || idx < 0 || idx >= (int)list->size()) return "";
    return (*list)[(size_t)idx].c_str();
}

// 读取当前设备实际支持的能力；驱动不支持枚举时退回常用档位
static void RefreshCameraCaps(AppState& app, bool force)
{
    if (app.deviceSel < 0 || app.deviceSel >= (int)app.devices.size()) {
        app.camFormats.clear();
        app.capsDeviceIndex = -1;
        app.zoomCap = ZoomCapability();
        app.focusCap = FocusCapability();
        app.focusAuto = false;
        app.focusValue = 0;
        app.formatSel = 0;
        app.resolutionSel = 0;
        app.fpsSel = 0;
        return;
    }
    const int index = app.devices[(size_t)app.deviceSel].index;
    if (!force && app.capsDeviceIndex == index && !app.camFormats.empty()) return;

    app.camFormats = EnumerateCameraFormats(index);
    app.zoomCap = QueryZoomCapability(index);
    app.focusCap = QueryFocusCapability(index);
    if (app.focusCap.supported) {
        app.focusAuto = app.focusCap.currentAuto;
        app.focusValue = app.focusCap.currentValue;
    } else {
        app.focusAuto = false;
        app.focusValue = 0;
    }
    app.capsDeviceIndex = index;
    if (app.camFormats.empty()) {
        const int mjpg = (int)cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
        static const int kDefs[][3] = {{1920, 1080, 30}, {2592, 1944, 30}, {1280, 720, 30},
                                       {640, 480, 30},   {3840, 2160, 20}};
        for (size_t i = 0; i < sizeof(kDefs) / sizeof(kDefs[0]); ++i) {
            CameraFormat f;
            f.fourcc = mjpg;
            f.name = "MJPG";
            f.width = kDefs[i][0];
            f.height = kDefs[i][1];
            f.fps = (double)kDefs[i][2];
            app.camFormats.push_back(f);
        }
    }

    // 默认选 MJPG + 1920x1080 + 最高帧率；找不到就用列表第一项
    const std::vector<std::string> names = FormatNames(app.camFormats);
    app.formatSel = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        if (names[i] == "MJPG") {
            app.formatSel = (int)i;
            break;
        }
    }
    const std::string fmt = names.empty() ? std::string() : names[(size_t)app.formatSel];
    const std::vector<std::pair<int, int> > sizes = ResolutionList(app.camFormats, fmt);
    app.resolutionSel = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i].first == 1920 && sizes[i].second == 1080) {
            app.resolutionSel = (int)i;
            break;
        }
    }
    app.fpsSel = 0; // 帧率列表从高到低排
    app.zoom = std::max(app.zoomCap.min, std::min(app.zoomCap.max, app.zoom));
}

static void RefreshDevicesImpl(AppState& app)
{
    std::string keep;
    if (app.deviceSel >= 0 && app.deviceSel < (int)app.devices.size()) {
        keep = app.devices[(size_t)app.deviceSel].name;
    }
    app.devices = EnumerateDevices();

    app.deviceSel = app.devices.empty() ? -1 : 0;
    for (size_t i = 0; i < app.devices.size(); ++i) {
        if (!keep.empty() && app.devices[i].name == keep) {
            app.deviceSel = (int)i;
            break;
        }
    }
    if (app.autoSelectUsb) {
        bool found = false;
        for (size_t i = 0; i < app.devices.size(); ++i) {
            std::string lower = app.devices[i].name;
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char ch) { return (char)tolower(ch); });
            if (lower.find("usb live camera") != std::string::npos) {
                app.deviceSel = (int)i;
                found = true;
                break;
            }
        }
        if (!found) {
            for (size_t i = 0; i < app.devices.size(); ++i) {
                std::string lower = app.devices[i].name;
                std::transform(lower.begin(), lower.end(), lower.begin(),
                               [](unsigned char ch) { return (char)tolower(ch); });
                if (lower.find("usb") != std::string::npos) {
                    app.deviceSel = (int)i;
                    break;
                }
            }
        }
    }
    RefreshCameraCaps(app, true);
}

void RefreshDevices(AppState& app)
{
    RefreshDevicesImpl(app);
}

// -----------------------------------------------------------------------------
// 设置记忆：全部配置写入 <运行根>/common/runtime/settings.ini，下次启动自动恢复
// -----------------------------------------------------------------------------
static int FindStringIndex(const std::vector<std::string>& list, const std::string& want)
{
    for (size_t i = 0; i < list.size(); ++i) {
        if (list[i] == want) return (int)i;
    }
    return -1;
}

// 条码类型：设置里用逗号分隔保存，读取时过滤未知名称；空 = 全部
static std::vector<std::string> SplitSymbologies(const std::string& csv)
{
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < csv.size()) {
        const size_t comma = csv.find(',', pos);
        const size_t end = (comma == std::string::npos) ? csv.size() : comma;
        std::string item = csv.substr(pos, end - pos);
        size_t b = 0;
        size_t e = item.size();
        while (b < e && (item[b] == ' ' || item[b] == '\t')) ++b;
        while (e > b && (item[e - 1] == ' ' || item[e - 1] == '\t')) --e;
        if (e > b) out.push_back(item.substr(b, e - b));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

static std::string JoinSymbologies(const std::vector<std::string>& list)
{
    std::string out;
    for (size_t i = 0; i < list.size(); ++i) {
        if (i) out += ',';
        out += list[i];
    }
    return out;
}

static std::vector<std::string> ResolvedSymbologies(const std::vector<std::string>& names)
{
    const std::vector<std::string>& all = AllBarcodeSymbologies();
    std::vector<std::string> out;
    for (size_t i = 0; i < names.size(); ++i) {
        if (std::find(all.begin(), all.end(), names[i]) != all.end()) out.push_back(names[i]);
    }
    if (out.empty()) out = all;
    return out;
}

static std::string SymbologyLabel(const std::string& name)
{
    struct Label
    {
        const char* name;
        const char* text;
    };
    static const Label kLabels[] = {
        {"CODE-128", "Code 128"}, {"CODE-39", "Code 39"}, {"CODE-93", "Code 93"},
        {"CODABAR", "Codabar"},   {"I2/5", "ITF (I2/5)"}, {"EAN-13", "EAN-13"},
        {"EAN-8", "EAN-8"},       {"UPC-A", "UPC-A"},     {"UPC-E", "UPC-E"},
        {"QR-Code", "QR 二维码"}, {"PDF417", "PDF417"}};
    for (size_t i = 0; i < sizeof(kLabels) / sizeof(kLabels[0]); ++i) {
        if (name == kLabels[i].name) return kLabels[i].text;
    }
    return name;
}

static PersistedSettings CaptureSettings(const AppState& app)
{
    PersistedSettings s;
    s.valid = true;
    if (app.deviceSel >= 0 && app.deviceSel < (int)app.devices.size()) {
        s.deviceName = app.devices[(size_t)app.deviceSel].name;
    }
    s.autoSelectUsb = app.autoSelectUsb;

    const std::vector<std::string> names = FormatNames(app.camFormats);
    if (!names.empty()) {
        const int fi = std::min(std::max(app.formatSel, 0), (int)names.size() - 1);
        s.formatName = names[(size_t)fi];
        const std::vector<std::pair<int, int> > sizes = ResolutionList(app.camFormats, s.formatName);
        if (!sizes.empty()) {
            const int ri = std::min(std::max(app.resolutionSel, 0), (int)sizes.size() - 1);
            s.width = sizes[(size_t)ri].first;
            s.height = sizes[(size_t)ri].second;
            const std::vector<double> fpsList =
                FpsList(app.camFormats, s.formatName, s.width, s.height);
            if (!fpsList.empty()) {
                const int fpi = std::min(std::max(app.fpsSel, 0), (int)fpsList.size() - 1);
                s.fps = fpsList[(size_t)fpi];
            }
        }
    }

    s.zoom = app.zoom;
    s.focusAuto = app.focusAuto;
    s.focusValue = app.focusValue;
    s.autoZoom = app.autoZoom;
    s.autoFocus = app.autoFocus;
    s.debounceMs = app.debounceMs;
    s.ocrEnabled = app.ocrEnabled;
    s.ocrMultiScale = app.ocrMultiScale;
    s.ocrIntervalMs = app.ocrIntervalMs;
    s.ocrScalePercent = app.ocrScalePercent;
    s.yoloEnabled = app.yoloEnabled;
    s.yoloConfPercent = app.yoloConfPercent;
    s.symbologies = JoinSymbologies(ResolvedSymbologies(app.symbologies));
    return s;
}

static void ApplyPersistedSettings(AppState& app, const PersistedSettings& s)
{
    app.autoSelectUsb = s.autoSelectUsb;

    // 设备按名称匹配（索引会随插拔变化）
    if (!s.deviceName.empty()) {
        for (size_t i = 0; i < app.devices.size(); ++i) {
            if (app.devices[i].name == s.deviceName) {
                if (app.deviceSel != (int)i) {
                    app.deviceSel = (int)i;
                    RefreshCameraCaps(app, true);
                }
                break;
            }
        }
    }

    const std::vector<std::string> names = FormatNames(app.camFormats);
    int fi = FindStringIndex(names, s.formatName);
    if (fi < 0) fi = names.empty() ? -1 : std::min(std::max(app.formatSel, 0), (int)names.size() - 1);
    if (fi >= 0) app.formatSel = fi;

    if (fi >= 0) {
        const std::string fmt = names[(size_t)fi];
        const std::vector<std::pair<int, int> > sizes = ResolutionList(app.camFormats, fmt);
        int ri = -1;
        for (size_t i = 0; i < sizes.size(); ++i) {
            if (sizes[i].first == s.width && sizes[i].second == s.height) {
                ri = (int)i;
                break;
            }
        }
        if (ri >= 0) app.resolutionSel = ri;

        if (!sizes.empty() && app.resolutionSel < (int)sizes.size()) {
            const int w = sizes[(size_t)app.resolutionSel].first;
            const int h = sizes[(size_t)app.resolutionSel].second;
            const std::vector<double> fpsList = FpsList(app.camFormats, fmt, w, h);
            int fpi = -1;
            for (size_t i = 0; i < fpsList.size(); ++i) {
                if (std::fabs(fpsList[i] - s.fps) < 0.6) {
                    fpi = (int)i;
                    break;
                }
            }
            if (fpi >= 0) app.fpsSel = fpi;
        }
    }

    app.zoom = std::max(app.zoomCap.min, std::min(app.zoomCap.max, s.zoom));
    if (app.focusCap.supported) {
        app.focusAuto = s.focusAuto && app.focusCap.autoSupported;
        app.focusValue =
            std::max(app.focusCap.min, std::min(app.focusCap.max, s.focusValue));
    } else {
        app.focusAuto = false;
    }
    app.autoZoom = s.autoZoom;
    app.autoFocus = s.autoFocus;
    app.ocrEnabled = s.ocrEnabled;
    app.ocrMultiScale = s.ocrMultiScale;
    app.ocrIntervalMs = std::max(200, std::min(10000, s.ocrIntervalMs));
    // 静默时间恒大于采样频率
    app.debounceMs = std::max(app.ocrIntervalMs + 100, std::min(12000, s.debounceMs));
    app.ocrScalePercent = std::max(25, std::min(200, s.ocrScalePercent));
    app.yoloEnabled = s.yoloEnabled;
    app.yoloConfPercent = std::max(5, std::min(95, s.yoloConfPercent));
    app.symbologies = ResolvedSymbologies(SplitSymbologies(s.symbologies));
}

static std::string SettingsFingerprint(const PersistedSettings& s)
{
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s|%d|%s|%d|%d|%.3f|%.3f|%d|%d|%d|%d|%d|%d|%s|%d|%d|%d|%d|%d",
                  s.deviceName.c_str(), s.autoSelectUsb ? 1 : 0, s.formatName.c_str(), s.width,
                  s.height, s.fps, s.zoom, s.focusAuto ? 1 : 0, s.focusValue, s.debounceMs,
                  s.ocrEnabled ? 1 : 0, s.ocrIntervalMs, s.ocrScalePercent, s.symbologies.c_str(),
                  s.autoZoom ? 1 : 0, s.autoFocus ? 1 : 0, s.ocrMultiScale ? 1 : 0,
                  s.yoloEnabled ? 1 : 0, s.yoloConfPercent);
    return std::string(buf);
}

// 配置的可读摘要，写进审计日志
static std::string SettingsSummary(const PersistedSettings& s)
{
    char buf[640];
    std::snprintf(buf, sizeof(buf),
                  "设备=%s；格式=%s；分辨率=%dx%d；帧率=%.1f；变焦=%.2f；对焦=%s%d；静默时间=%dms；文字识别=%s（采样 %dms / %d%% / 多尺度 %s）；目标检测=%s（阈值 %d%%）；码制=%s；自动变焦=%s；自动对焦=%s",
                  s.deviceName.c_str(), s.formatName.c_str(), s.width, s.height, s.fps, s.zoom,
                  s.focusAuto ? "自动" : "手动", s.focusValue, s.debounceMs,
                  s.ocrEnabled ? "开" : "关", s.ocrIntervalMs, s.ocrScalePercent,
                  s.ocrMultiScale ? "开" : "关", s.yoloEnabled ? "开" : "关", s.yoloConfPercent,
                  s.symbologies.c_str(),
                  s.autoZoom ? "开" : "关", s.autoFocus ? "开" : "关");
    return std::string(buf);
}

static void SettingsTick(AppState& app)
{
    static bool initialized = false;
    static std::string savedFingerprint;
    static std::string pendingFingerprint;
    static std::chrono::steady_clock::time_point pendingSince;

    if (!initialized) {
        initialized = true;
        PersistedSettings loaded;
        if (LoadPersistedSettings(loaded)) ApplyPersistedSettings(app, loaded);
        savedFingerprint = SettingsFingerprint(CaptureSettings(app));
        return;
    }

    const std::string fp = SettingsFingerprint(CaptureSettings(app));
    if (fp == savedFingerprint) {
        pendingFingerprint.clear();
        return;
    }
    if (fp != pendingFingerprint) {
        pendingFingerprint = fp;
        pendingSince = std::chrono::steady_clock::now();
        return;
    }
    // 拖动滑块时不要每帧写盘，停稳 600ms 后再保存
    const long long ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - pendingSince)
                             .count();
    if (ms >= 600 && SavePersistedSettings(CaptureSettings(app))) {
        savedFingerprint = fp;
        pendingFingerprint.clear();
        AuditEvent("配置变更", "%s", SettingsSummary(CaptureSettings(app)).c_str());
    }
}

void SaveAppStateSettings(AppState& app)
{
    const PersistedSettings s = CaptureSettings(app);
    SavePersistedSettings(s);
}

CameraConfig BuildConfig(const AppState& app)
{
    CameraConfig cfg;
    const std::vector<std::string> names = FormatNames(app.camFormats);
    if (names.empty()) {
        cfg.width = 1920;
        cfg.height = 1080;
        cfg.fps = 30;
        return cfg;
    }
    const int fi = std::min(std::max(app.formatSel, 0), (int)names.size() - 1);
    const std::string fmt = names[(size_t)fi];
    for (size_t i = 0; i < app.camFormats.size(); ++i) {
        if (app.camFormats[i].name == fmt) {
            cfg.fourcc = app.camFormats[i].fourcc;
            break;
        }
    }
    const std::vector<std::pair<int, int> > sizes = ResolutionList(app.camFormats, fmt);
    if (!sizes.empty()) {
        const int ri = std::min(std::max(app.resolutionSel, 0), (int)sizes.size() - 1);
        cfg.width = sizes[(size_t)ri].first;
        cfg.height = sizes[(size_t)ri].second;
        const std::vector<double> fpsList = FpsList(app.camFormats, fmt, cfg.width, cfg.height);
        if (!fpsList.empty()) {
            const int fpi = std::min(std::max(app.fpsSel, 0), (int)fpsList.size() - 1);
            cfg.fps = (int)std::lround(fpsList[(size_t)fpi]);
        }
    }
    return cfg;
}

// -----------------------------------------------------------------------------
// 录像与识别截图
// -----------------------------------------------------------------------------
// 时间戳格式：YYYYMMDD_HHMMSSmmm（毫秒），作为任务号与目录名的基础
static std::string FormatTimestamp(const std::chrono::system_clock::time_point& tp)
{
    const std::time_t t = std::chrono::system_clock::to_time_t(tp);
    std::tm tmBuf;
#ifdef _WIN32
    localtime_s(&tmBuf, &t);
#else
    localtime_r(&t, &tmBuf);
#endif
    const long long msTotal = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  tp.time_since_epoch())
                                  .count();
    const int ms = (int)(msTotal % 1000);
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%04d%02d%02d_%02d%02d%02d%03d", tmBuf.tm_year + 1900,
                  tmBuf.tm_mon + 1, tmBuf.tm_mday, tmBuf.tm_hour, tmBuf.tm_min, tmBuf.tm_sec, ms);
    return std::string(buf);
}

// 任务编号：去掉分隔符后的17位纯数字，作为全局唯一主键
static std::string TaskCodeFromStamp(const std::string& stamp)
{
    std::string out;
    out.reserve(stamp.size());
    for (size_t i = 0; i < stamp.size(); ++i) {
        if (std::isdigit((unsigned char)stamp[i])) out.push_back(stamp[i]);
    }
    return out;
}

// 截图文件名只保留 ASCII：OpenCV 的 imwrite 在 Windows 上把中文路径当 ANSI，
// 会把文件写成乱码名，导致“打开截图”找不到文件
static std::string AsciiFileTag(const std::string& text)
{
    std::string out;
    for (size_t i = 0; i < text.size() && out.size() < 40; ++i) {
        const unsigned char c = (unsigned char)text[i];
        if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            c == '-' || c == '_') {
            out.push_back((char)c);
        } else if (c == ' ' || c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' ||
                   c == '"' || c == '<' || c == '>' || c == '|') {
            out.push_back('_');
        }
        // 其他（中文等）直接跳过
    }
    return out.empty() ? std::string("code") : out;
}

// -----------------------------------------------------------------------------
// 录像写入器：主线程只投递帧，编码和写盘在工作线程做。
// 分段规则不变——接近 1.8GB 换新文件，永远够不到 AVI 的 4GB 上限。
// -----------------------------------------------------------------------------
static const size_t kRecordQueueMax = 6; // 约 0.2 秒缓冲，够吸收磁盘抖动又不占太多内存

VideoRecorder::~VideoRecorder() { End(); }

// 当前录像分段路径：第 0 段是 session.avi，之后 session_002.avi、session_003.avi…
std::string VideoRecorder::SegmentPath() const
{
    if (segment_ == 0) return dir_ + "/session.avi";
    char buf[32];
    std::snprintf(buf, sizeof(buf), "/session_%03d.avi", segment_ + 1);
    return dir_ + buf;
}

void VideoRecorder::Begin(const std::string& dir, int fps)
{
    End();
    if (dir.empty()) return;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        dir_ = dir;
        fps_ = fps > 0 ? fps : 30;
        stopping_ = false;
        failed_ = false;
        error_.clear();
        segment_ = 0;
        size_ = cv::Size();
    }
    worker_ = std::thread(&VideoRecorder::Run, this);
}

void VideoRecorder::Post(const cv::Mat& frame)
{
    if (frame.empty()) return;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (dir_.empty() || failed_ || stopping_) return;
    }
    // 采集缓冲区下一帧就被覆盖，必须拷一份再交给工作线程
    cv::Mat copy = frame.clone();
    std::unique_lock<std::mutex> lk(mtx_);
    cv_.wait(lk, [this] { return queue_.size() < kRecordQueueMax || stopping_ || failed_; });
    if (stopping_ || failed_) return;
    queue_.push_back(std::move(copy));
    cv_.notify_all();
}

void VideoRecorder::End()
{
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!worker_.joinable()) {
            dir_.clear();
            queue_.clear();
            return;
        }
        stopping_ = true;
    }
    cv_.notify_all();
    worker_.join(); // 工作线程会把队列里剩下的帧写完再退出
    std::lock_guard<std::mutex> lk(mtx_);
    dir_.clear();
    queue_.clear();
    stopping_ = false;
}

bool VideoRecorder::Failed() const
{
    std::lock_guard<std::mutex> lk(mtx_);
    return failed_;
}

std::string VideoRecorder::Error() const
{
    std::lock_guard<std::mutex> lk(mtx_);
    return error_;
}

void VideoRecorder::Run()
{
    for (;;) {
        cv::Mat frame;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [this] { return !queue_.empty() || stopping_; });
            if (queue_.empty()) {
                if (stopping_) break;
                continue;
            }
            frame = std::move(queue_.front());
            queue_.pop_front();
        }
        cv_.notify_all();
        WriteFrame(frame);
    }
    const bool hadFile = writer_.isOpened() || segment_ > 0;
    if (writer_.isOpened()) {
        std::error_code ec;
        const std::string path = SegmentPath();
        const auto bytes = std::filesystem::file_size(path, ec);
        if (!ec) AuditTaskVideo(path, (long long)bytes);
    }
    CloseFile();
    if (hadFile) AuditEvent("录像", "停止录像（共 %d 段）", segment_ + 1);
}

// 安全关闭录像文件：兜住收尾异常，出错只记录红字提示。
void VideoRecorder::CloseFile()
{
    try {
        writer_.release();
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(mtx_);
        error_ = std::string("录像收尾失败：") + e.what();
        AuditEvent("错误", "录像收尾失败：%s", e.what());
    }
}

void VideoRecorder::WriteFrame(const cv::Mat& frame)
{
    if (failed_ || frame.empty()) return;
    try {
        if (writer_.isOpened()) {
            std::error_code ec;
            const std::string segPath = SegmentPath();
            const auto bytes = std::filesystem::file_size(segPath, ec);
            if (!ec && bytes >= 1800ull * 1024 * 1024) {
                AuditTaskVideo(segPath, (long long)bytes);
                CloseFile();
                ++segment_;
                AuditEvent("录像", "第 %d 段达到 %.0f MB，自动切换到新文件", segment_,
                           (double)bytes / (1024.0 * 1024.0));
            }
        }
        if (!writer_.isOpened()) {
            const std::string segPath = SegmentPath();
            writer_.open(segPath, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), (double)fps_,
                         frame.size(), true);
            if (!writer_.isOpened()) {
                AuditEvent("错误", "录像不可用：无法创建 %s", segPath.c_str());
                std::lock_guard<std::mutex> lk(mtx_);
                failed_ = true;
                error_ = "录像不可用：无法创建录像文件";
                return;
            }
            size_ = frame.size();
            const size_t slash = segPath.find_last_of("/\\");
            AuditEvent("录像", "开始第 %d 段：%s", segment_ + 1,
                       slash == std::string::npos ? segPath.c_str() : segPath.c_str() + slash + 1);
        }
        if (frame.size() == size_) writer_.write(frame);
    } catch (const std::exception& e) {
        CloseFile();
        AuditEvent("错误", "录像写入失败：%s；本次任务停止录像", e.what());
        std::lock_guard<std::mutex> lk(mtx_);
        failed_ = true;
        error_ = std::string("录像写入失败：") + e.what();
    }
}

// 开始检测时创建本次会话的保存目录
static void BeginCapture(AppState& app)
{
    app.recorder.End();
    app.captureDir.clear();
    app.recordError.clear();
    app.snapshotSeq = 0;

    std::error_code ec;
    const std::filesystem::path base =
        std::filesystem::path(RuntimeRootDirectory()) / "output" / "captures";
    // 任务号是全局唯一主键：毫秒级时间戳；若目录已存在（同毫秒或时钟回拨）则顺延毫秒
    const std::chrono::system_clock::time_point now = std::chrono::system_clock::now();
    std::string stamp;
    std::filesystem::path dir;
    for (int attempt = 0; attempt < 1000; ++attempt) {
        stamp = FormatTimestamp(now + std::chrono::milliseconds(attempt));
        dir = base / stamp;
        std::error_code existsEc;
        if (!std::filesystem::exists(dir, existsEc) && !existsEc) break;
    }
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        app.recordError = "无法创建保存目录: " + ec.message();
        return;
    }
    app.captureDir = dir.string();

    // 新建一个任务节点，识别记录按任务分组显示；任务编号取本次时间戳
    TaskLog task;
    task.id = app.nextTaskId++;
    task.dir = app.captureDir;
    task.stamp = stamp;
    task.code = TaskCodeFromStamp(stamp);
    app.taskLogs.insert(app.taskLogs.begin(), std::move(task));
    if (app.taskLogs.size() > 20) app.taskLogs.pop_back();

    app.recorder.Begin(app.captureDir, app.recordFps);
}

// 运行中把会话历史同步到当前任务节点
static void SyncCurrentTask(AppState& app)
{
    // 结束后会话仍保留（可手动拍照），识别记录继续同步到当前任务
    if (app.taskLogs.empty() || app.taskLogs[0].dir != app.captureDir) return;
    const std::deque<HistoryEntry>& history = app.session.History();
    if (app.taskLogs[0].entries.size() != history.size()) {
        app.taskLogs[0].entries.assign(history.begin(), history.end());
    }
}

// 停止录像：End 会等工作线程把队列里剩下的帧写完，收尾和登记都在线程里做
static void StopCapture(AppState& app)
{
    app.recorder.End();
}

// 识别成功瞬间：保存一张带识别框的截图，返回文件路径（失败为空）
static std::string SaveSnapshot(AppState& app, const cv::Mat& frame, const HistoryEntry& event)
{
    if (app.captureDir.empty() || frame.empty()) return std::string();

    cv::Mat shot = frame.clone();
    const std::vector<Detection>& results = app.session.Results();
    for (size_t i = 0; i < results.size(); ++i) {
        if (results[i].pts.empty()) continue;
        const cv::Rect box = cv::boundingRect(results[i].pts);
        if (results[i].pts.size() >= 3) {
            std::vector<cv::Point> poly;
            poly.reserve(results[i].pts.size());
            for (size_t k = 0; k < results[i].pts.size(); ++k) {
                poly.push_back(
                    cv::Point(cvRound(results[i].pts[k].x), cvRound(results[i].pts[k].y)));
            }
            cv::polylines(shot, std::vector<std::vector<cv::Point> >(1, poly), true,
                          cv::Scalar(0, 230, 90), 3, cv::LINE_AA);
        } else {
            cv::rectangle(shot, box, cv::Scalar(0, 230, 90), 3, cv::LINE_AA);
        }
        const std::string label = results[i].type + ": " + results[i].data;
        cv::putText(shot, label, cv::Point(box.x, std::max(24, box.y - 10)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 230, 90), 2, cv::LINE_AA);
    }

    // 文字识别框和条码同色（绿色）
    const std::vector<OcrLine>& ocrLines = app.session.OcrLines();
    for (size_t i = 0; i < ocrLines.size(); ++i) {
        const std::vector<cv::Point2f>& pts = ocrLines[i].pts;
        if (pts.size() < 4) continue;
        std::vector<cv::Point> poly;
        poly.reserve(pts.size());
        for (size_t k = 0; k < pts.size(); ++k) {
            poly.push_back(cv::Point(cvRound(pts[k].x), cvRound(pts[k].y)));
        }
        cv::polylines(shot, std::vector<std::vector<cv::Point> >(1, poly), true,
                      cv::Scalar(0, 230, 90), 2, cv::LINE_AA);
    }

    ++app.snapshotSeq;
    char seq[16];
    std::snprintf(seq, sizeof(seq), "%03d", app.snapshotSeq);
    // 识别记录现在是 JSON，文件名用短类型名，避免把整段 JSON 塞进文件名
    std::string fileTag;
    if (!event.data.empty() && event.data[0] == '{') {
        fileTag = (event.type == "文字") ? "text" : "rec";
    } else {
        fileTag = AsciiFileTag(event.type + "_" + event.data);
    }
    const std::string path = app.captureDir + "/snap_" + seq + "_" + fileTag + ".png";
    if (!cv::imwrite(path, shot)) return std::string();
    return path;
}

// -----------------------------------------------------------------------------
// 记录页：浏览 output/captures 下的历史会话
// -----------------------------------------------------------------------------
static std::string FormatStamp(const std::string& name)
{
    // 新目录：YYYYMMDD_HHMMSSmmm，显示到毫秒
    if (name.size() >= 18 && name[8] == '_') {
        return name.substr(0, 4) + "-" + name.substr(4, 2) + "-" + name.substr(6, 2) + " " +
               name.substr(9, 2) + ":" + name.substr(11, 2) + ":" + name.substr(13, 2) + "." +
               name.substr(15, 3);
    }
    // 旧目录：YYYYMMDD_HHMMSS
    if (name.size() >= 15 && name[8] == '_') {
        return name.substr(0, 4) + "-" + name.substr(4, 2) + "-" + name.substr(6, 2) + " " +
               name.substr(9, 2) + ":" + name.substr(11, 2) + ":" + name.substr(13, 2);
    }
    return name;
}

// 操作提示音：用不同音高区分开始 / 暂停 / 结束，放到后台线程避免 Beep 阻塞界面
static void PlayNotes(const std::vector<std::pair<int, int> >& notes)
{
#ifdef _WIN32
    std::thread([notes]() {
        for (size_t i = 0; i < notes.size(); ++i) {
            Beep((DWORD)notes[i].first, (DWORD)notes[i].second);
        }
    }).detach();
#else
    (void)notes;
    std::fputc('\a', stderr);
    std::fflush(stderr);
#endif
}

// 识别到新码：短促一声“哔”（频率压低，避免高频刺耳）
static void PlayRecognitionSound()
{
    PlayNotes({{700, 110}});
}

static void PlayStartSound()
{
    PlayNotes({{1000, 220}}); // 单音：开始
}

static void PlayPauseSound()
{
    PlayNotes({{520, 300}}); // 低单音：暂停
}

static void PlayStopSound()
{
    PlayNotes({{800, 150}, {400, 320}}); // 下行：结束
}

static std::string HumanSize(long long bytes)
{
    char buf[32];
    if (bytes >= 1024LL * 1024 * 1024) {
        std::snprintf(buf, sizeof(buf), "%.1f GB", (double)bytes / (1024.0 * 1024 * 1024));
    } else if (bytes >= 1024LL * 1024) {
        std::snprintf(buf, sizeof(buf), "%.1f MB", (double)bytes / (1024.0 * 1024));
    } else {
        std::snprintf(buf, sizeof(buf), "%.0f KB", (double)bytes / 1024.0);
    }
    return std::string(buf);
}

static std::string FileNameOf(const std::string& path)
{
    const size_t p = path.find_last_of("/\\");
    return p == std::string::npos ? path : path.substr(p + 1);
}

static void RefreshRecords(AppState& app)
{
    app.records.clear();
    app.recordSel = -1;
    app.shotSel = -1;
    app.previewPath.clear();
    app.previewTex = 0;

    std::error_code ec;
    const std::filesystem::path base =
        std::filesystem::path(RuntimeRootDirectory()) / "output" / "captures";
    if (!std::filesystem::is_directory(base, ec)) return;

    for (const auto& entry : std::filesystem::directory_iterator(base, ec)) {
        if (ec) break;
        if (!entry.is_directory()) continue;
        RecordSession rs;
        rs.dir = entry.path().string();
        rs.name = entry.path().filename().string();
        std::vector<std::string> videos;
        for (const auto& f : std::filesystem::directory_iterator(entry.path(), ec)) {
            if (ec) break;
            if (!f.is_regular_file()) continue;
            const std::string ext = f.path().extension().string();
            if (ext == ".png") {
                rs.snapshots.push_back(f.path().string());
            } else if (ext == ".avi" || ext == ".mp4") {
                videos.push_back(f.path().string());
            }
        }
        std::sort(rs.snapshots.begin(), rs.snapshots.end());
        // 录像可能自动分成多段：大小累加显示，“打开录像”打开第一段，其余在文件夹里
        std::sort(videos.begin(), videos.end());
        if (!videos.empty()) {
            rs.video = videos.front();
            for (const auto& v : videos) {
                std::error_code fec;
                rs.videoBytes += (long long)std::filesystem::file_size(v, fec);
            }
        }
        app.records.push_back(rs);
    }
    std::sort(app.records.begin(), app.records.end(),
              [](const RecordSession& a, const RecordSession& b) { return a.name > b.name; });
}

bool StartSession(AppState& app)
{
    // 注册校验：未注册 / 已过期不允许开始检测
    if (app.machineCode.empty()) {
        app.machineCode = MachineCode();
        app.license = CheckLicense();
    }
    if (!app.license.registered) {
        app.startError = app.license.expired ? "授权已过期，请重新注册" : "软件未注册，请先完成注册";
        app.licenseDialogOpen = true;
        AuditEvent("错误", "开始检测被拒绝：%s", app.license.message.c_str());
        return false;
    }

    app.startError.clear();
    if (app.deviceSel < 0 || app.deviceSel >= (int)app.devices.size()) {
        app.startError = "没有可用的摄像头，请先插好设备后点刷新";
        AuditEvent("错误", "开始检测失败：%s", app.startError.c_str());
        return false;
    }
    const CameraConfig cfg = BuildConfig(app);
    const int index = app.devices[(size_t)app.deviceSel].index;
    std::string err;
    // 必须在 Open 之前设置：统一采样间隔、条码类型、文字识别配置
    app.session.SetSymbologies(ResolvedSymbologies(app.symbologies));
    // 条码与文字共用同一个采样间隔，不再逐帧扫条码
    app.session.SetRecognitionInterval(app.ocrIntervalMs);
    app.session.SetOcr(app.ocrEnabled, ModelDirectory(), app.ocrScalePercent / 100.0f);
    app.session.SetOcrMultiScale(app.ocrMultiScale);
    app.session.SetYolo(app.yoloEnabled, ModelDirectory(), app.yoloConfPercent / 100.0f);
    if (!app.session.Open(index, cfg, err)) {
        app.startError = err.empty() ? "打开摄像头失败" : err;
        AuditEvent("错误", "开始检测失败：%s", app.startError.c_str());
        return false;
    }
    // 静默时间必须大于采样频率，配置异常时也以这个规则为准
    app.session.SetDebounceMs(std::max(app.debounceMs, app.ocrIntervalMs + 100));
    app.session.SetZoom(app.zoom);
    if (app.session.FocusSupported()) {
        if (app.focusAuto) {
            app.session.SetFocusAuto(true);
        } else {
            app.session.SetFocus(app.focusValue);
        }
    }
    // 自动变焦 / 自动对焦：放在手动设置之后，避免被手动值覆盖
    app.session.SetAutoZoom(app.autoZoom && app.session.HardwareZoomSupported());
    app.session.SetAutoFocus(app.autoFocus && app.session.FocusSupported());
    app.autoHint.clear();
    app.recordFps = cfg.fps;
    BeginCapture(app);
    app.runState = AppState::RunState::Running;
    app.page = AppState::Page::Detect;

    // 审计：登记本次任务（任务号、设备、分辨率、操作人），后续识别/录像都挂到该任务下
    const PersistedSettings settings = CaptureSettings(app);
    if (!app.taskLogs.empty() && !app.captureDir.empty()) {
        AuditTaskBegin(app.taskLogs.front().code, app.captureDir, settings.deviceName,
                       settings.formatName, settings.width, settings.height, settings.fps,
                       SettingsSummary(settings));
    }
    AuditEvent("操作", "开始检测");
    return true;
}

// -----------------------------------------------------------------------------
// 开始页
// -----------------------------------------------------------------------------
static bool DeviceComboGetter(void* data, int idx, const char** out)
{
    const std::vector<DeviceInfo>* list = (const std::vector<DeviceInfo>*)data;
    if (idx < 0 || idx >= (int)list->size()) return false;
    *out = (*list)[idx].name.c_str();
    return true;
}

static void DrawStartPage(AppState& app)
{
    // 设备被外部改动/首次进入时，补齐能力列表
    RefreshCameraCaps(app, false);
    app.symbologies = ResolvedSymbologies(app.symbologies);

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    // 大屏用宽面板、左右两栏，避免小卡片 + 滚动条
    const float cardW = std::min(920.0f * g_uiScale, vp->WorkSize.x - 80.0f);
    const float cardH = std::min(780.0f * g_uiScale, vp->WorkSize.y - 60.0f);
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + (vp->WorkSize.x - cardW) * 0.5f,
                                  vp->WorkPos.y + (vp->WorkSize.y - cardH) * 0.5f),
                            ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(cardW, cardH), ImGuiCond_Always);
    ImGui::Begin("##start", nullptr,
                 ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                     ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                     ImGuiWindowFlags_NoSavedSettings);

    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.35f, 0.90f, 0.65f, 1.0f));
    ImGui::SetWindowFontScale(1.35f);
    ImGui::TextUnformatted("视觉标准化管理系统");
    ImGui::SetWindowFontScale(1.0f);
    ImGui::PopStyleColor();
    ImGui::TextDisabled("选择摄像头与采集参数，点击开始进入检测");

    // 注册状态：未注册时红字提示并提供注册入口
    ImGui::Spacing();
    if (app.license.registered) {
        ImGui::TextColored(kTextGreen, "%s", app.license.message.c_str());
    } else {
        ImGui::TextColored(kTextRed, "%s", app.license.message.c_str());
        ImGui::SameLine();
        if (ImGui::SmallButton("注册 / 激活")) app.licenseDialogOpen = true;
    }
    ImGui::TextDisabled("机器码：%s", app.machineCode.c_str());
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    // 高 DPI / 小窗口时配置区可滚动，保证底部按钮始终可见
    const float btnW = 180.0f * g_uiScale;
    const float btnH = 46.0f * g_uiScale;
    const float btnGap = 14.0f * g_uiScale;
    const float footerH = btnH + ImGui::GetTextLineHeightWithSpacing() * 2.2f;
    ImGui::BeginChild("##cfg", ImVec2(0, -footerH), false);

    // 两栏：左=摄像头与画面，右=识别设置
    const float colGap = 28.0f * g_uiScale;
    const float colW = std::max(240.0f * g_uiScale,
                                (ImGui::GetContentRegionAvail().x - colGap) * 0.5f);

    ImGui::BeginGroup(); // 左栏
    ImGui::TextUnformatted("摄像头");
    ImGui::SetNextItemWidth(colW - 74.0f * g_uiScale);
    if (app.devices.empty()) {
        ImGui::TextDisabled("(未发现摄像头)");
    } else {
        if (ImGui::Combo("##device", &app.deviceSel, DeviceComboGetter, (void*)&app.devices,
                         (int)app.devices.size())) {
            app.autoSelectUsb = false; // 用户主动选择后，下次启动按名称恢复该设备
            RefreshCameraCaps(app, true);
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("刷新")) {
        RefreshDevicesImpl(app);
        app.notice = "设备列表已刷新";
    }

    const std::vector<std::string> formatNames = FormatNames(app.camFormats);
    int formatIdx = formatNames.empty()
                        ? -1
                        : std::min(std::max(app.formatSel, 0), (int)formatNames.size() - 1);
    if (formatIdx >= 0) app.formatSel = formatIdx;

    ImGui::Spacing();
    ImGui::TextUnformatted("采样格式");
    ImGui::SetNextItemWidth(colW);
    if (ImGui::Combo("##fmt", &app.formatSel, StringListGetter, (void*)&formatNames,
                     (int)formatNames.size())) {
        app.resolutionSel = 0;
        app.fpsSel = 0;
        formatIdx = std::min(std::max(app.formatSel, 0), (int)formatNames.size() - 1);
    }
    if (formatNames.empty()) ImGui::TextDisabled("(未读取到支持的格式)");

    const std::string formatName =
        formatIdx < 0 ? std::string() : formatNames[(size_t)formatIdx];

    ImGui::Spacing();
    ImGui::TextUnformatted("分辨率");
    const std::vector<std::pair<int, int> > sizes = ResolutionList(app.camFormats, formatName);
    if (!sizes.empty()) {
        app.resolutionSel = std::min(std::max(app.resolutionSel, 0), (int)sizes.size() - 1);
    }
    std::vector<std::string> resLabels;
    for (size_t i = 0; i < sizes.size(); ++i) {
        resLabels.push_back(ResolutionLabel(sizes[i].first, sizes[i].second));
    }
    ImGui::SetNextItemWidth(colW);
    if (ImGui::Combo("##res", &app.resolutionSel, StringListGetter, (void*)&resLabels,
                     (int)resLabels.size())) {
        app.fpsSel = 0;
    }
    if (resLabels.empty()) ImGui::TextDisabled("(未读取到支持的分辨率)");

    ImGui::Spacing();
    ImGui::TextUnformatted("帧率");
    const int resIdx = sizes.empty() ? -1
                                     : std::min(std::max(app.resolutionSel, 0),
                                                (int)sizes.size() - 1);
    const int curW = resIdx < 0 ? 0 : sizes[(size_t)resIdx].first;
    const int curH = resIdx < 0 ? 0 : sizes[(size_t)resIdx].second;
    const std::vector<double> fpsValues = FpsList(app.camFormats, formatName, curW, curH);
    if (!fpsValues.empty()) {
        app.fpsSel = std::min(std::max(app.fpsSel, 0), (int)fpsValues.size() - 1);
    }
    std::vector<std::string> fpsLabels;
    for (size_t i = 0; i < fpsValues.size(); ++i) fpsLabels.push_back(FpsLabel(fpsValues[i]));
    ImGui::SetNextItemWidth(colW);
    ImGui::Combo("##fps", &app.fpsSel, StringListGetter, (void*)&fpsLabels,
                 (int)fpsLabels.size());
    if (fpsLabels.empty()) ImGui::TextDisabled("(该分辨率下未报告帧率，按设备默认)");

    ImGui::Spacing();
    ImGui::TextUnformatted("放大倍数");
    {
        const std::vector<float> zoomValues = ZoomOptions(app.zoomCap);
        std::vector<std::string> zoomLabels;
        int zoomSel = 0;
        for (size_t i = 0; i < zoomValues.size(); ++i) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.2fx", zoomValues[i]);
            zoomLabels.push_back(buf);
            if (zoomValues[i] <= app.zoom + 0.001f) zoomSel = (int)i;
        }
        ImGui::SetNextItemWidth(colW);
        if (ImGui::Combo("##zoom", &zoomSel, StringListGetter, (void*)&zoomLabels,
                         (int)zoomLabels.size())) {
            app.zoom = zoomValues[(size_t)zoomSel];
            app.autoZoom = false; // 手动选倍率即退出自动变焦
        }
        ImGui::TextDisabled(app.zoomCap.hardware
                                ? "范围来自摄像头硬件变焦能力"
                                : "摄像头不支持硬件变焦，使用数字变焦（1x–4x）");
        // 自动变焦：按清晰度自动找最清晰的倍率（数字变焦只是裁剪，不启用）
        ImGui::Checkbox("自动变焦", &app.autoZoom);
        ImGui::SameLine();
        ImGui::TextDisabled(app.zoomCap.hardware ? "按清晰度自动找最佳倍率"
                                                 : "需要摄像头支持硬件变焦");
        if (!app.zoomCap.hardware) app.autoZoom = false;
    }

    // 对焦：只在硬件支持对焦时显示
    if (app.focusCap.supported) {
        ImGui::Spacing();
        ImGui::TextUnformatted("对焦");
        // 自动对焦：开始检测后硬件AF优先，不够清晰再用软件扫描兜底
        ImGui::Checkbox("自动对焦", &app.autoFocus);
        ImGui::SameLine();
        ImGui::TextDisabled("硬件AF优先，不足时软件扫描");
        if (app.focusCap.autoSupported) {
            ImGui::Checkbox("硬件AF", &app.focusAuto);
        } else {
            app.focusAuto = false;
            ImGui::TextDisabled("该设备只支持手动对焦");
        }
        ImGui::SetNextItemWidth(colW);
        ImGui::BeginDisabled(app.focusAuto && app.focusCap.autoSupported);
        if (ImGui::SliderInt("##focus", &app.focusValue, app.focusCap.min, app.focusCap.max)) {
            app.focusAuto = false; // 手动拖动即切到手动对焦
            app.autoFocus = false; // 手动接管，退出自动对焦
        }
        ImGui::EndDisabled();
    }

    ImGui::EndGroup(); // 左栏结束
    ImGui::SameLine(0.0f, colGap);
    ImGui::BeginGroup(); // 右栏
    const float colX = ImGui::GetCursorPosX();

    ImGui::TextUnformatted("静默时间");
    ImGui::SameLine();
    // 条码类型多选入口放在同一行右侧；文字识别 / 目标检测开关在右栏单独列出
    const std::vector<std::string>& allSym = AllBarcodeSymbologies();
    const int symTotal = (int)allSym.size();
    const int symCount = (int)app.symbologies.size();
    char symButton[48];
    if (symCount >= symTotal) {
        std::snprintf(symButton, sizeof(symButton), "条码类型: 全部");
    } else {
        std::snprintf(symButton, sizeof(symButton), "条码类型: %d/%d", symCount, symTotal);
    }
    const float symBtnW = 150.0f * g_uiScale;
    ImGui::SetCursorPosX(colX + colW - symBtnW);
    if (ImGui::Button(symButton, ImVec2(symBtnW, 0))) ImGui::OpenPopup("##symbology_popup");
    if (ImGui::BeginPopup("##symbology_popup")) {
        ImGui::TextDisabled("勾选需要识别的条码类型，至少保留一种");
        for (size_t i = 0; i < allSym.size(); ++i) {
            const std::vector<std::string>::iterator it =
                std::find(app.symbologies.begin(), app.symbologies.end(), allSym[i]);
            const bool checked = (it != app.symbologies.end());
            bool value = checked;
            ImGui::BeginDisabled(checked && app.symbologies.size() <= 1);
            const bool changed = ImGui::Checkbox(SymbologyLabel(allSym[i]).c_str(), &value);
            ImGui::EndDisabled();
            if (changed) {
                if (value) app.symbologies.push_back(allSym[i]);
                else app.symbologies.erase(it);
            }
            if (i % 2 == 0) ImGui::SameLine(150.0f * g_uiScale);
        }
        ImGui::EndPopup();
    }
    ImGui::SetNextItemWidth(colW);
    // 静默时间必须大于采样频率，否则采样周期会盖过静默时间，设置没有意义
    const int minDebounce = std::min(12000, std::max(200, app.ocrIntervalMs + 100));
    if (app.debounceMs < minDebounce) app.debounceMs = minDebounce;
    ImGui::SliderInt("##debounce", &app.debounceMs, minDebounce, 12000, "%d ms");
    ImGui::TextDisabled("需大于采样频率；码离开后再出现、或画面变化超过该时间才重复记录");

    ImGui::Spacing();
    ImGui::TextDisabled("识别采样频率（条码与文字共用）");
    ImGui::SetNextItemWidth(colW);
    if (ImGui::SliderInt("##ocrInterval", &app.ocrIntervalMs, 200, 10000, "每 %d ms 一帧")) {
        // 采样变慢时自动抬高静默时间，始终保证“静默 > 采样”
        if (app.debounceMs <= app.ocrIntervalMs) {
            app.debounceMs = std::min(12000, app.ocrIntervalMs + 500);
        }
    }
    ImGui::TextDisabled("不必每帧都采集；调大后静默时间会自动跟着抬高");

    ImGui::Spacing();
    ImGui::Checkbox("文字识别（PP-OCRv6）", &app.ocrEnabled);
    ImGui::SameLine();
    ImGui::TextDisabled("%s", app.ocrEnabled ? "启用（开始检测后加载模型）" : "已关闭");
    ImGui::BeginDisabled(!app.ocrEnabled);
    ImGui::Checkbox("多尺度放大对比", &app.ocrMultiScale);
    ImGui::SameLine();
    ImGui::TextDisabled("原图/2x/5x/10x 各认一次，取置信度最高");
    ImGui::BeginDisabled(app.ocrMultiScale);
    ImGui::TextDisabled("采样缩放（多尺度开启时不用）");
    ImGui::SetNextItemWidth(colW);
    ImGui::SliderInt("##ocrScale", &app.ocrScalePercent, 25, 200, "%d%%");
    ImGui::TextDisabled("100%% = 待检区原图；调大是先放大再识别");
    ImGui::EndDisabled();
    ImGui::TextDisabled("多尺度更准但更慢；放大倍数受检测分辨率上限约束");
    ImGui::EndDisabled();

    ImGui::Spacing();
    ImGui::Checkbox("目标检测（YOLO11n）", &app.yoloEnabled);
    ImGui::SameLine();
    ImGui::TextDisabled("%s", app.yoloEnabled ? "启用（开始检测后加载模型）" : "已关闭");
    ImGui::BeginDisabled(!app.yoloEnabled);
    ImGui::TextDisabled("置信度阈值");
    ImGui::SetNextItemWidth(colW);
    ImGui::SliderInt("##yoloConf", &app.yoloConfPercent, 5, 95, "%d%%");
    ImGui::TextDisabled("低于该分数的目标不显示；调高更干净，调低更少漏检");
    ImGui::EndDisabled();
    ImGui::EndGroup(); // 右栏结束

    ImGui::Spacing();
    ImGui::Spacing();
    ImGui::EndChild();

    ImGui::SetCursorPosX((ImGui::GetWindowWidth() - (btnW * 2.0f + btnGap)) * 0.5f);
    PushButtonPalette(kGreen, kGreenHover, kGreenActive);
    if (ImGui::Button("开始检测", ImVec2(btnW, btnH))) {
        if (StartSession(app)) PlayStartSound();
    }
    ImGui::PopStyleColor(3);
    ImGui::SameLine(0.0f, btnGap);
    PushButtonPalette(kBlue, kBlueHover, kBlueActive);
    if (ImGui::Button("查看记录", ImVec2(btnW, btnH))) {
        RefreshRecords(app);
        app.page = AppState::Page::Records;
    }
    ImGui::PopStyleColor(3);

    if (!app.startError.empty()) {
        ImGui::Spacing();
        ImGui::PushStyleColor(ImGuiCol_Text, kTextRed);
        ImGui::TextWrapped("%s", app.startError.c_str());
        ImGui::PopStyleColor();
    } else if (!app.notice.empty()) {
        ImGui::Spacing();
        ImGui::TextDisabled("%s", app.notice.c_str());
    }

    ImGui::End();
}

// -----------------------------------------------------------------------------
// 检测页
// -----------------------------------------------------------------------------
enum class ButtonIcon
{
    Play,
    Pause,
    Stop
};

// 带图标的文字按钮（图标用 drawList 绘制，不依赖字体符号）
static bool IconTextButton(const char* id, const char* label, ButtonIcon icon)
{
    const float textH = ImGui::GetTextLineHeight();
    const float iconW = textH * 0.66f;
    const float gap = 6.0f * g_uiScale;
    const ImVec2 textSize = ImGui::CalcTextSize(label);
    const ImVec2 pad = ImGui::GetStyle().FramePadding;
    const ImVec2 size(iconW + gap + textSize.x + pad.x * 2.0f, 0.0f);
    const bool pressed = ImGui::Button((std::string("##") + id).c_str(), size);

    const ImVec2 p0 = ImGui::GetItemRectMin();
    const ImVec2 p1 = ImGui::GetItemRectMax();
    const float cy = (p0.y + p1.y) * 0.5f;
    const float x = p0.x + pad.x;
    const ImU32 col = ImGui::GetColorU32(ImGuiCol_Text);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float half = textH * 0.30f;

    if (icon == ButtonIcon::Play) {
        dl->AddTriangleFilled(ImVec2(x, cy - half), ImVec2(x, cy + half), ImVec2(x + iconW, cy),
                              col);
    } else if (icon == ButtonIcon::Pause) {
        const float barW = iconW * 0.30f;
        dl->AddRectFilled(ImVec2(x, cy - half), ImVec2(x + barW, cy + half), col, 1.0f);
        dl->AddRectFilled(ImVec2(x + iconW - barW, cy - half), ImVec2(x + iconW, cy + half), col,
                          1.0f);
    } else {
        dl->AddRectFilled(ImVec2(x, cy - half), ImVec2(x + iconW, cy + half), col, 2.0f);
    }
    dl->AddText(ImVec2(x + iconW + gap, cy - textSize.y * 0.5f), col, label);
    return pressed;
}

// 小的“图片”图标按钮：打开识别截图
static bool ImageIconButton(const char* id)
{
    const float h = ImGui::GetTextLineHeight();
    const bool pressed = ImGui::InvisibleButton(id, ImVec2(h, h));
    const ImVec2 p0 = ImGui::GetItemRectMin();
    const ImVec2 p1 = ImGui::GetItemRectMax();
    const ImU32 col =
        ImGui::GetColorU32(ImGui::IsItemHovered() ? ImGuiCol_Text : ImGuiCol_TextDisabled);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float pad = h * 0.16f;
    const ImVec2 a(p0.x + pad, p0.y + pad);
    const ImVec2 b(p1.x - pad, p1.y - pad);
    dl->AddRect(a, b, col, 2.0f, 0, 1.4f);
    const float baseY = b.y - 1.5f;
    dl->AddTriangleFilled(ImVec2(a.x + 1.5f, baseY),
                          ImVec2(a.x + (b.x - a.x) * 0.40f, a.y + (b.y - a.y) * 0.42f),
                          ImVec2(a.x + (b.x - a.x) * 0.62f, baseY), col);
    dl->AddTriangleFilled(ImVec2(a.x + (b.x - a.x) * 0.52f, baseY),
                          ImVec2(a.x + (b.x - a.x) * 0.76f, a.y + (b.y - a.y) * 0.50f),
                          ImVec2(b.x - 1.5f, baseY), col);
    dl->AddCircleFilled(ImVec2(b.x - (b.x - a.x) * 0.20f, a.y + (b.y - a.y) * 0.20f), h * 0.07f,
                        col);
    return pressed;
}

// 待检区：居中的取景框，提示操作员把条码放进去
static void DrawScanGuide(const ImVec2& origin, const ImVec2& size)
{
    if (size.x < 120.0f || size.y < 120.0f) return;

    const float w = size.x * kInspectionRoiWidth;
    const float h = size.y * kInspectionRoiHeight;
    const ImVec2 p0(origin.x + (size.x - w) * 0.5f, origin.y + (size.y - h) * 0.5f);
    const ImVec2 p1(p0.x + w, p0.y + h);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float g = g_uiScale;
    const ImU32 edge = IM_COL32(90, 200, 255, 70);
    const ImU32 mark = IM_COL32(110, 225, 255, 230);
    dl->AddRect(p0, p1, edge, 4.0f * g, 0, 1.0f * g);

    // 四角加粗，避免框线与识别结果框混淆
    const float len = std::min(30.0f * g, std::min(w, h) * 0.22f);
    const float thick = 2.4f * g;
    auto corner = [&](const ImVec2& p, float dx, float dy) {
        dl->AddLine(p, ImVec2(p.x + dx * len, p.y), mark, thick);
        dl->AddLine(p, ImVec2(p.x, p.y + dy * len), mark, thick);
    };
    corner(p0, 1.0f, 1.0f);
    corner(ImVec2(p1.x, p0.y), -1.0f, 1.0f);
    corner(ImVec2(p0.x, p1.y), 1.0f, -1.0f);
    corner(p1, -1.0f, -1.0f);

    const char* tip = "待检区：请把条码 / 二维码放入框内";
    const ImVec2 ts = ImGui::CalcTextSize(tip);
    ImVec2 tp(p0.x + (w - ts.x) * 0.5f, p1.y + 8.0f * g);
    if (tp.y + ts.y > origin.y + size.y) tp.y = p0.y - ts.y - 8.0f * g;
    dl->AddText(tp, IM_COL32(110, 225, 255, 200), tip);
}

static void DrawOverlays(const std::vector<Detection>& results,
                         const std::vector<OcrLine>& ocrLines, const std::vector<YoloBox>& boxes,
                         const ImVec2& origin, float scale)
{
    if (results.empty() && ocrLines.empty() && boxes.empty()) return;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float fontSize = ImGui::GetFontSize();
    ImFont* font = ImGui::GetFont();

    for (size_t i = 0; i < results.size(); ++i) {
        const Detection& d = results[i];
        if (d.pts.empty()) continue;

        const ImU32 color = d.fresh ? IM_COL32(0, 230, 90, 255) : IM_COL32(235, 200, 60, 255);

        float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
        for (size_t k = 0; k < d.pts.size(); ++k) {
            minX = std::min(minX, d.pts[k].x);
            minY = std::min(minY, d.pts[k].y);
            maxX = std::max(maxX, d.pts[k].x);
            maxY = std::max(maxY, d.pts[k].y);
        }

        // 按实际码的四角画（斜放的条码跟着旋转），点数不足时才退回轴对齐框
        if (d.pts.size() >= 3) {
            ImVec2 pts[16];
            const size_t n = std::min<size_t>(d.pts.size(), 16);
            for (size_t k = 0; k < n; ++k) {
                pts[k] = ImVec2(origin.x + d.pts[k].x * scale, origin.y + d.pts[k].y * scale);
            }
            dl->AddPolyline(pts, (int)n, color, ImDrawFlags_Closed, 2.2f * g_uiScale);
        } else {
            dl->AddRect(ImVec2(origin.x + minX * scale, origin.y + minY * scale),
                        ImVec2(origin.x + maxX * scale, origin.y + maxY * scale), color, 0.0f, 0,
                        2.2f * g_uiScale);
        }

        // 标签：优先放在框上方
        char label[160];
        std::snprintf(label, sizeof(label), "%s: %s%s", d.type.c_str(), d.data.c_str(),
                      d.fresh ? "" : "  [dup]");
        const ImVec2 ts = font->CalcTextSizeA(fontSize, 1e9f, 0.0f, label);
        float lx = origin.x + minX * scale;
        float ly = origin.y + minY * scale - ts.y - 8.0f * g_uiScale;
        if (ly < origin.y) ly = origin.y + maxY * scale + 6.0f * g_uiScale;
        lx = std::max(origin.x, std::min(lx, origin.x + 4096.0f - ts.x));
        dl->AddRectFilled(ImVec2(lx - 4.0f * g_uiScale, ly - 2.0f * g_uiScale),
                          ImVec2(lx + ts.x + 4.0f * g_uiScale, ly + ts.y + 2.0f * g_uiScale),
                          IM_COL32(0, 0, 0, 210), 3.0f * g_uiScale);
        dl->AddText(font, fontSize, ImVec2(lx, ly), color, label);
    }

    // 文字识别框：和条码同一套配色（绿=刚记入，黄=静默中），不加文字标签避免画面太乱
    for (size_t i = 0; i < ocrLines.size(); ++i) {
        const std::vector<cv::Point2f>& p = ocrLines[i].pts;
        if (p.size() < 3) continue;
        ImVec2 pts[16];
        const size_t n = std::min<size_t>(p.size(), 16);
        for (size_t k = 0; k < n; ++k) {
            pts[k] = ImVec2(origin.x + p[k].x * scale, origin.y + p[k].y * scale);
        }
        const ImU32 ocrColor =
            ocrLines[i].fresh ? IM_COL32(0, 230, 90, 255) : IM_COL32(235, 200, 60, 255);
        dl->AddPolyline(pts, (int)n, ocrColor, ImDrawFlags_Closed, 2.2f * g_uiScale);
    }

    // 目标检测框：蓝色区别于条码/文字的绿黄，带类别名与分数
    for (size_t i = 0; i < boxes.size(); ++i) {
        const YoloBox& b = boxes[i];
        const ImVec2 p1(origin.x + b.rect.x * scale, origin.y + b.rect.y * scale);
        const ImVec2 p2(origin.x + (b.rect.x + b.rect.width) * scale,
                        origin.y + (b.rect.y + b.rect.height) * scale);
        const ImU32 color = IM_COL32(80, 170, 255, 255);
        dl->AddRect(p1, p2, color, 0.0f, 0, 2.2f * g_uiScale);

        char label[160];
        std::snprintf(label, sizeof(label), "%s %.2f", b.name.c_str(), b.score);
        const ImVec2 ts = font->CalcTextSizeA(fontSize, 1e9f, 0.0f, label);
        float ly = p1.y - ts.y - 8.0f * g_uiScale;
        if (ly < origin.y) ly = p2.y + 6.0f * g_uiScale;
        const float lx = std::max(origin.x, p1.x);
        dl->AddRectFilled(ImVec2(lx - 4.0f * g_uiScale, ly - 2.0f * g_uiScale),
                          ImVec2(lx + ts.x + 4.0f * g_uiScale, ly + ts.y + 2.0f * g_uiScale),
                          IM_COL32(0, 0, 0, 210), 3.0f * g_uiScale);
        dl->AddText(font, fontSize, ImVec2(lx, ly), color, label);
    }
}

// -----------------------------------------------------------------------------
// 识别记录里的 JSON 解析（我们自己生成的格式：codes[] / ocr[]）
// -----------------------------------------------------------------------------
struct RecognitionView
{
    std::vector<std::pair<std::string, std::string> > codes; // 类型, 内容
    std::vector<std::string> texts;
};

// 读取一段 JSON 字符串（pos 指向开引号之后，结束时指向闭引号之后）
static bool ReadJsonString(const std::string& s, size_t& pos, std::string& out)
{
    out.clear();
    for (; pos < s.size(); ++pos) {
        const char c = s[pos];
        if (c == '"') {
            ++pos;
            return true;
        }
        if (c == '\\' && pos + 1 < s.size()) {
            ++pos;
            switch (s[pos]) {
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            default: out += s[pos]; break;
            }
        } else {
            out += c;
        }
    }
    return false;
}

static bool ParseRecognitionJson(const std::string& data, RecognitionView& out)
{
    out.codes.clear();
    out.texts.clear();
    if (data.size() < 2 || data[0] != '{') return false;

    const std::string keyCodes = "\"codes\":[";
    size_t pos = data.find(keyCodes);
    if (pos != std::string::npos) {
        pos += keyCodes.size();
        for (;;) {
            const size_t t = data.find("\"type\":\"", pos);
            if (t == std::string::npos) break;
            size_t p = t + 8;
            std::string type;
            if (!ReadJsonString(data, p, type)) break;
            const size_t d = data.find("\"data\":\"", p);
            if (d == std::string::npos) break;
            size_t q = d + 8;
            std::string value;
            if (!ReadJsonString(data, q, value)) break;
            out.codes.push_back(std::make_pair(type, value));
            pos = q;
        }
    }

    const std::string keyOcr = "\"ocr\":[";
    pos = data.find(keyOcr);
    if (pos != std::string::npos) {
        pos += keyOcr.size();
        for (;;) {
            const size_t t = data.find("\"text\":\"", pos);
            if (t == std::string::npos) break;
            size_t p = t + 8;
            std::string text;
            if (!ReadJsonString(data, p, text)) break;
            out.texts.push_back(text);
            pos = p;
        }
    }
    return !out.codes.empty() || !out.texts.empty();
}

static void DrawLogContent(AppState& app)
{
    ImGui::PushStyleColor(ImGuiCol_Text, kTextBlue);
    ImGui::TextUnformatted("识别记录");
    ImGui::PopStyleColor();
    ImGui::SameLine();
    ImGui::TextDisabled("(%d 个任务)", (int)app.taskLogs.size());
    if (!app.captureDir.empty()) {
        ImGui::SameLine();
        if (app.runState == AppState::RunState::Running) {
            ImGui::TextColored(kTextGreen, "● 录制中");
        } else if (app.runState == AppState::RunState::Paused) {
            ImGui::TextColored(kTextYellow, "● 已暂停");
        } else {
            ImGui::TextDisabled("● 已结束（可拍照识别）");
        }
    }
    // 目录创建的错在主线程，编码写盘的错在录像线程，两边合起来显示
    const std::string recordError =
        app.recordError.empty() ? app.recorder.Error() : app.recordError;
    if (!recordError.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, kTextRed);
        ImGui::TextWrapped("%s", recordError.c_str());
        ImGui::PopStyleColor();
    }
    if (app.ocrEnabled && app.runState != AppState::RunState::Stopped) {
        const std::string ocrStatus = app.session.OcrStatus();
        if (ocrStatus.find("不可用") != std::string::npos) {
            ImGui::PushStyleColor(ImGuiCol_Text, kTextRed);
            ImGui::TextWrapped("文字识别%s", ocrStatus.c_str());
            ImGui::PopStyleColor();
        }
    }
    if (app.yoloEnabled && app.runState != AppState::RunState::Stopped) {
        const std::string yoloStatus = app.session.YoloStatus();
        if (yoloStatus.find("不可用") != std::string::npos) {
            ImGui::PushStyleColor(ImGuiCol_Text, kTextRed);
            ImGui::TextWrapped("目标检测%s", yoloStatus.c_str());
            ImGui::PopStyleColor();
        }
    }
    if (!app.startError.empty() && app.runState == AppState::RunState::Stopped) {
        ImGui::PushStyleColor(ImGuiCol_Text, kTextRed);
        ImGui::TextWrapped("%s", app.startError.c_str());
        ImGui::PopStyleColor();
    }
    ImGui::Separator();

    if (app.taskLogs.empty()) {
        ImGui::TextDisabled("等待识别…");
        return;
    }

    SyncCurrentTask(app);

    // 按任务分组，每组可折叠
    for (size_t t = 0; t < app.taskLogs.size(); ++t) {
        TaskLog& task = app.taskLogs[t];
        ImGui::PushID(task.id);

        ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanAvailWidth;
        if (t == 0) flags |= ImGuiTreeNodeFlags_DefaultOpen;

        char header[192];
        std::snprintf(header, sizeof(header), "任务 %s   ·   %d 条", task.code.c_str(),
                      (int)task.entries.size());
        const bool open = ImGui::TreeNodeEx("##task", flags, "%s", header);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("任务编号: %s\n开始时间: %s", task.code.c_str(),
                              FormatStamp(task.stamp).c_str());
        }
        if (open) {
            if (task.entries.empty()) {
                ImGui::TextDisabled("(暂无识别)");
            }
            for (size_t n = 0; n < task.entries.size(); ++n) {
                const HistoryEntry& e = task.entries[task.entries.size() - 1 - n];
                const bool newest = (t == 0 && n == 0);
                ImGui::PushStyleColor(ImGuiCol_Text,
                                      newest ? kTextBlue : ImVec4(0.78f, 0.80f, 0.83f, 1.0f));
                ImGui::Text("%s  %s", e.time.c_str(), e.type.c_str());
                ImGui::PopStyleColor();

                if (!e.snapshotPath.empty()) {
                    ImGui::SameLine();
                    char snapId[32];
                    std::snprintf(snapId, sizeof(snapId), "##snap%zu", n);
                    if (ImageIconButton(snapId)) OpenPathExternal(e.snapshotPath);
                    if (ImGui::IsItemHovered()) ImGui::SetTooltip("打开截图");
                }

                ImGui::Indent(12.0f * g_uiScale);
                ImGui::PushStyleColor(ImGuiCol_Text,
                                      newest ? kTextBlue : ImVec4(0.66f, 0.68f, 0.72f, 1.0f));
                RecognitionView view;
                if (ParseRecognitionJson(e.data, view)) {
                    // JSON：条码一行一条，文字一行一条
                    for (size_t c = 0; c < view.codes.size(); ++c) {
                        ImGui::Text("%s  %s", view.codes[c].first.c_str(),
                                    view.codes[c].second.c_str());
                    }
                    for (size_t t2 = 0; t2 < view.texts.size(); ++t2) {
                        ImGui::TextWrapped("%s", view.texts[t2].c_str());
                    }
                } else {
                    ImGui::TextWrapped("%s", e.data.c_str()); // 旧记录 / 非 JSON 内容
                }
                ImGui::PopStyleColor();
                ImGui::Unindent(12.0f * g_uiScale);
                ImGui::Spacing();
            }
            ImGui::TreePop();
        }
        ImGui::PopID();
    }
}

static void DrawDetectPage(AppState& app)
{
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(vp->WorkSize);
    ImGui::Begin("##detect", nullptr,
                 ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                     ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                     ImGuiWindowFlags_NoSavedSettings);

    const bool running = (app.runState == AppState::RunState::Running);
    const bool paused = (app.runState == AppState::RunState::Paused);
    app.session.SetAnalysisPaused(!running);

    if (ImGui::Button("返回设置")) {
        SyncCurrentTask(app);
        StopCapture(app);
        app.session.Close();
        app.runState = AppState::RunState::Stopped;
        AuditTaskEnd("返回设置");
        if (!app.captureDir.empty()) {
            app.notice = "本段截图/录像已保存到 " + app.captureDir;
        }
        app.page = AppState::Page::Start;
        ImGui::End();
        return;
    }
    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();

    // 开始 / 暂停 / 结束（就地控制，不用回开始页）
    ImGui::BeginDisabled(running);
    PushButtonPalette(kGreen, kGreenHover, kGreenActive);
    if (IconTextButton("start", "开始", ButtonIcon::Play)) {
        if (paused) {
            app.runState = AppState::RunState::Running;
            PlayStartSound();
            AuditEvent("操作", "继续检测");
        } else {
            // 结束后再开始：先把上一个任务收尾（结束后手动拍照的记录留在原任务里）
            AuditTaskEnd("结束");
            if (StartSession(app)) {
                PlayStartSound();
            }
        }
    }
    ImGui::PopStyleColor(3);
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::BeginDisabled(!running);
    PushButtonPalette(kYellow, kYellowHover, kYellowActive);
    if (IconTextButton("pause", "暂停", ButtonIcon::Pause)) {
        SyncCurrentTask(app);
        app.runState = AppState::RunState::Paused;
        PlayPauseSound();
        AuditEvent("操作", "暂停检测");
    }
    ImGui::PopStyleColor(3);
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::BeginDisabled(!running && !paused);
    PushButtonPalette(kRed, kRedHover, kRedActive);
    if (IconTextButton("stop", "结束", ButtonIcon::Stop)) {
        SyncCurrentTask(app);
        StopCapture(app); // 停录像，但保留摄像头和识别线程：结束后仍可拍照识别
        app.runState = AppState::RunState::Stopped;
        AuditEvent("操作", "结束检测（摄像头保留，可手动拍照识别）");
        PlayStopSound();
    }
    ImGui::PopStyleColor(3);
    ImGui::EndDisabled();

    // 手动识别：下一帧立即识别并强制记录一次（暂停时用当前画面，不等采样节拍）
    ImGui::SameLine();
    const bool manualBusy = app.session.ManualBusy();
    ImGui::BeginDisabled(!app.session.IsOpen() || manualBusy);
    PushButtonPalette(kBlue, kBlueHover, kBlueActive);
    if (ImGui::Button(manualBusy ? "识别中…" : "拍照识别")) app.session.RequestManual();
    ImGui::PopStyleColor(3);
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("立即识别当前画面并记录一次（暂停时也可用）");

    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    if (running) {
        ImGui::PushStyleColor(ImGuiCol_Text, kTextGreen);
        ImGui::Text("%s | %.1f fps | 防抖 %d ms", app.session.Description().c_str(),
                    app.session.Fps(), app.session.DebounceMs());
        ImGui::PopStyleColor();
    } else if (paused) {
        ImGui::PushStyleColor(ImGuiCol_Text, kTextYellow);
        ImGui::Text("%s | 已暂停", app.session.Description().c_str());
        ImGui::PopStyleColor();
    } else {
        ImGui::TextDisabled("%s | 已结束", app.session.Description().c_str());
    }

    // 变焦：范围按设备实际能力（硬件范围或数字变焦），滚轮也可调
    const float zoomStep = app.zoomCap.step > 0.01f ? app.zoomCap.step : 0.25f;
    ImGui::SameLine();
    ImGui::Text("|");
    ImGui::SameLine();
    if (ImGui::Button("-##zoom", ImVec2(34.0f * g_uiScale, 0.0f))) {
        app.zoom = std::max(app.zoomCap.min, app.session.Zoom() - zoomStep);
        const bool wasAuto = app.session.AutoZoom();
        app.session.SetZoom(app.zoom);
        if (wasAuto) {
            app.autoZoom = false;
            app.autoHint = "手动接管，自动已停止";
        }
    }
    ImGui::SameLine();
    ImGui::Text("变焦 %.2fx", app.session.Zoom());
    ImGui::SameLine();
    if (ImGui::Button("+##zoom", ImVec2(34.0f * g_uiScale, 0.0f))) {
        app.zoom = std::min(app.zoomCap.max, app.session.Zoom() + zoomStep);
        const bool wasAuto = app.session.AutoZoom();
        app.session.SetZoom(app.zoom);
        if (wasAuto) {
            app.autoZoom = false;
            app.autoHint = "手动接管，自动已停止";
        }
    }
    ImGui::SameLine();
    if (app.session.HardwareZoomActive()) {
        ImGui::TextDisabled("(硬件)");
    } else if (app.session.HardwareZoomSupported()) {
        ImGui::TextDisabled("(数字·硬件失败)");
    } else {
        ImGui::TextDisabled("(数字)");
    }

    // 对焦：只在设备支持对焦时显示（自动 / 手动滑块）
    if (app.session.FocusSupported()) {
        const FocusCapability& fcap = app.session.FocusCap();
        ImGui::SameLine();
        ImGui::Text("|");
        ImGui::SameLine();
        if (fcap.autoSupported) {
            bool autoMode = app.session.FocusAuto();
            ImGui::BeginDisabled(app.session.AutoFocus()); // 自动对焦期间硬件 AF 由程序控制
            if (ImGui::Checkbox("硬件AF##focusauto", &autoMode)) {
                const bool wasAuto = app.session.AutoFocus();
                app.session.SetFocusAuto(autoMode);
                app.focusAuto = autoMode;
                if (wasAuto) {
                    app.autoFocus = false;
                    app.autoHint = "手动接管，自动已停止";
                }
            }
            ImGui::EndDisabled();
            ImGui::SameLine();
        }
        int focusValue = app.session.FocusValue();
        ImGui::BeginDisabled(app.session.FocusAuto());
        ImGui::SetNextItemWidth(130.0f * g_uiScale);
        if (ImGui::SliderInt("##focus", &focusValue, fcap.min, fcap.max)) {
            const bool wasAuto = app.session.AutoFocus();
            app.session.SetFocus(focusValue);
            app.focusAuto = false;
            app.focusValue = focusValue; // 同步给设置记忆
            if (wasAuto) {
                app.autoFocus = false;
                app.autoHint = "手动接管，自动已停止";
            }
        }
        ImGui::EndDisabled();
    }

    // 自动变焦（按清晰度）/ 自动对焦（硬件优先、软件兜底）
    ImGui::SameLine();
    ImGui::Text("|");
    ImGui::SameLine();
    {
        bool zoomAuto = app.session.AutoZoom();
        const bool zoomAutoAvailable = app.session.HardwareZoomSupported();
        ImGui::BeginDisabled(!zoomAutoAvailable);
        if (ImGui::Checkbox("自动变焦##zoomauto", &zoomAuto)) {
            app.session.SetAutoZoom(zoomAuto);
            app.autoZoom = zoomAuto;
            app.autoHint.clear();
        }
        ImGui::EndDisabled();
        if (!zoomAutoAvailable && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("设备仅支持数字变焦（裁剪不增加细节），自动变焦不可用");
        }
        ImGui::SameLine();
        if (app.session.FocusSupported()) {
            bool focusAuto = app.session.AutoFocus();
            if (ImGui::Checkbox("自动对焦##afauto", &focusAuto)) {
                app.session.SetAutoFocus(focusAuto);
                app.autoFocus = focusAuto;
                app.autoHint.clear();
            }
            ImGui::SameLine();
        }
        const AutoOpticsStatus st = app.session.AutoStatus();
        if (st.scanning) {
            ImGui::TextColored(kTextYellow, "%s", st.text.c_str());
        } else if (!st.text.empty()) {
            ImGui::TextColored(kTextGreen, "%s", st.text.c_str());
        } else if (!app.autoHint.empty()) {
            ImGui::TextColored(kTextYellow, "%s", app.autoHint.c_str());
        } else if (app.session.AutoZoom() || app.session.AutoFocus()) {
            ImGui::TextDisabled(app.session.IsOpen() ? "自动调整已开启" : "自动调整已开启（等待检测）");
        } else {
            ImGui::TextDisabled("自动调整关闭");
        }
    }

    ImGui::Separator();

    // 用绝对坐标排版：左侧视频区 + 右侧记录栏，避免依赖自动换行
    const ImVec2 start = ImGui::GetCursorScreenPos();
    const ImVec2 winPos = ImGui::GetWindowPos();
    const ImVec2 winSize = ImGui::GetWindowSize();
    const float padX = ImGui::GetStyle().WindowPadding.x;
    const float gap = 12.0f * g_uiScale;
    const float logW = std::min(380.0f * g_uiScale, winSize.x * 0.35f);
    const float bodyH = std::max(120.0f, winPos.y + winSize.y - padX - start.y);
    const float videoW = std::max(200.0f, winSize.x - padX * 2 - logW - gap);

    ImGui::SetCursorScreenPos(start);
    ImGui::BeginChild("video", ImVec2(videoW, bodyH), false, ImGuiWindowFlags_NoScrollbar);
    {
        // 鼠标停在画面上时，滚轮调整变焦
        const float wheel = ImGui::GetIO().MouseWheel;
        if (ImGui::IsWindowHovered() && wheel != 0.0f) {
            app.zoom = std::min(app.zoomCap.max,
                                std::max(app.zoomCap.min, app.session.Zoom() +
                                                               (wheel > 0.0f ? zoomStep : -zoomStep)));
            const bool wasAuto = app.session.AutoZoom();
            app.session.SetZoom(app.zoom);
            if (wasAuto) {
                app.autoZoom = false;
                app.autoHint = "手动接管，自动已停止";
            }
        }

        bool lost = false;
        // 会话没关就一直取帧：暂停/结束后手动识别也能用当前画面
        if (app.session.IsOpen()) {
            cv::Mat frame;
            if (app.session.Poll(frame) && app.texture && !frame.empty()) {
                // 先录完整视频，再对本次新识别到的码保存截图
                if (running) {
                    app.recorder.Post(frame);
                    // 录像出错后连截图一起停掉，避免每帧反复尝试
                    if (app.recorder.Failed()) app.captureDir.clear();
                }
                const std::vector<HistoryEntry> events = app.session.TakeNewEvents();
                int validCount = 0;
                for (size_t i = 0; i < events.size(); ++i) {
                    if (events[i].type != "INFO") ++validCount;
                }
                // 同一帧可能同时上报多个码，只响一次
                if (validCount > 0) PlayRecognitionSound();
                int validIndex = 0;
                for (size_t i = 0; i < events.size(); ++i) {
                    if (events[i].type == "INFO") continue;
                    const std::string path = SaveSnapshot(app, frame, events[i]);
                    AuditRecord rec;
                    rec.time = events[i].time;
                    rec.type = events[i].type;
                    rec.data = events[i].data;
                    if (!path.empty()) {
                        // 事件按顺序对应历史记录末尾的若干条
                        app.session.AttachSnapshotPath(validCount - 1 - validIndex, path);
                        const size_t slash = path.find_last_of("/\\");
                        rec.snapshot =
                            slash == std::string::npos ? path : path.substr(slash + 1);
                    } else {
                        AuditEvent("错误", "识别截图保存失败：%s %s", events[i].type.c_str(),
                                   events[i].data.c_str());
                    }
                    AuditTaskRecord(rec);
                    ++validIndex;
                }

                // 条码和文字在后台同一帧上一起识别，结果已合并成识别记录

                if (!paused) {
                    // 运行中正常刷新；结束后也保持画面，方便瞄准手动拍照
                    // 纹理只传显示用得上的尺寸，省掉大图的格式转换和上传；
                    // 识别、录像、截图仍然用原图。videoSize 保持原图尺寸不变，
                    // 识别框坐标是按原图算的，换算比例依赖它。
                    const ImVec2 view = ImGui::GetContentRegionAvail();
                    const double fit = std::min(
                        1.0, std::min((double)view.x / frame.cols, (double)view.y / frame.rows));
                    cv::Mat shown;
                    if (fit < 0.999) {
                        // 取 8 的整数倍，避免窗口轻微变化就重建纹理
                        const int tw = std::max(8, (int)(frame.cols * fit) / 8 * 8);
                        const int th = std::max(8, (int)(frame.rows * fit) / 8 * 8);
                        cv::resize(frame, shown, cv::Size(tw, th), 0, 0, cv::INTER_AREA);
                    }
                    app.videoTex = app.texture->Upload(shown.empty() ? frame : shown);
                    app.videoSize = ImVec2((float)frame.cols, (float)frame.rows);
                }
            } else {
                lost = true;
            }
        }

        if (!lost && app.videoTex != 0 && app.videoSize.x > 0.0f) {
            const ImVec2 view = ImGui::GetContentRegionAvail();
            const float scale = std::min(view.x / app.videoSize.x, view.y / app.videoSize.y);
            const ImVec2 imgSize(app.videoSize.x * scale, app.videoSize.y * scale);
            const ImVec2 origin(ImGui::GetCursorScreenPos().x + (view.x - imgSize.x) * 0.5f,
                                ImGui::GetCursorScreenPos().y + (view.y - imgSize.y) * 0.5f);
            ImGui::SetCursorScreenPos(origin);
            ImGui::Image(app.videoTex, imgSize);
            DrawScanGuide(origin, imgSize);
            DrawOverlays(app.session.Results(), app.session.OcrLines(), app.session.YoloBoxes(),
                         origin, scale);

            // 识别进行中提示：多尺度识别较慢，让用户知道程序在工作
            if (manualBusy || app.session.OcrBusy() || app.session.ScanBusy()) {
                char tip[64];
                const int total = app.session.OcrVoteTotal();
                const int done = app.session.OcrVoteDone();
                if (manualBusy) {
                    std::snprintf(tip, sizeof(tip), "拍照识别中…");
                } else if (app.session.OcrBusy() && total > 1) {
                    std::snprintf(tip, sizeof(tip), "文字识别中 %d/%d…", done, total);
                } else {
                    std::snprintf(tip, sizeof(tip), "识别中…");
                }
                ImDrawList* dl = ImGui::GetWindowDrawList();
                const ImVec2 pos(origin.x + 14.0f * g_uiScale, origin.y + 14.0f * g_uiScale);
                const ImVec2 ts = ImGui::CalcTextSize(tip);
                const float padX = 8.0f * g_uiScale;
                const float padY = 4.0f * g_uiScale;
                dl->AddRectFilled(ImVec2(pos.x - padX, pos.y - padY),
                                  ImVec2(pos.x + ts.x + padX, pos.y + ts.y + padY),
                                  IM_COL32(0, 0, 0, 160), 4.0f * g_uiScale);
                dl->AddText(pos, IM_COL32(255, 214, 80, 255), tip);
            }
        } else if (lost) {
            ImGui::TextColored(kTextRed, "视频流中断，请检查摄像头连接");
        } else {
            ImGui::TextDisabled("等待视频…");
        }

        // 暂停 / 结束的覆盖提示
        if (app.runState != AppState::RunState::Running) {
            ImDrawList* dl = ImGui::GetWindowDrawList();
            const char* tip = (app.runState == AppState::RunState::Paused) ? "已暂停" : "已结束";
            const float fs = ImGui::GetFontSize() * 1.8f;
            const ImVec2 ts = ImGui::GetFont()->CalcTextSizeA(fs, 1e9f, 0.0f, tip);
            const ImVec2 c(ImGui::GetWindowPos().x + ImGui::GetWindowSize().x * 0.5f,
                           ImGui::GetWindowPos().y + ImGui::GetWindowSize().y * 0.5f);
            const float padX2 = 24.0f * g_uiScale;
            const float padY2 = 12.0f * g_uiScale;
            dl->AddRectFilled(ImVec2(c.x - ts.x * 0.5f - padX2, c.y - ts.y * 0.5f - padY2),
                              ImVec2(c.x + ts.x * 0.5f + padX2, c.y + ts.y * 0.5f + padY2),
                              IM_COL32(0, 0, 0, 180), 10.0f * g_uiScale);
            dl->AddText(ImGui::GetFont(), fs, ImVec2(c.x - ts.x * 0.5f, c.y - ts.y * 0.5f),
                        IM_COL32(235, 235, 235, 255), tip);
        }
    }
    ImGui::EndChild();

    ImGui::SetCursorScreenPos(ImVec2(start.x + videoW + gap, start.y));
    ImGui::BeginChild("log", ImVec2(logW, bodyH), true);
    DrawLogContent(app);
    ImGui::EndChild();

    ImGui::End();
}

// -----------------------------------------------------------------------------
// 记录页
// -----------------------------------------------------------------------------
static void DrawRecordsPage(AppState& app)
{
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(vp->WorkSize);
    ImGui::Begin("##records", nullptr,
                 ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                     ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                     ImGuiWindowFlags_NoSavedSettings);

    if (ImGui::Button("返回")) app.page = AppState::Page::Start;
    ImGui::SameLine();
    ImGui::TextDisabled("识别记录：截图与录像");
    ImGui::SameLine();
    if (ImGui::Button("刷新")) RefreshRecords(app);
    ImGui::Separator();

    const ImVec2 start = ImGui::GetCursorScreenPos();
    const ImVec2 winPos = ImGui::GetWindowPos();
    const ImVec2 winSize = ImGui::GetWindowSize();
    const float padX = ImGui::GetStyle().WindowPadding.x;
    const float gap = 12.0f * g_uiScale;
    const float bodyH = std::max(120.0f, winPos.y + winSize.y - padX - start.y);
    const float leftW = std::min(360.0f * g_uiScale, winSize.x * 0.34f);

    ImGui::SetCursorScreenPos(start);
    ImGui::BeginChild("records_list", ImVec2(leftW, bodyH), true);
    {
        if (app.records.empty()) {
            ImGui::TextDisabled("还没有记录");
            ImGui::TextDisabled("开始检测后会自动保存到这里");
        }
        for (size_t i = 0; i < app.records.size(); ++i) {
            const RecordSession& r = app.records[i];
            const std::string stamp = FormatStamp(r.name);
            if (ImGui::Selectable(stamp.c_str(), app.recordSel == (int)i)) {
                app.recordSel = (int)i;
                app.shotSel = r.snapshots.empty() ? -1 : 0;
                app.previewPath.clear();
            }
            const std::string size = r.video.empty() ? std::string("无") : HumanSize(r.videoBytes);
            ImGui::TextDisabled("截图 %d 张 · 录像 %s", (int)r.snapshots.size(), size.c_str());
            ImGui::Spacing();
        }
    }
    ImGui::EndChild();

    ImGui::SetCursorScreenPos(ImVec2(start.x + leftW + gap, start.y));
    ImGui::BeginChild("records_detail", ImVec2(winSize.x - padX * 2 - leftW - gap, bodyH), true);
    {
        if (app.recordSel < 0 || app.recordSel >= (int)app.records.size()) {
            ImGui::TextDisabled("选择左侧的会话，查看截图和录像");
        } else {
            const RecordSession& r = app.records[(size_t)app.recordSel];
            PushButtonPalette(kBlue, kBlueHover, kBlueActive);
            if (!r.video.empty() && ImGui::Button("打开录像")) OpenPathExternal(r.video);
            if (!r.video.empty()) ImGui::SameLine();
            if (ImGui::Button("打开文件夹")) OpenPathExternal(r.dir);
            ImGui::PopStyleColor(3);
            ImGui::SameLine();
            ImGui::TextDisabled("%s", FormatStamp(r.name).c_str());
            ImGui::Separator();

            if (r.snapshots.empty()) {
                ImGui::TextDisabled("本段没有识别截图");
            } else {
                if (app.shotSel < 0 || app.shotSel >= (int)r.snapshots.size()) app.shotSel = 0;
                ImGui::SetNextItemWidth(-1);
                const std::string current = FileNameOf(r.snapshots[(size_t)app.shotSel]);
                if (ImGui::BeginCombo("##snapshot", current.c_str())) {
                    for (size_t i = 0; i < r.snapshots.size(); ++i) {
                        const std::string name = FileNameOf(r.snapshots[i]);
                        if (ImGui::Selectable(name.c_str(), app.shotSel == (int)i)) {
                            app.shotSel = (int)i;
                            app.previewPath.clear();
                        }
                    }
                    ImGui::EndCombo();
                }

                const std::string path = r.snapshots[(size_t)app.shotSel];
                if (app.previewPath != path) {
                    cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
                    if (!img.empty() && app.texture) {
                        app.previewTex = app.texture->Upload(img);
                        app.previewSize = ImVec2((float)img.cols, (float)img.rows);
                        app.previewPath = path;
                    }
                }
                if (app.previewTex != 0 && app.previewSize.x > 0.0f && app.previewSize.y > 0.0f) {
                    const ImVec2 avail = ImGui::GetContentRegionAvail();
                    const float s =
                        std::min(avail.x / app.previewSize.x, avail.y / app.previewSize.y);
                    ImGui::Image(app.previewTex,
                                 ImVec2(app.previewSize.x * s, app.previewSize.y * s));
                }
            }
        }
    }
    ImGui::EndChild();
    ImGui::End();
}

// -----------------------------------------------------------------------------
// 入口
// -----------------------------------------------------------------------------
// 注册窗口：显示机器码、输入注册码
static void DrawLicenseWindow(AppState& app)
{
    if (!app.licenseDialogOpen) return;

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const float w = std::min(560.0f * g_uiScale, vp->WorkSize.x - 40.0f);
    ImGui::SetNextWindowSize(ImVec2(w, 0), ImGuiCond_Appearing);
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.5f,
                                   vp->WorkPos.y + vp->WorkSize.y * 0.35f),
                            ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    ImGui::Begin("软件注册", &app.licenseDialogOpen,
                 ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoCollapse);

    if (app.license.registered) {
        ImGui::TextColored(kTextGreen, "%s", app.license.message.c_str());
    } else if (app.license.expired) {
        ImGui::TextColored(kTextRed, "%s", app.license.message.c_str());
    } else {
        ImGui::TextColored(kTextYellow, "软件未注册：请将下方机器码提供给管理员获取注册码");
    }

    ImGui::Spacing();
    ImGui::TextUnformatted("本机机器码");
    ImGui::TextColored(kTextBlue, "%s", app.machineCode.c_str());
    ImGui::SameLine();
    if (ImGui::SmallButton("复制")) ImGui::SetClipboardText(app.machineCode.c_str());
    ImGui::TextDisabled("机器码与本机绑定，更换电脑后需要重新发码");

    ImGui::Spacing();
    ImGui::TextUnformatted("注册码");
    ImGui::SetNextItemWidth(-1);
    const bool submit = ImGui::InputText("##license_code", app.licenseInput,
                                         (int)sizeof(app.licenseInput),
                                         ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::Spacing();
    PushButtonPalette(kGreen, kGreenHover, kGreenActive);
    const bool click = ImGui::Button("激活", ImVec2(120.0f * g_uiScale, 0));
    ImGui::PopStyleColor(3);
    ImGui::SameLine();
    if (ImGui::Button("关闭", ImVec2(120.0f * g_uiScale, 0))) app.licenseDialogOpen = false;

    if (click || submit) {
        std::string err;
        if (ActivateLicense(app.licenseInput, err)) {
            app.license = CheckLicense();
            app.licenseError.clear();
            app.notice = "注册成功：" + app.license.message;
            AuditEvent("操作", "软件注册成功：%s", app.license.message.c_str());
        } else {
            app.licenseError = err;
            AuditEvent("错误", "软件注册失败：%s", err.c_str());
        }
    }
    if (!app.licenseError.empty()) {
        ImGui::Spacing();
        ImGui::TextColored(kTextRed, "%s", app.licenseError.c_str());
    }
    ImGui::End();
}

bool DrawApp(AppState& app)
{
    // 首次绘制时初始化审计：清理过期日志、安装崩溃钩子、记启动事件
    static bool auditReady = false;
    if (!auditReady) {
        auditReady = true;
        AuditLogInit();
        AuditEvent("启动", "程序启动；可用设备 %d 个；操作人 %s；机器 %s",
                   (int)app.devices.size(), AuditOperatorName().c_str(),
                   AuditMachineName().c_str());
    }

    // 首次绘制时读取机器码与授权状态
    static bool licenseReady = false;
    if (!licenseReady) {
        licenseReady = true;
        app.machineCode = MachineCode();
        app.license = CheckLicense();
        AuditEvent("注册", "%s；机器码 %s", app.license.message.c_str(), app.machineCode.c_str());
    }

    SettingsTick(app);
    if (app.page == AppState::Page::Start) {
        DrawStartPage(app);
    } else if (app.page == AppState::Page::Records) {
        DrawRecordsPage(app);
    } else {
        DrawDetectPage(app);
    }

    DrawLicenseWindow(app);

    // 关窗退出：先把正在进行的任务正常收尾，避免清单停在“进行中”
    if (app.requestQuit) {
        if (app.runState != AppState::RunState::Stopped) {
            StopCapture(app);
            app.session.Close();
            app.runState = AppState::RunState::Stopped;
        }
        AuditTaskEnd("程序退出");
    }
    return !app.requestQuit;
}
