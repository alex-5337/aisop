// ui_app.cpp
// 两个页面：开始页（设备 / 配置）和检测页（视频 + 识别记录）。
// 页面之间只通过 AppState 通信，后续加 ACL 等页面时照此新增一个 DrawXxxPage 即可。
#include "ui_app.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <system_error>

// -----------------------------------------------------------------------------
// 主题
// -----------------------------------------------------------------------------
static float g_uiScale = 1.0f;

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
    c[ImGuiCol_Button] = ImVec4(0.16f, 0.42f, 0.32f, 1.00f);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.20f, 0.55f, 0.42f, 1.00f);
    c[ImGuiCol_ButtonActive] = ImVec4(0.24f, 0.66f, 0.50f, 1.00f);
    c[ImGuiCol_Header] = ImVec4(0.18f, 0.36f, 0.30f, 1.00f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.22f, 0.48f, 0.38f, 1.00f);
    c[ImGuiCol_Text] = ImVec4(0.90f, 0.92f, 0.94f, 1.00f);
    c[ImGuiCol_TextDisabled] = ImVec4(0.55f, 0.57f, 0.60f, 1.00f);
    c[ImGuiCol_PlotLines] = ImVec4(0.35f, 0.85f, 0.60f, 1.00f);

    // 控件尺寸随 DPI 放大（字体在平台层按同一系数加载）
    if (g_uiScale != 1.0f) style.ScaleAllSizes(g_uiScale);
}

// -----------------------------------------------------------------------------
// 公共
// -----------------------------------------------------------------------------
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
        for (size_t i = 0; i < app.devices.size(); ++i) {
            std::string lower = app.devices[i].name;
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char ch) { return (char)tolower(ch); });
            if (lower.find("usb live camera") != std::string::npos) {
                app.deviceSel = (int)i;
                return;
            }
        }
        for (size_t i = 0; i < app.devices.size(); ++i) {
            std::string lower = app.devices[i].name;
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char ch) { return (char)tolower(ch); });
            if (lower.find("usb") != std::string::npos) {
                app.deviceSel = (int)i;
                return;
            }
        }
    }
}

void RefreshDevices(AppState& app)
{
    RefreshDevicesImpl(app);
}

CameraConfig BuildConfig(const AppState& app)
{
    CameraConfig cfg;
    switch (app.resolutionSel) {
    case 1: cfg.width = 1280; cfg.height = 720; break;
    case 2: cfg.width = 640; cfg.height = 480; break;
    default: cfg.width = 1920; cfg.height = 1080; break;
    }
    cfg.fps = (app.fpsSel == 1) ? 20 : (app.fpsSel == 2 ? 15 : 30);
    cfg.mjpg = (app.formatSel == 0);
    return cfg;
}

// -----------------------------------------------------------------------------
// 录像与识别截图
// -----------------------------------------------------------------------------
static std::string CaptureTimestamp()
{
    const std::time_t t = std::time(nullptr);
    std::tm tmBuf;
#ifdef _WIN32
    localtime_s(&tmBuf, &t);
#else
    localtime_r(&t, &tmBuf);
#endif
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d%02d%02d_%02d%02d%02d", tmBuf.tm_year + 1900,
                  tmBuf.tm_mon + 1, tmBuf.tm_mday, tmBuf.tm_hour, tmBuf.tm_min, tmBuf.tm_sec);
    return std::string(buf);
}

static std::string SanitizeFileName(const std::string& text)
{
    std::string out;
    for (size_t i = 0; i < text.size() && out.size() < 40; ++i) {
        const unsigned char c = (unsigned char)text[i];
        if (c < 32 || c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' || c == '"' ||
            c == '<' || c == '>' || c == '|') {
            out.push_back('_');
        } else {
            out.push_back((char)c);
        }
    }
    return out.empty() ? std::string("code") : out;
}

// 开始检测时创建本次会话的保存目录
static void BeginCapture(AppState& app)
{
    app.recorder.release();
    app.captureDir.clear();
    app.recordError.clear();
    app.snapshotSeq = 0;

    std::error_code ec;
    const std::filesystem::path dir =
        std::filesystem::current_path(ec) / "captures" / CaptureTimestamp();
    if (ec) {
        app.recordError = "无法定位保存目录: " + ec.message();
        return;
    }
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        app.recordError = "无法创建保存目录: " + ec.message();
        return;
    }
    app.captureDir = dir.string();

    // 新建一个任务节点，识别记录按任务分组显示
    TaskLog task;
    task.id = app.nextTaskId++;
    task.dir = app.captureDir;
    const size_t slash = app.captureDir.find_last_of("/\\");
    task.stamp = (slash == std::string::npos) ? app.captureDir : app.captureDir.substr(slash + 1);
    app.taskLogs.insert(app.taskLogs.begin(), std::move(task));
    if (app.taskLogs.size() > 20) app.taskLogs.pop_back();
}

// 运行中把会话历史同步到当前任务节点
static void SyncCurrentTask(AppState& app)
{
    if (app.runState == AppState::RunState::Stopped) return;
    if (app.taskLogs.empty() || app.taskLogs[0].dir != app.captureDir) return;
    const std::deque<HistoryEntry>& history = app.session.History();
    if (app.taskLogs[0].entries.size() != history.size()) {
        app.taskLogs[0].entries.assign(history.begin(), history.end());
    }
}

static void StopCapture(AppState& app)
{
    if (app.recorder.isOpened()) app.recorder.release();
}

// 每帧写入录像（MJPG AVI，不依赖 FFmpeg）
static void WriteVideoFrame(AppState& app, const cv::Mat& frame)
{
    if (app.captureDir.empty() || frame.empty()) return;
    if (!app.recorder.isOpened()) {
        const std::string path = app.captureDir + "/session.avi";
        app.recorder.open(path, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
                          (double)app.recordFps, frame.size(), true);
        if (!app.recorder.isOpened()) {
            app.recordError = "录像不可用：无法创建 session.avi";
            return;
        }
        app.recordSize = frame.size();
    }
    if (frame.size() == app.recordSize) app.recorder.write(frame);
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
        cv::rectangle(shot, box, cv::Scalar(0, 230, 90), 3, cv::LINE_AA);
        const std::string label = results[i].type + ": " + results[i].data;
        cv::putText(shot, label, cv::Point(box.x, std::max(24, box.y - 10)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 230, 90), 2, cv::LINE_AA);
    }

    ++app.snapshotSeq;
    char seq[16];
    std::snprintf(seq, sizeof(seq), "%03d", app.snapshotSeq);
    const std::string path = app.captureDir + "/snap_" + seq + "_" +
                             SanitizeFileName(event.type + "_" + event.data) + ".png";
    if (!cv::imwrite(path, shot)) return std::string();
    return path;
}

// -----------------------------------------------------------------------------
// 记录页：浏览 captures 下的历史会话
// -----------------------------------------------------------------------------
static std::string FormatStamp(const std::string& name)
{
    if (name.size() >= 15 && name[8] == '_') {
        return name.substr(0, 4) + "-" + name.substr(4, 2) + "-" + name.substr(6, 2) + " " +
               name.substr(9, 2) + ":" + name.substr(11, 2) + ":" + name.substr(13, 2);
    }
    return name;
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
    const std::filesystem::path base = std::filesystem::current_path(ec) / "captures";
    if (ec || !std::filesystem::is_directory(base, ec)) return;

    for (const auto& entry : std::filesystem::directory_iterator(base, ec)) {
        if (ec) break;
        if (!entry.is_directory()) continue;
        RecordSession rs;
        rs.dir = entry.path().string();
        rs.name = entry.path().filename().string();
        for (const auto& f : std::filesystem::directory_iterator(entry.path(), ec)) {
            if (ec) break;
            if (!f.is_regular_file()) continue;
            const std::string ext = f.path().extension().string();
            if (ext == ".png") {
                rs.snapshots.push_back(f.path().string());
            } else if (ext == ".avi" || ext == ".mp4") {
                rs.video = f.path().string();
                rs.videoBytes = (long long)f.file_size(ec);
                ec.clear();
            }
        }
        std::sort(rs.snapshots.begin(), rs.snapshots.end());
        app.records.push_back(rs);
    }
    std::sort(app.records.begin(), app.records.end(),
              [](const RecordSession& a, const RecordSession& b) { return a.name > b.name; });
}

bool StartSession(AppState& app)
{
    app.startError.clear();
    if (app.deviceSel < 0 || app.deviceSel >= (int)app.devices.size()) {
        app.startError = "没有可用的摄像头，请先插好设备后点刷新";
        return false;
    }
    const CameraConfig cfg = BuildConfig(app);
    const int index = app.devices[(size_t)app.deviceSel].index;
    std::string err;
    if (!app.session.Open(index, cfg, err)) {
        app.startError = err.empty() ? "打开摄像头失败" : err;
        return false;
    }
    app.session.SetDebounceMs(app.debounceMs);
    app.session.SetZoom(app.zoom);
    app.recordFps = cfg.fps;
    BeginCapture(app);
    app.runState = AppState::RunState::Running;
    app.page = AppState::Page::Detect;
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
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    const float cardW = std::min(560.0f * g_uiScale, vp->WorkSize.x - 40.0f);
    const float cardH = std::min(700.0f * g_uiScale, vp->WorkSize.y - 40.0f);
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
    ImGui::TextUnformatted("AISOP 条码识别");
    ImGui::SetWindowFontScale(1.0f);
    ImGui::PopStyleColor();
    ImGui::TextDisabled("选择摄像头与采集参数，点击开始进入检测");
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    ImGui::TextUnformatted("摄像头");
    ImGui::SetNextItemWidth(-96.0f * g_uiScale);
    if (app.devices.empty()) {
        ImGui::TextDisabled("(未发现摄像头)");
    } else {
        ImGui::Combo("##device", &app.deviceSel, DeviceComboGetter, (void*)&app.devices,
                     (int)app.devices.size());
    }
    ImGui::SameLine();
    if (ImGui::Button("刷新")) {
        RefreshDevicesImpl(app);
        app.notice = "设备列表已刷新";
    }

    ImGui::Spacing();
    ImGui::TextUnformatted("分辨率");
    ImGui::SetNextItemWidth(-1);
    const char* resolutions[] = {"1920 x 1080", "1280 x 720", "640 x 480"};
    ImGui::Combo("##res", &app.resolutionSel, resolutions, 3);

    ImGui::Spacing();
    ImGui::TextUnformatted("帧率");
    ImGui::SetNextItemWidth(-1);
    const char* fpsItems[] = {"30 fps", "20 fps", "15 fps"};
    ImGui::Combo("##fps", &app.fpsSel, fpsItems, 3);

    ImGui::Spacing();
    ImGui::TextUnformatted("采集格式");
    ImGui::SetNextItemWidth(-1);
    const char* formats[] = {"MJPG（推荐，USB 2.0 可跑满帧率）", "YUYV 未压缩（高分辨率会掉帧）"};
    ImGui::Combo("##fmt", &app.formatSel, formats, 2);

    ImGui::Spacing();
    ImGui::TextUnformatted("重复码防抖");
    ImGui::SetNextItemWidth(-1);
    ImGui::SliderInt("##debounce", &app.debounceMs, 200, 5000, "%d ms");
    ImGui::TextDisabled("同一个码离开画面超过该时间，再次出现才会重复上报");

    ImGui::Spacing();
    ImGui::Spacing();
    const float btnW = 180.0f * g_uiScale;
    ImGui::SetCursorPosX((ImGui::GetWindowWidth() - btnW) * 0.5f);
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.52f, 0.38f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.21f, 0.65f, 0.48f, 1.0f));
    if (ImGui::Button("开始检测", ImVec2(btnW, 46.0f * g_uiScale))) {
        StartSession(app);
    }
    ImGui::PopStyleColor(2);

    ImGui::Spacing();
    const float recW = 150.0f * g_uiScale;
    ImGui::SetCursorPosX((ImGui::GetWindowWidth() - recW) * 0.5f);
    if (ImGui::Button("查看记录", ImVec2(recW, 38.0f * g_uiScale))) {
        RefreshRecords(app);
        app.page = AppState::Page::Records;
    }

    if (!app.startError.empty()) {
        ImGui::Spacing();
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.95f, 0.40f, 0.40f, 1.0f));
        ImGui::TextWrapped("%s", app.startError.c_str());
        ImGui::PopStyleColor();
    } else if (!app.notice.empty()) {
        ImGui::Spacing();
        ImGui::TextDisabled("%s", app.notice.c_str());
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::TextDisabled("提示：未插 USB 摄像头时不会退回笔记本内置摄像头");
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

    const float w = size.x * 0.72f;
    const float h = size.y * 0.58f;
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

static void DrawOverlays(const std::vector<Detection>& results, const ImVec2& origin, float scale)
{
    if (results.empty()) return;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float fontSize = ImGui::GetFontSize();
    ImFont* font = ImGui::GetFont();

    for (size_t i = 0; i < results.size(); ++i) {
        const Detection& d = results[i];
        if (d.pts.empty()) continue;

        const ImU32 color = d.fresh ? IM_COL32(0, 230, 90, 255) : IM_COL32(255, 70, 70, 255);

        if (d.type == "QR-Code" && d.pts.size() >= 4) {
            ImVec2 pts[8];
            const size_t n = std::min<size_t>(d.pts.size(), 8);
            for (size_t k = 0; k < n; ++k) {
                pts[k] = ImVec2(origin.x + d.pts[k].x * scale, origin.y + d.pts[k].y * scale);
            }
            dl->AddPolyline(pts, (int)n, color, ImDrawFlags_Closed, 2.2f * g_uiScale);
        }

        float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
        for (size_t k = 0; k < d.pts.size(); ++k) {
            minX = std::min(minX, d.pts[k].x);
            minY = std::min(minY, d.pts[k].y);
            maxX = std::max(maxX, d.pts[k].x);
            maxY = std::max(maxY, d.pts[k].y);
        }
        if (d.type != "QR-Code") {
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
}

static void DrawLogContent(AppState& app)
{
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.35f, 0.85f, 0.65f, 1.0f));
    ImGui::TextUnformatted("识别记录");
    ImGui::PopStyleColor();
    ImGui::SameLine();
    ImGui::TextDisabled("(%d 个任务)", (int)app.taskLogs.size());
    if (!app.captureDir.empty()) {
        ImGui::SameLine();
        if (app.runState == AppState::RunState::Running) {
            ImGui::TextColored(ImVec4(0.90f, 0.35f, 0.35f, 1.0f), "● 录制中");
        } else if (app.runState == AppState::RunState::Paused) {
            ImGui::TextColored(ImVec4(0.85f, 0.70f, 0.30f, 1.0f), "● 已暂停");
        } else {
            ImGui::TextDisabled("● 已结束");
        }
    }
    if (!app.recordError.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.95f, 0.45f, 0.45f, 1.0f));
        ImGui::TextWrapped("%s", app.recordError.c_str());
        ImGui::PopStyleColor();
    }
    if (!app.startError.empty() && app.runState == AppState::RunState::Stopped) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.95f, 0.45f, 0.45f, 1.0f));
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
        std::snprintf(header, sizeof(header), "%s   ·   %d 条", FormatStamp(task.stamp).c_str(),
                      (int)task.entries.size());
        const bool open = ImGui::TreeNodeEx("##task", flags, "%s", header);
        if (open) {
            if (task.entries.empty()) {
                ImGui::TextDisabled("(暂无识别)");
            }
            for (size_t n = 0; n < task.entries.size(); ++n) {
                const HistoryEntry& e = task.entries[task.entries.size() - 1 - n];
                const bool newest = (t == 0 && n == 0);
                ImGui::PushStyleColor(ImGuiCol_Text,
                                      newest ? ImVec4(0.40f, 1.0f, 0.55f, 1.0f)
                                             : ImVec4(0.78f, 0.80f, 0.83f, 1.0f));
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
                                      newest ? ImVec4(0.40f, 1.0f, 0.55f, 1.0f)
                                             : ImVec4(0.66f, 0.68f, 0.72f, 1.0f));
                ImGui::TextWrapped("%s", e.data.c_str());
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

    if (ImGui::Button("返回设置")) {
        SyncCurrentTask(app);
        StopCapture(app);
        app.session.Close();
        app.runState = AppState::RunState::Stopped;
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
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.52f, 0.38f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.21f, 0.65f, 0.48f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.24f, 0.75f, 0.55f, 1.0f));
    if (IconTextButton("start", "开始", ButtonIcon::Play)) {
        if (paused) {
            app.runState = AppState::RunState::Running;
        } else {
            StartSession(app);
        }
    }
    ImGui::PopStyleColor(3);
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::BeginDisabled(!running);
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.62f, 0.50f, 0.16f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.75f, 0.62f, 0.20f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.85f, 0.70f, 0.24f, 1.0f));
    if (IconTextButton("pause", "暂停", ButtonIcon::Pause)) {
        SyncCurrentTask(app);
        app.runState = AppState::RunState::Paused;
    }
    ImGui::PopStyleColor(3);
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::BeginDisabled(!running && !paused);
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.58f, 0.20f, 0.20f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.72f, 0.26f, 0.26f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.82f, 0.30f, 0.30f, 1.0f));
    if (IconTextButton("stop", "结束", ButtonIcon::Stop)) {
        SyncCurrentTask(app);
        StopCapture(app);
        app.session.Close();
        app.runState = AppState::RunState::Stopped;
    }
    ImGui::PopStyleColor(3);
    ImGui::EndDisabled();

    ImGui::SameLine();
    ImGui::TextDisabled("|");
    ImGui::SameLine();
    if (running) {
        ImGui::Text("%s | %.1f fps | 防抖 %d ms", app.session.Description().c_str(),
                    app.session.Fps(), app.session.DebounceMs());
    } else {
        ImGui::TextDisabled("%s | %s", app.session.Description().c_str(),
                            paused ? "已暂停" : "已结束");
    }

    // 变焦：硬件优先，失败/不支持时数字裁剪（滚轮也可调）
    ImGui::SameLine();
    ImGui::Text("|");
    ImGui::SameLine();
    if (ImGui::Button("-##zoom", ImVec2(34.0f * g_uiScale, 0.0f))) {
        app.zoom = std::max(1.0f, app.zoom - 0.25f);
        app.session.SetZoom(app.zoom);
    }
    ImGui::SameLine();
    ImGui::Text("变焦 %.2fx", app.zoom);
    ImGui::SameLine();
    if (ImGui::Button("+##zoom", ImVec2(34.0f * g_uiScale, 0.0f))) {
        app.zoom = std::min(4.0f, app.zoom + 0.25f);
        app.session.SetZoom(app.zoom);
    }
    ImGui::SameLine();
    if (app.session.HardwareZoomActive()) {
        ImGui::TextDisabled("(硬件)");
    } else if (app.session.HardwareZoomSupported()) {
        ImGui::TextDisabled("(数字·硬件失败)");
    } else {
        ImGui::TextDisabled("(数字)");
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
            app.zoom = std::min(4.0f, std::max(1.0f, app.zoom + (wheel > 0.0f ? 0.25f : -0.25f)));
            app.session.SetZoom(app.zoom);
        }

        bool lost = false;
        if (app.runState == AppState::RunState::Running) {
            cv::Mat frame;
            if (app.session.Poll(frame) && app.texture && !frame.empty()) {
                // 先录完整视频，再对本次新识别到的码保存截图
                WriteVideoFrame(app, frame);
                const std::vector<HistoryEntry> events = app.session.TakeNewEvents();
                int validCount = 0;
                for (size_t i = 0; i < events.size(); ++i) {
                    if (events[i].type != "INFO") ++validCount;
                }
                int validIndex = 0;
                for (size_t i = 0; i < events.size(); ++i) {
                    if (events[i].type == "INFO") continue;
                    const std::string path = SaveSnapshot(app, frame, events[i]);
                    if (!path.empty()) {
                        // 事件按顺序对应历史记录末尾的若干条
                        app.session.AttachSnapshotPath(validCount - 1 - validIndex, path);
                    }
                    ++validIndex;
                }

                app.videoTex = app.texture->Upload(frame);
                app.videoSize = ImVec2((float)frame.cols, (float)frame.rows);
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
            DrawOverlays(app.session.Results(), origin, scale);
        } else if (lost) {
            ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.45f, 1.0f), "视频流中断，请检查摄像头连接");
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
            if (!r.video.empty() && ImGui::Button("打开录像")) OpenPathExternal(r.video);
            if (!r.video.empty()) ImGui::SameLine();
            if (ImGui::Button("打开文件夹")) OpenPathExternal(r.dir);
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
bool DrawApp(AppState& app)
{
    if (app.page == AppState::Page::Start) {
        DrawStartPage(app);
    } else if (app.page == AppState::Page::Records) {
        DrawRecordsPage(app);
    } else {
        DrawDetectPage(app);
    }
    return !app.requestQuit;
}
