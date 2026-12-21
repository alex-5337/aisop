// keygen_gui.cpp
// 可视化注册码工具：输入机器码生成注册码、校验注册码、保存每次发码记录。
// 只给内部发码人员使用，不要随软件分发。发码记录保存在本程序同目录 keygen_records.csv。
#include "imgui.h"
#include "backends/imgui_impl_dx11.h"
#include "backends/imgui_impl_win32.h"
#include "license_codec.h"

#include <d3d11.h>
#include <dxgi.h>
#include <windows.h>

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

// -----------------------------------------------------------------------------
// Direct3D 11 基础（和主程序同一套做法）
// -----------------------------------------------------------------------------
static ID3D11Device* g_device = nullptr;
static ID3D11DeviceContext* g_context = nullptr;
static IDXGISwapChain* g_swapChain = nullptr;
static ID3D11RenderTargetView* g_rtv = nullptr;
static UINT g_resizeW = 0;
static UINT g_resizeH = 0;

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam,
                                                             LPARAM lParam);

static bool CreateDeviceD3D(HWND hwnd)
{
    DXGI_SWAP_CHAIN_DESC sd;
    ZeroMemory(&sd, sizeof(sd));
    sd.BufferCount = 2;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferDesc.RefreshRate.Numerator = 60;
    sd.BufferDesc.RefreshRate.Denominator = 1;
    sd.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hwnd;
    sd.SampleDesc.Count = 1;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;

    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0};
    D3D_FEATURE_LEVEL obtained;
    HRESULT res = D3D11CreateDeviceAndSwapChain(
        nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, 2, D3D11_SDK_VERSION, &sd,
        &g_swapChain, &g_device, &obtained, &g_context);
    if (res == DXGI_ERROR_UNSUPPORTED) {
        res = D3D11CreateDeviceAndSwapChain(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, levels, 2,
                                            D3D11_SDK_VERSION, &sd, &g_swapChain, &g_device,
                                            &obtained, &g_context);
    }
    return res == S_OK;
}

static void CreateRenderTarget()
{
    ID3D11Texture2D* backBuffer = nullptr;
    g_swapChain->GetBuffer(0, __uuidof(ID3D11Texture2D), (void**)&backBuffer);
    if (backBuffer) {
        g_device->CreateRenderTargetView(backBuffer, nullptr, &g_rtv);
        backBuffer->Release();
    }
}

static void CleanupRenderTarget()
{
    if (g_rtv) {
        g_rtv->Release();
        g_rtv = nullptr;
    }
}

static void CleanupDeviceD3D()
{
    CleanupRenderTarget();
    if (g_swapChain) {
        g_swapChain->Release();
        g_swapChain = nullptr;
    }
    if (g_context) {
        g_context->Release();
        g_context = nullptr;
    }
    if (g_device) {
        g_device->Release();
        g_device = nullptr;
    }
}

static LRESULT WINAPI WndProc(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam)
{
    if (ImGui_ImplWin32_WndProcHandler(hWnd, msg, wParam, lParam)) return true;
    switch (msg) {
    case WM_SIZE:
        if (wParam != SIZE_MINIMIZED) {
            g_resizeW = (UINT)LOWORD(lParam);
            g_resizeH = (UINT)HIWORD(lParam);
        }
        return 0;
    case WM_SYSCOMMAND:
        if ((wParam & 0xfff0) == SC_KEYMENU) return 0;
        break;
    case WM_CLOSE:
        PostQuitMessage(0);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hWnd, msg, wParam, lParam);
}

// -----------------------------------------------------------------------------
// 小工具
// -----------------------------------------------------------------------------
static float g_uiScale = 1.0f;

static std::string ExeDirectory()
{
    wchar_t buf[MAX_PATH * 4];
    const DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD)(sizeof(buf) / sizeof(buf[0])));
    std::filesystem::path dir = (n > 0) ? std::filesystem::path(std::wstring(buf, n)).parent_path()
                                        : std::filesystem::current_path();
    return dir.string();
}

static std::string RecordsPath()
{
    return (std::filesystem::path(ExeDirectory()) / "keygen_records.csv").string();
}

static std::string NowString()
{
    const std::time_t t = std::time(nullptr);
    std::tm tmBuf{};
    localtime_s(&tmBuf, &t);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d", tmBuf.tm_year + 1900,
                  tmBuf.tm_mon + 1, tmBuf.tm_mday, tmBuf.tm_hour, tmBuf.tm_min, tmBuf.tm_sec);
    return std::string(buf);
}

// XXXX-XXXX-XXXX-XXXX
static std::string FormatMachine(const std::string& normalized)
{
    if (normalized.size() != 16) return normalized;
    return normalized.substr(0, 4) + "-" + normalized.substr(4, 4) + "-" +
           normalized.substr(8, 4) + "-" + normalized.substr(12, 4);
}

// -----------------------------------------------------------------------------
// 发码记录（CSV：时间,机器码,有效期,备注,注册码）
// -----------------------------------------------------------------------------
struct Record
{
    std::string time;
    std::string machine;
    std::string expiry;
    std::string note;
    std::string code;
};

static std::string CsvEscape(const std::string& s)
{
    if (s.find_first_of(",\"\r\n") == std::string::npos) return s;
    std::string out = "\"";
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '"') out += "\"\"";
        else out += s[i];
    }
    out += "\"";
    return out;
}

static std::vector<std::string> ParseCsvLine(const std::string& line)
{
    std::vector<std::string> fields;
    std::string cur;
    bool quoted = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (quoted) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    cur += '"';
                    ++i;
                } else {
                    quoted = false;
                }
            } else {
                cur += c;
            }
        } else if (c == '"') {
            quoted = true;
        } else if (c == ',') {
            fields.push_back(cur);
            cur.clear();
        } else if (c != '\r') {
            cur += c;
        }
    }
    fields.push_back(cur);
    return fields;
}

static void LoadRecords(std::vector<Record>& out)
{
    out.clear();
    std::ifstream in(RecordsPath(), std::ios::binary);
    if (!in) return;
    std::string line;
    bool first = true;
    while (std::getline(in, line)) {
        if (first) {
            first = false;
            if (line.size() >= 3 && (unsigned char)line[0] == 0xEF) continue; // 跳过 UTF-8 BOM
            if (line.find("时间") == 0) continue;                              // 跳过表头
        }
        if (line.empty()) continue;
        const std::vector<std::string> f = ParseCsvLine(line);
        if (f.size() < 5) continue;
        Record r;
        r.time = f[0];
        r.machine = f[1];
        r.expiry = f[2];
        r.note = f[3];
        r.code = f[4];
        out.push_back(r);
    }
}

static bool SaveRecords(const std::vector<Record>& records)
{
    std::ofstream out(RecordsPath(), std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out << "\xEF\xBB\xBF"; // BOM，Excel 打开不乱码
    out << "时间,机器码,有效期,备注,注册码\r\n";
    for (size_t i = 0; i < records.size(); ++i) {
        const Record& r = records[i];
        out << CsvEscape(r.time) << "," << CsvEscape(r.machine) << "," << CsvEscape(r.expiry) << ","
            << CsvEscape(r.note) << "," << CsvEscape(r.code) << "\r\n";
    }
    return out.good();
}

// -----------------------------------------------------------------------------
// 界面
// -----------------------------------------------------------------------------
struct ToolState
{
    char machine[64] = {0};
    int validity = 0; // 0 永久 / 1 按天 / 2 指定日期
    int days = 365;
    char until[32] = "2027-12-31";
    char note[128] = {0};
    char generated[64] = {0};
    std::string generatedExpiry;
    std::string message;
    bool messageOk = false;
    char verifyCode[64] = {0};
    std::string verifyResult;
    bool verifyOk = false;
    std::vector<Record> records;
};

static void ApplyTheme()
{
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 0.0f;
    style.ChildRounding = 6.0f;
    style.FrameRounding = 5.0f;
    style.GrabRounding = 5.0f;
    style.ItemSpacing = ImVec2(10, 8);
    style.WindowPadding = ImVec2(16, 14);
    if (g_uiScale != 1.0f) style.ScaleAllSizes(g_uiScale);

    ImVec4* c = style.Colors;
    c[ImGuiCol_WindowBg] = ImVec4(0.09f, 0.10f, 0.12f, 1.00f);
    c[ImGuiCol_ChildBg] = ImVec4(0.12f, 0.13f, 0.16f, 1.00f);
    c[ImGuiCol_Border] = ImVec4(0.24f, 0.26f, 0.30f, 1.00f);
    c[ImGuiCol_FrameBg] = ImVec4(0.16f, 0.18f, 0.22f, 1.00f);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.22f, 0.25f, 0.30f, 1.00f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.26f, 0.30f, 0.36f, 1.00f);
    c[ImGuiCol_Button] = ImVec4(0.22f, 0.25f, 0.30f, 1.00f);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.28f, 0.32f, 0.38f, 1.00f);
    c[ImGuiCol_ButtonActive] = ImVec4(0.33f, 0.38f, 0.45f, 1.00f);
    c[ImGuiCol_Header] = ImVec4(0.16f, 0.32f, 0.50f, 1.00f);
    c[ImGuiCol_HeaderHovered] = ImVec4(0.22f, 0.42f, 0.64f, 1.00f);
    c[ImGuiCol_HeaderActive] = ImVec4(0.26f, 0.50f, 0.76f, 1.00f);
    c[ImGuiCol_Text] = ImVec4(0.90f, 0.92f, 0.94f, 1.00f);
    c[ImGuiCol_TextDisabled] = ImVec4(0.55f, 0.57f, 0.60f, 1.00f);
    c[ImGuiCol_Separator] = ImVec4(0.24f, 0.26f, 0.30f, 1.00f);
    c[ImGuiCol_TableHeaderBg] = ImVec4(0.15f, 0.17f, 0.20f, 1.00f);
    c[ImGuiCol_TableBorderStrong] = ImVec4(0.26f, 0.29f, 0.34f, 1.00f);
    c[ImGuiCol_TableBorderLight] = ImVec4(0.20f, 0.22f, 0.26f, 1.00f);
}

static void LoadUiFont(ImGuiIO& io)
{
    const float fontSize = std::min(40.0f, std::max(14.0f, 18.0f * g_uiScale));
    const char* candidates[] = {"C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyh.ttf",
                               "C:/Windows/Fonts/simhei.ttf"};
    ImFontConfig cfg;
    cfg.OversampleH = 2;
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        FILE* f = fopen(candidates[i], "rb");
        if (!f) continue;
        fclose(f);
        if (io.Fonts->AddFontFromFileTTF(candidates[i], fontSize, &cfg,
                                         io.Fonts->GetGlyphRangesChineseFull())) {
            return;
        }
    }
    io.Fonts->AddFontDefault();
}

static void DrawTool(ToolState& st)
{
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(vp->WorkSize);
    ImGui::Begin("##keygen", nullptr,
                 ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                     ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse |
                     ImGuiWindowFlags_NoSavedSettings);

    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.35f, 0.90f, 0.65f, 1.0f));
    ImGui::SetWindowFontScale(1.35f);
    ImGui::TextUnformatted("视觉标准化管理系统 注册码工具");
    ImGui::SetWindowFontScale(1.0f);
    ImGui::PopStyleColor();
    ImGui::TextDisabled("输入客户提供的机器码生成注册码；每次发码自动记录在 keygen_records.csv");
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    // ---- 发码 ----
    ImGui::TextColored(ImVec4(0.55f, 0.78f, 1.0f, 1.0f), "生成注册码");
    ImGui::Spacing();

    ImGui::TextUnformatted("机器码");
    ImGui::SameLine(110.0f * g_uiScale);
    ImGui::SetNextItemWidth(330.0f * g_uiScale);
    ImGui::InputText("##machine", st.machine, sizeof(st.machine),
                     ImGuiInputTextFlags_CharsUppercase);
    ImGui::SameLine();
    if (ImGui::Button("粘贴##machine")) {
        const char* clip = ImGui::GetClipboardText();
        if (clip) {
            std::snprintf(st.machine, sizeof(st.machine), "%s", clip);
        }
    }
    const std::string machineNorm = NormalizeLicenseText(st.machine);
    if (!st.machine[0]) {
        ImGui::TextDisabled("格式：XXXX-XXXX-XXXX-XXXX（可从软件注册窗口复制）");
    } else if (machineNorm.size() == 16) {
        ImGui::TextDisabled("识别为：%s", FormatMachine(machineNorm).c_str());
    } else {
        ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.45f, 1.0f),
                           "机器码应为 16 位字母数字（当前 %d 位）", (int)machineNorm.size());
    }

    ImGui::Spacing();
    ImGui::TextUnformatted("有效期");
    ImGui::SameLine(110.0f * g_uiScale);
    ImGui::RadioButton("永久", &st.validity, 0);
    ImGui::SameLine();
    ImGui::RadioButton("按天", &st.validity, 1);
    ImGui::SameLine();
    ImGui::BeginDisabled(st.validity != 1);
    ImGui::SetNextItemWidth(90.0f * g_uiScale);
    ImGui::InputInt("天", &st.days, 0, 0);
    ImGui::EndDisabled();
    st.days = std::max(1, std::min(30000, st.days));
    ImGui::SameLine();
    ImGui::RadioButton("到指定日期", &st.validity, 2);
    ImGui::SameLine();
    ImGui::BeginDisabled(st.validity != 2);
    ImGui::SetNextItemWidth(130.0f * g_uiScale);
    ImGui::InputText("##until", st.until, sizeof(st.until));
    ImGui::EndDisabled();

    ImGui::TextUnformatted("备注");
    ImGui::SameLine(110.0f * g_uiScale);
    ImGui::SetNextItemWidth(330.0f * g_uiScale);
    ImGui::InputText("##note", st.note, sizeof(st.note));
    ImGui::SameLine();
    ImGui::TextDisabled("客户 / 设备名，可留空");

    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.55f, 0.36f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.21f, 0.68f, 0.46f, 1.0f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.25f, 0.78f, 0.54f, 1.0f));
    const bool generate = ImGui::Button("生成注册码", ImVec2(150.0f * g_uiScale, 0));
    ImGui::PopStyleColor(3);

    if (generate) {
        st.message.clear();
        st.messageOk = false;
        st.generated[0] = '\0';
        st.generatedExpiry.clear();
        if (machineNorm.size() != 16) {
            st.message = "机器码格式不正确：应为 16 位字母数字（形如 XXXX-XXXX-XXXX-XXXX）";
        } else {
            unsigned short expireDay = kLicensePermanent;
            const int today = (int)TodayDayNumber();
            if (st.validity == 1) {
                if (today + st.days >= (int)kLicensePermanent) {
                    st.message = "有效期超出可表示范围";
                } else {
                    expireDay = (unsigned short)(today + st.days);
                }
            } else if (st.validity == 2) {
                expireDay = DateToDayNumber(st.until);
                if (expireDay == 0) {
                    st.message = "日期格式不正确：应为 YYYY-MM-DD（且不早于 2020-01-02）";
                }
            }
            if (st.message.empty()) {
                const std::string code = MakeLicenseCode(machineNorm, expireDay);
                const std::string expiry = (expireDay == kLicensePermanent)
                                               ? std::string("永久")
                                               : DayNumberToDate(expireDay);
                std::snprintf(st.generated, sizeof(st.generated), "%s", code.c_str());
                st.generatedExpiry = expiry;
                st.message = "注册码已生成，可复制发给客户";
                st.messageOk = true;

                Record r;
                r.time = NowString();
                r.machine = FormatMachine(machineNorm);
                r.expiry = expiry;
                r.note = st.note;
                r.code = code;
                st.records.insert(st.records.begin(), r);
                SaveRecords(st.records);
            }
        }
    }

    if (st.generated[0]) {
        ImGui::Spacing();
        ImGui::TextUnformatted("注册码");
        ImGui::SameLine(110.0f * g_uiScale);
        ImGui::SetNextItemWidth(330.0f * g_uiScale);
        ImGui::InputText("##generated", st.generated, sizeof(st.generated),
                         ImGuiInputTextFlags_ReadOnly);
        ImGui::SameLine();
        if (ImGui::Button("复制注册码")) ImGui::SetClipboardText(st.generated);
        ImGui::SameLine();
        ImGui::TextDisabled("有效期：%s", st.generatedExpiry.c_str());
    }
    if (!st.message.empty()) {
        ImGui::Spacing();
        ImGui::TextColored(st.messageOk ? ImVec4(0.45f, 0.92f, 0.62f, 1.0f)
                                        : ImVec4(0.95f, 0.45f, 0.45f, 1.0f),
                           "%s", st.message.c_str());
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    // ---- 校验 ----
    ImGui::TextColored(ImVec4(0.55f, 0.78f, 1.0f, 1.0f), "校验注册码");
    ImGui::Spacing();
    ImGui::TextUnformatted("注册码");
    ImGui::SameLine(110.0f * g_uiScale);
    ImGui::SetNextItemWidth(330.0f * g_uiScale);
    ImGui::InputText("##verify", st.verifyCode, sizeof(st.verifyCode),
                     ImGuiInputTextFlags_CharsUppercase);
    ImGui::SameLine();
    const bool verify = ImGui::Button("校验##verify");
    if (verify) {
        st.verifyResult.clear();
        st.verifyOk = false;
        if (machineNorm.size() != 16) {
            st.verifyResult = "请先填写正确的机器码";
        } else {
            unsigned short day = 0;
            const std::string code = NormalizeLicenseText(st.verifyCode);
            switch (VerifyLicenseCode(code, machineNorm, &day)) {
            case 0:
                st.verifyOk = true;
                st.verifyResult = (day == kLicensePermanent)
                                      ? "有效：永久授权"
                                      : ("有效：到期日 " + DayNumberToDate(day));
                break;
            case 3:
                st.verifyResult = "无效：已过期（到期日 " + DayNumberToDate(day) + "）";
                break;
            case 2:
                st.verifyResult = "无效：与机器码不匹配";
                break;
            default:
                st.verifyResult = "无效：注册码格式错误";
                break;
            }
        }
    }
    if (!st.verifyResult.empty()) {
        ImGui::TextColored(st.verifyOk ? ImVec4(0.45f, 0.92f, 0.62f, 1.0f)
                                       : ImVec4(0.95f, 0.45f, 0.45f, 1.0f),
                           "%s", st.verifyResult.c_str());
    }

    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();

    // ---- 发码记录 ----
    ImGui::TextColored(ImVec4(0.55f, 0.78f, 1.0f, 1.0f), "发码记录");
    ImGui::SameLine();
    ImGui::TextDisabled("(%d 条)", (int)st.records.size());
    ImGui::SameLine();
    if (ImGui::SmallButton("打开记录文件")) {
        ShellExecuteW(nullptr, L"open", std::filesystem::path(RecordsPath()).wstring().c_str(),
                      nullptr, nullptr, SW_SHOWNORMAL);
    }
    if (ImGui::BeginTable("##records", 6,
                          ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                              ImGuiTableFlags_ScrollY,
                          ImVec2(0, 190.0f * g_uiScale))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn("时间", ImGuiTableColumnFlags_WidthFixed, 150.0f * g_uiScale);
        ImGui::TableSetupColumn("机器码", ImGuiTableColumnFlags_WidthFixed, 150.0f * g_uiScale);
        ImGui::TableSetupColumn("有效期", ImGuiTableColumnFlags_WidthFixed, 100.0f * g_uiScale);
        ImGui::TableSetupColumn("备注", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("注册码", ImGuiTableColumnFlags_WidthFixed, 150.0f * g_uiScale);
        ImGui::TableSetupColumn("操作", ImGuiTableColumnFlags_WidthFixed, 60.0f * g_uiScale);
        ImGui::TableHeadersRow();
        for (size_t i = 0; i < st.records.size(); ++i) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(st.records[i].time.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(st.records[i].machine.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(st.records[i].expiry.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(st.records[i].note.c_str());
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(st.records[i].code.c_str());
            ImGui::TableNextColumn();
            ImGui::PushID((int)i);
            if (ImGui::SmallButton("复制")) {
                ImGui::SetClipboardText(st.records[i].code.c_str());
            }
            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (st.records.empty()) {
        ImGui::TextDisabled("还没有发码记录，生成一次注册码就会自动记录");
    }

    ImGui::End();
}

// -----------------------------------------------------------------------------
// 入口
// -----------------------------------------------------------------------------
int main()
{
    SetProcessDPIAware();
    g_uiScale = 1.0f;
    if (HDC dc = GetDC(nullptr)) {
        const int dpi = GetDeviceCaps(dc, LOGPIXELSX);
        ReleaseDC(nullptr, dc);
        if (dpi > 96) g_uiScale = (float)dpi / 96.0f;
    }

    WNDCLASSEXW wc;
    ZeroMemory(&wc, sizeof(wc));
    wc.cbSize = sizeof(wc);
    wc.style = CS_CLASSDC;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    wc.lpszClassName = L"AisopKeygenUi";
    RegisterClassExW(&wc);

    const int winW = (int)(980.0f * g_uiScale);
    const int winH = (int)(760.0f * g_uiScale);
    const int scrW = GetSystemMetrics(SM_CXSCREEN);
    const int scrH = GetSystemMetrics(SM_CYSCREEN);
    // 小屏 / 高 DPI 时别让窗口超出屏幕
    const int winW2 = std::min(winW, (int)(scrW * 0.92f));
    const int winH2 = std::min(winH, (int)(scrH * 0.88f));
    HWND hwnd = CreateWindowW(wc.lpszClassName, L"视觉标准化管理系统 注册码工具", WS_OVERLAPPEDWINDOW,
                              std::max(0, (scrW - winW2) / 2), std::max(0, (scrH - winH2) / 2),
                              winW2, winH2, nullptr, nullptr, wc.hInstance, nullptr);
    if (!hwnd) return 1;
    if (!CreateDeviceD3D(hwnd)) {
        CleanupDeviceD3D();
        return 1;
    }
    ShowWindow(hwnd, SW_SHOWDEFAULT);
    UpdateWindow(hwnd);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    // 窗口布局跟发码记录一样放 exe 同级，不落在启动时的工作目录
    static const std::string iniPath =
        (std::filesystem::path(ExeDirectory()) / "keygen_imgui.ini").string();
    io.IniFilename = iniPath.c_str();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    LoadUiFont(io);
    ApplyTheme();
    ImGui_ImplWin32_Init(hwnd);
    ImGui_ImplDX11_Init(g_device, g_context);

    ToolState state;
    LoadRecords(state.records);

    bool running = true;
    while (running) {
        MSG msg;
        while (PeekMessage(&msg, nullptr, 0U, 0U, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessage(&msg);
            if (msg.message == WM_QUIT) running = false;
        }
        if (!running) break;

        if (g_resizeW != 0 && g_resizeH != 0) {
            CleanupRenderTarget();
            g_swapChain->ResizeBuffers(0, g_resizeW, g_resizeH, DXGI_FORMAT_UNKNOWN, 0);
            g_resizeW = g_resizeH = 0;
            CreateRenderTarget();
        }
        if (!g_rtv) CreateRenderTarget();

        ImGui_ImplDX11_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
        DrawTool(state);
        ImGui::Render();

        const float clear[4] = {0.06f, 0.07f, 0.09f, 1.0f};
        g_context->OMSetRenderTargets(1, &g_rtv, nullptr);
        g_context->ClearRenderTargetView(g_rtv, clear);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
        g_swapChain->Present(1, 0);
    }

    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    CleanupDeviceD3D();
    DestroyWindow(hwnd);
    UnregisterClassW(wc.lpszClassName, wc.hInstance);
    return 0;
}