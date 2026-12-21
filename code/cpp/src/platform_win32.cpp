// platform_win32.cpp
// Windows 平台层：Win32 窗口 + Direct3D 11 + ImGui 后端。
#include "app_options.h"
#include "app_settings.h"
#include "audit_log.h"
#include "ui_app.h"

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#ifdef _WIN32
#include <d3d11.h>
#include <dxgi.h>
#include <fcntl.h>
#include <io.h>
#include <shellapi.h>
#include <tchar.h>
#include <windows.h>

#include "backends/imgui_impl_dx11.h"
#include "backends/imgui_impl_win32.h"

static ID3D11Device* g_device = nullptr;
static ID3D11DeviceContext* g_context = nullptr;
static IDXGISwapChain* g_swapChain = nullptr;
static ID3D11RenderTargetView* g_rtv = nullptr;
static UINT g_resizeW = 0;
static UINT g_resizeH = 0;

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam,
                                                             LPARAM lParam);

class D3D11VideoTexture : public VideoTexture
{
public:
    explicit D3D11VideoTexture(ID3D11Device* dev, ID3D11DeviceContext* ctx)
        : device_(dev), context_(ctx) {}

    ~D3D11VideoTexture() { Release(); }

    ImTextureID Upload(const cv::Mat& bgr) override
    {
        if (bgr.empty() || !device_) return (ImTextureID)0;
        cv::Mat rgba;
        cv::cvtColor(bgr, rgba, cv::COLOR_BGR2RGBA);

        if (!texture_ || width_ != rgba.cols || height_ != rgba.rows) {
            Release();
            width_ = rgba.cols;
            height_ = rgba.rows;

            D3D11_TEXTURE2D_DESC desc;
            ZeroMemory(&desc, sizeof(desc));
            desc.Width = (UINT)width_;
            desc.Height = (UINT)height_;
            desc.MipLevels = 1;
            desc.ArraySize = 1;
            desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            desc.SampleDesc.Count = 1;
            desc.Usage = D3D11_USAGE_DEFAULT;
            desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
            if (FAILED(device_->CreateTexture2D(&desc, nullptr, &texture_))) {
                texture_ = nullptr;
                return (ImTextureID)0;
            }
            D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc;
            ZeroMemory(&srvDesc, sizeof(srvDesc));
            srvDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            srvDesc.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D;
            srvDesc.Texture2D.MipLevels = 1;
            if (FAILED(device_->CreateShaderResourceView(texture_, &srvDesc, &srv_))) {
                srv_ = nullptr;
                return (ImTextureID)0;
            }
        }

        context_->UpdateSubresource(texture_, 0, nullptr, rgba.data, (UINT)rgba.step, 0);
        return (ImTextureID)srv_;
    }

private:
    void Release()
    {
        if (srv_) {
            srv_->Release();
            srv_ = nullptr;
        }
        if (texture_) {
            texture_->Release();
            texture_ = nullptr;
        }
    }

    ID3D11Device* device_ = nullptr;
    ID3D11DeviceContext* context_ = nullptr;
    ID3D11Texture2D* texture_ = nullptr;
    ID3D11ShaderResourceView* srv_ = nullptr;
    int width_ = 0;
    int height_ = 0;
};

static bool CreateDeviceD3D(HWND hwnd)
{
    DXGI_SWAP_CHAIN_DESC sd;
    ZeroMemory(&sd, sizeof(sd));
    sd.BufferCount = 2;
    sd.BufferDesc.Width = 0;
    sd.BufferDesc.Height = 0;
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

static void CleanupRenderTarget()
{
    if (g_rtv) {
        g_rtv->Release();
        g_rtv = nullptr;
    }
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
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(hWnd, msg, wParam, lParam);
}

int RunUi(const Options& o)
{
    // 声明 DPI 感知，保证窗口坐标和屏幕像素一致（否则高分屏下界面会偏出屏幕）
    SetProcessDPIAware();

    // 按系统 DPI 缩放界面（96 DPI 为 1.0；150% 缩放 → 1.5）
    float uiScale = 1.0f;
    if (HDC screenDc = GetDC(nullptr)) {
        const int dpi = GetDeviceCaps(screenDc, LOGPIXELSX);
        ReleaseDC(nullptr, screenDc);
        if (dpi > 96) uiScale = (float)dpi / 96.0f;
    }

    WNDCLASSEXW wc;
    ZeroMemory(&wc, sizeof(wc));
    wc.cbSize = sizeof(wc);
    wc.style = CS_CLASSDC;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
    wc.hIcon = (HICON)LoadImageW(wc.hInstance, MAKEINTRESOURCEW(101), IMAGE_ICON, 0, 0,
                                 LR_DEFAULTSIZE | LR_SHARED);
    wc.hIconSm = (HICON)LoadImageW(wc.hInstance, MAKEINTRESOURCEW(101), IMAGE_ICON,
                                   GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON),
                                   LR_SHARED);
    wc.lpszClassName = L"AisopCameraUi";
    RegisterClassExW(&wc);

    // 直接最大化，避免不同 DPI / 分辨率下窗口超出屏幕
    HWND hwnd = CreateWindowW(wc.lpszClassName, L"视觉标准化管理系统", WS_OVERLAPPEDWINDOW,
                              CW_USEDEFAULT, CW_USEDEFAULT, 1200, 800, nullptr, nullptr,
                              wc.hInstance, nullptr);
    if (!hwnd) return 1;
    if (!CreateDeviceD3D(hwnd)) {
        CleanupDeviceD3D();
        return 1;
    }
    ShowWindow(hwnd, SW_SHOWMAXIMIZED);
    UpdateWindow(hwnd);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = ImGuiIniFilename();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    LoadUiFont(io, uiScale);
    ApplyTheme(uiScale);
    ImGui_ImplWin32_Init(hwnd);
    ImGui_ImplDX11_Init(g_device, g_context);

    AppState app;
    RefreshDevices(app);
    if (o.autoStart) StartSession(app);
    D3D11VideoTexture texture(g_device, g_context);
    app.texture = &texture;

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
        DrawApp(app);
        ImGui::Render();

        const float clear[4] = {0.06f, 0.07f, 0.09f, 1.0f};
        g_context->OMSetRenderTargets(1, &g_rtv, nullptr);
        g_context->ClearRenderTargetView(g_rtv, clear);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
        g_swapChain->Present(1, 0);
    }

    // 关窗时 WM_QUIT 直接跳出循环，DrawApp 的收尾分支来不及执行，
    // 这里补一次：把队列里的帧写完并登记录像，否则任务清单里录像段数是 0
    app.recorder.End();
    app.session.Close();
    SaveAppStateSettings(app);
    AuditLogShutdown();
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    CleanupDeviceD3D();
    DestroyWindow(hwnd);
    UnregisterClassW(wc.lpszClassName, wc.hInstance);
    return 0;
}

#endif
