// platform_glfw.cpp
// Linux 平台层：GLFW 窗口 + OpenGL3 + ImGui 后端。
#include "app_options.h"
#include "app_settings.h"
#include "audit_log.h"
#include "ui_app.h"

#include <algorithm>
#include <string>
#include <vector>

#ifndef _WIN32

#include "app_icon.h"

#include <GLFW/glfw3.h>

#include "backends/imgui_impl_glfw.h"
#include "backends/imgui_impl_opengl3.h"

class GlVideoTexture : public VideoTexture
{
public:
    ~GlVideoTexture() override
    {
        if (tex_) glDeleteTextures(1, &tex_);
    }

    ImTextureID Upload(const cv::Mat& bgr) override
    {
        if (bgr.empty()) return (ImTextureID)0;
        cv::Mat rgba;
        cv::cvtColor(bgr, rgba, cv::COLOR_BGR2RGBA);
        if (!tex_ || width_ != rgba.cols || height_ != rgba.rows) {
            if (!tex_) glGenTextures(1, &tex_);
            width_ = rgba.cols;
            height_ = rgba.rows;
            glBindTexture(GL_TEXTURE_2D, tex_);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width_, height_, 0, GL_RGBA, GL_UNSIGNED_BYTE,
                         rgba.data);
        } else {
            glBindTexture(GL_TEXTURE_2D, tex_);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width_, height_, GL_RGBA, GL_UNSIGNED_BYTE,
                            rgba.data);
        }
        return (ImTextureID)(intptr_t)tex_;
    }

private:
    GLuint tex_ = 0;
    int width_ = 0;
    int height_ = 0;
};

int RunUi(const Options& o)
{
    glfwSetErrorCallback([](int code, const char* desc) {
        ConsoleErr("GLFW error %d: %s\n", code, desc);
    });
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);

    int winW = 1320, winH = 860;
    if (GLFWmonitor* mon = glfwGetPrimaryMonitor()) {
        int mx = 0, my = 0, mw = 0, mh = 0;
        glfwGetMonitorWorkarea(mon, &mx, &my, &mw, &mh);
        if (mw > 0 && mh > 0) {
            winW = std::min(1360, mw - 40);
            winH = std::min(900, mh - 40);
            if (winW < 800) winW = mw;
            if (winH < 600) winH = mh;
        }
    }

    GLFWwindow* window = glfwCreateWindow(winW, winH, "视觉标准化管理系统", nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        return 1;
    }

    GLFWimage icon;
    icon.width = kAppIconSize;
    icon.height = kAppIconSize;
    icon.pixels = const_cast<unsigned char*>(kAppIconPixels);
    glfwSetWindowIcon(window, 1, &icon);

    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    // 按显示器缩放放大界面（X11 通常为 1.0，Wayland/高分屏可能 >1）
    float scaleX = 1.0f, scaleY = 1.0f;
    glfwGetWindowContentScale(window, &scaleX, &scaleY);
    const float uiScale = std::max(1.0f, std::max(scaleX, scaleY));

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = ImGuiIniFilename();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    LoadUiFont(io, uiScale);
    ApplyTheme(uiScale);
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 130");

    AppState app;
    RefreshDevices(app);
    if (o.autoStart) StartSession(app);
    GlVideoTexture texture;
    app.texture = &texture;

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        DrawApp(app);
        ImGui::Render();

        int w = 0, h = 0;
        glfwGetFramebufferSize(window, &w, &h);
        glViewport(0, 0, w, h);
        glClearColor(0.06f, 0.07f, 0.09f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
    }

    // 与 Windows 侧一致：退出前把录像队列写完并登记，避免任务清单漏掉录像
    app.recorder.End();
    app.session.Close();
    SaveAppStateSettings(app);
    AuditLogShutdown();
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}

#endif
