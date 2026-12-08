// license.cpp
#include "license.h"

#include "app_settings.h"
#ifdef __ANDROID__
#  include "android_paths.h"
#endif
#include "license_codec.h"
#include "sha256.h"

#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace
{
std::string RawFingerprint()
{
#if defined(__ANDROID__)
    // Android：使用系统分配的 ANDROID_ID 作为本机指纹，由 JNI 启动时传入
    return "AISOP-MC-v1|" + AndroidDeviceId();
#elif defined(_WIN32)
    char winDir[MAX_PATH] = {0};
    char root[4] = "C:\\";
    if (GetWindowsDirectoryA(winDir, MAX_PATH) >= 3 && winDir[1] == ':') {
        root[0] = winDir[0];
    }

    DWORD serial = 0;
    GetVolumeInformationA(root, nullptr, 0, &serial, nullptr, nullptr, nullptr, 0);

    char computer[256] = {0};
    DWORD n = (DWORD)sizeof(computer);
    GetComputerNameA(computer, &n);

    char buf[512];
    std::snprintf(buf, sizeof(buf), "AISOP-MC-v1|%08lX|%s", (unsigned long)serial, computer);
    return std::string(buf);
#else
    std::ifstream in("/etc/machine-id");
    std::string id;
    if (in) std::getline(in, id);
    if (id.empty()) id = "unknown";
    return "AISOP-MC-v1|" + id;
#endif
}

std::string GroupMachineCode(const std::string& hex16)
{
    std::string out;
    for (size_t i = 0; i < hex16.size(); ++i) {
        if (i > 0 && i % 4 == 0) out.push_back('-');
        out.push_back((char)std::toupper((unsigned char)hex16[i]));
    }
    return out;
}

std::map<std::string, std::string> ReadIni(const fs::path& path)
{
    std::map<std::string, std::string> kv;
    std::ifstream in(path);
    if (!in) return kv;
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        size_t b = 0;
        while (b < line.size() && (line[b] == ' ' || line[b] == '\t')) ++b;
        if (b >= line.size() || line[b] == '#' || line[b] == ';' || line[b] == '[') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = line.substr(b, eq - b);
        std::string val = line.substr(eq + 1);
        while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) key.pop_back();
        size_t vb = 0;
        while (vb < val.size() && (val[vb] == ' ' || val[vb] == '\t')) ++vb;
        kv[key] = val.substr(vb);
    }
    return kv;
}
} // namespace

std::string MachineCode()
{
    const std::string hex = Sha256Hex(RawFingerprint());
    return GroupMachineCode(hex.substr(0, 16));
}

LicenseStatus CheckLicense()
{
    LicenseStatus st;
    st.message = "未注册";

    const fs::path path = fs::path(SettingsDirectory()) / "license.ini";
    const std::map<std::string, std::string> kv = ReadIni(path);
    if (kv.empty()) return st;

    const std::map<std::string, std::string>::const_iterator it = kv.find("code");
    if (it == kv.end() || it->second.empty()) return st;

    unsigned short day = 0;
    const int rc = VerifyLicenseCode(it->second, MachineCode(), &day);
    if (rc == 3) {
        st.expired = true;
        st.message = "授权已过期，请重新注册";
        return st;
    }
    if (rc != 0) {
        st.message = "授权无效或与本机不匹配";
        return st;
    }

    st.registered = true;
    if (day == kLicensePermanent) {
        st.message = "已注册（永久有效）";
    } else {
        st.expiresAt = DayNumberToDate(day);
        st.daysLeft = (int)day - (int)TodayDayNumber();
        st.message = "已注册，有效期至 " + st.expiresAt;
    }
    return st;
}

bool ActivateLicense(const std::string& code, std::string& err)
{
    const std::string machine = MachineCode();
    unsigned short day = 0;
    const int rc = VerifyLicenseCode(code, machine, &day);
    if (rc == 1) {
        err = "注册码格式不正确，请核对后重新输入";
        return false;
    }
    if (rc == 2) {
        err = "注册码与本机不匹配，请确认机器码是否正确";
        return false;
    }
    if (rc == 3) {
        err = "该注册码已过期";
        return false;
    }

    std::error_code ec;
    const fs::path dir = fs::path(SettingsDirectory());
    fs::create_directories(dir, ec);
    if (ec) {
        err = "无法创建配置目录：" + ec.message();
        return false;
    }

    const fs::path path = dir / "license.ini";
    std::ofstream out(path, std::ios::trunc);
    if (!out) {
        err = "无法写入授权文件 license.ini";
        return false;
    }
    out << "# AISOP 软件授权（请勿手工修改）\n";
    out << "code=" << NormalizeLicenseText(code) << "\n";
    out << "machine=" << NormalizeLicenseText(machine) << "\n";
    out << "expires=" << (day == kLicensePermanent ? std::string("permanent")
                                                  : DayNumberToDate(day))
        << "\n";
    out.close();
    if (!out.good()) {
        err = "授权文件写入失败";
        return false;
    }
    return true;
}