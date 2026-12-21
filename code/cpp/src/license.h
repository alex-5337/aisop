// license.h
// 软件注册：机器码、注册码校验、授权文件读写。
#pragma once

#include <string>

struct LicenseStatus
{
    bool registered = false;
    bool expired = false;
    int daysLeft = -1;      // 剩余天数；-1 表示永久或未注册
    std::string expiresAt;  // 到期日期 YYYY-MM-DD；空表示永久
    std::string message;    // 界面显示文案
};

// 本机机器码（16 位，按 4-4-4-4 分组显示）
std::string MachineCode();

// 读取并校验 common/runtime/license.ini
LicenseStatus CheckLicense();

// 校验并保存注册码；成功返回 true，失败通过 err 返回原因
bool ActivateLicense(const std::string& code, std::string& err);