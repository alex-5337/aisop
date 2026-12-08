// keygen.cpp
// 命令行注册机：根据客户提供的机器码生成注册码（可视化版见 keygen_gui.cpp）。
// 此程序只发给内部发码人员，不要随软件分发。
//
// 用法：
//   keygen_cli.exe <机器码>
//   keygen_cli.exe <机器码> --days 365
//   keygen_cli.exe <机器码> --until 2027-12-31
//   keygen_cli.exe <机器码> --permanent
#include "license_codec.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#endif

static void Usage()
{
    std::printf(
        "用法：\n"
        "  keygen_cli.exe <机器码>                    生成永久注册码\n"
        "  keygen_cli.exe <机器码> --days 365         自今天起 N 天有效\n"
        "  keygen_cli.exe <机器码> --until 2027-12-31 指定到期日期\n"
        "  keygen_cli.exe <机器码> --permanent        永久有效\n");
}

int main(int argc, char** argv)
{
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif

    if (argc < 2) {
        Usage();
        return 2;
    }

    const std::string machine = NormalizeLicenseText(argv[1]);
    if (machine.size() != 16) {
        std::printf("机器码格式不正确：应为 16 位字母数字（形如 XXXX-XXXX-XXXX-XXXX）\n");
        return 2;
    }

    unsigned short expireDay = kLicensePermanent;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--permanent") {
            expireDay = kLicensePermanent;
        } else if (a == "--days") {
            if (i + 1 >= argc) {
                std::printf("--days 缺少天数\n");
                return 2;
            }
            const int days = std::atoi(argv[++i]);
            if (days <= 0) {
                std::printf("天数必须大于 0\n");
                return 2;
            }
            const int today = (int)TodayDayNumber();
            if (today + days >= (int)kLicensePermanent) {
                std::printf("有效期超出可表示范围\n");
                return 2;
            }
            expireDay = (unsigned short)(today + days);
        } else if (a == "--until") {
            if (i + 1 >= argc) {
                std::printf("--until 缺少日期\n");
                return 2;
            }
            const unsigned short day = DateToDayNumber(argv[++i]);
            if (day == 0) {
                std::printf("日期格式不正确：应为 YYYY-MM-DD（且不早于 2020-01-02）\n");
                return 2;
            }
            expireDay = day;
        } else {
            std::printf("未知参数：%s\n", a.c_str());
            Usage();
            return 2;
        }
    }

    const std::string code = MakeLicenseCode(machine, expireDay);
    const std::string expires =
        (expireDay == kLicensePermanent) ? std::string("永久") : DayNumberToDate(expireDay);

    std::printf("\n");
    std::printf("机器码：%s\n", argv[1]);
    std::printf("有效期：%s\n", expires.c_str());
    std::printf("注册码：%s\n", code.c_str());
    std::printf("\n");
    return 0;
}