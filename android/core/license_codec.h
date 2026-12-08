// license_codec.h
// 注册码编解码（主程序与注册机共用，纯算法、无平台依赖）。
//
// 令牌 10 字节 = [版本 1][到期日 2，大端][签名 7]
// 签名 = SHA256(密钥 | 机器码 | 到期日) 的前 7 字节
// 令牌按 Base32 编码成 16 个字符，显示为 4-4-4-4 分组。
// 到期日 = 距 2020-01-01 的天数；0xFFFF 表示永久。
#pragma once

#include <string>

constexpr unsigned short kLicensePermanent = 0xFFFF;

// 规范化机器码 / 注册码：仅保留字母数字并转大写
std::string NormalizeLicenseText(const std::string& text);

// 生成注册码（注册机使用）
std::string MakeLicenseCode(const std::string& machineCode, unsigned short expireDay);

// 校验注册码：0=有效；1=格式错误；2=与本机不匹配；3=已过期
int VerifyLicenseCode(const std::string& code, const std::string& machineCode,
                      unsigned short* expireDay);

// 日期换算（基于本地日期）
unsigned short TodayDayNumber();
unsigned short DateToDayNumber(const std::string& date); // 支持 YYYY-MM-DD / YYYYMMDD
std::string DayNumberToDate(unsigned short day);         // 返回 YYYY-MM-DD；永久返回空