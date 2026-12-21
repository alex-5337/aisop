// license_codec.cpp
#include "license_codec.h"

#include "sha256.h"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <ctime>

namespace
{
// 签名密钥：改动必须同时重新编译主程序与注册机，否则已发出的注册码全部失效。
const char* kSecret = "AISOP-LIC-v1-9f2c7b41d6e8a05c";

// Base32 字母表：去掉易混淆的 0/1/I/O
const char* kAlphabet = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ";

const unsigned short kEpochDays = 18262; // 2020-01-01 距 1970-01-01 的天数

int HexVal(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

std::string Base32Encode(const unsigned char* data, size_t len)
{
    std::string out;
    out.reserve((len * 8 + 4) / 5);
    unsigned int buffer = 0;
    int bits = 0;
    for (size_t i = 0; i < len; ++i) {
        buffer = (buffer << 8) | data[i];
        bits += 8;
        while (bits >= 5) {
            bits -= 5;
            out.push_back(kAlphabet[(buffer >> bits) & 0x1F]);
        }
    }
    if (bits > 0) out.push_back(kAlphabet[(buffer << (5 - bits)) & 0x1F]);
    return out;
}

bool Base32Decode(const std::string& text, std::string& bytes)
{
    unsigned int buffer = 0;
    int bits = 0;
    bytes.clear();
    for (size_t i = 0; i < text.size(); ++i) {
        const char* p = std::strchr(kAlphabet, text[i]);
        if (!p) return false;
        buffer = (buffer << 5) | (unsigned int)(p - kAlphabet);
        bits += 5;
        if (bits >= 8) {
            bits -= 8;
            bytes.push_back((char)((buffer >> bits) & 0xFF));
        }
    }
    return bits == 0;
}

// 公历日期 <-> 自 1970-01-01 的天数（Howard Hinnant 算法）
int DaysFromCivil(int y, unsigned m, unsigned d)
{
    y -= m <= 2;
    const int era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = (unsigned)(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + (int)doe - 719468;
}

void CivilFromDays(int z, int& y, unsigned& m, unsigned& d)
{
    z += 719468;
    const int era = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned doe = (unsigned)(z - era * 146097);
    const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    y = (int)yoe + era * 400;
    const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const unsigned mp = (5 * doy + 2) / 153;
    d = doy - (153 * mp + 2) / 5 + 1;
    m = mp + (mp < 10 ? 3 : -9);
    y += (m <= 2);
}

unsigned short ClampDay(long long day)
{
    if (day < 0) return 0;
    if (day >= (long long)kLicensePermanent) return (unsigned short)(kLicensePermanent - 1);
    return (unsigned short)day;
}
} // namespace

std::string NormalizeLicenseText(const std::string& text)
{
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        const unsigned char c = (unsigned char)text[i];
        if (std::isalnum(c)) out.push_back((char)std::toupper(c));
    }
    return out;
}

std::string MakeLicenseCode(const std::string& machineCode, unsigned short expireDay)
{
    const std::string machine = NormalizeLicenseText(machineCode);

    char ch[8];
    std::snprintf(ch, sizeof(ch), "%u", (unsigned)expireDay);
    const std::string msg = std::string(kSecret) + "|" + machine + "|" + ch;
    const std::string sigHex = Sha256Hex(msg);

    unsigned char token[10];
    token[0] = 1; // 版本
    token[1] = (unsigned char)((expireDay >> 8) & 0xFF);
    token[2] = (unsigned char)(expireDay & 0xFF);
    for (int i = 0; i < 7; ++i) {
        const int hi = HexVal(sigHex[(size_t)i * 2]);
        const int lo = HexVal(sigHex[(size_t)i * 2 + 1]);
        token[3 + i] = (unsigned char)(((hi < 0 ? 0 : hi) << 4) | (lo < 0 ? 0 : lo));
    }

    const std::string raw = Base32Encode(token, sizeof(token));
    std::string out;
    for (size_t i = 0; i < raw.size(); ++i) {
        if (i > 0 && i % 4 == 0) out.push_back('-');
        out.push_back(raw[i]);
    }
    return out;
}

int VerifyLicenseCode(const std::string& code, const std::string& machineCode,
                      unsigned short* expireDay)
{
    const std::string text = NormalizeLicenseText(code);
    std::string token;
    if (text.size() != 16 || !Base32Decode(text, token) || token.size() != 10) return 1;
    if ((unsigned char)token[0] != 1) return 1;

    const unsigned short day =
        (unsigned short)((((unsigned char)token[1]) << 8) | (unsigned char)token[2]);
    const std::string machine = NormalizeLicenseText(machineCode);

    char ch[8];
    std::snprintf(ch, sizeof(ch), "%u", (unsigned)day);
    const std::string msg = std::string(kSecret) + "|" + machine + "|" + ch;
    const std::string sigHex = Sha256Hex(msg);

    unsigned char expect[7];
    for (int i = 0; i < 7; ++i) {
        const int hi = HexVal(sigHex[(size_t)i * 2]);
        const int lo = HexVal(sigHex[(size_t)i * 2 + 1]);
        expect[i] = (unsigned char)(((hi < 0 ? 0 : hi) << 4) | (lo < 0 ? 0 : lo));
    }
    unsigned char diff = 0;
    for (int i = 0; i < 7; ++i) diff |= (unsigned char)(token[3 + i] ^ expect[i]);
    if (diff != 0) return 2;

    if (day != kLicensePermanent && day < TodayDayNumber()) return 3;

    if (expireDay) *expireDay = day;
    return 0;
}

unsigned short TodayDayNumber()
{
    const std::time_t t = std::time(nullptr);
    std::tm tmBuf{};
#ifdef _WIN32
    localtime_s(&tmBuf, &t);
#else
    localtime_r(&t, &tmBuf);
#endif
    const int days = DaysFromCivil(tmBuf.tm_year + 1900, (unsigned)(tmBuf.tm_mon + 1),
                                   (unsigned)tmBuf.tm_mday);
    return ClampDay((long long)days - (long long)kEpochDays);
}

unsigned short DateToDayNumber(const std::string& date)
{
    const std::string text = NormalizeLicenseText(date);
    if (text.size() != 8) return 0;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] < '0' || text[i] > '9') return 0;
    }
    int y = 0, m = 0, d = 0;
    std::sscanf(text.c_str(), "%4d%2d%2d", &y, &m, &d);
    if (y < 2020 || y > 2200 || m < 1 || m > 12 || d < 1 || d > 31) return 0;
    const int days = DaysFromCivil(y, (unsigned)m, (unsigned)d);
    return ClampDay((long long)days - (long long)kEpochDays);
}

std::string DayNumberToDate(unsigned short day)
{
    if (day == kLicensePermanent) return std::string();
    int y = 0;
    unsigned m = 0, d = 0;
    CivilFromDays((int)day + kEpochDays, y, m, d);
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", y, (int)m, (int)d);
    return std::string(buf);
}