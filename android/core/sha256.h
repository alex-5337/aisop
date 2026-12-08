// sha256.h
// 精简 SHA-256 实现，供审计清单校验与注册码签名共用。
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

class Sha256
{
public:
    Sha256();
    void Update(const void* data, size_t len);
    std::string HexDigest();

private:
    void Reset();
    static uint32_t Rotr(uint32_t x, int n);
    void Transform(const uint8_t* block);

    uint32_t h_[8];
    uint64_t total_;
    uint8_t buf_[64];
    size_t bufLen_;
};

std::string Sha256Hex(const std::string& data);
std::string Sha256FileHex(const std::filesystem::path& path);