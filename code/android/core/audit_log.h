// audit_log.h
// 审计日志：只追加、按天切分、保留 180 天。
// 每次检测任务额外生成一份 session.json 清单（识别结果 + 录像分段），
// 结束时写 SHA-256 校验文件并置为只读，供追溯审计。
#pragma once

#include <string>

// 识别结果（任务清单中的一条记录）
struct AuditRecord
{
    std::string time;     // 识别时间（业务时间）
    std::string type;     // 条码类型
    std::string data;     // 条码内容
    std::string snapshot; // 截图文件名（可为空）
};

// 初始化：确定日志目录、清理过期日志、安装崩溃钩子
void AuditLogInit();

// 关闭：把未正常结束的任务按“程序退出”收尾
void AuditLogShutdown();

// 写一行审计事件（线程安全、只追加）
void AuditEvent(const char* kind, const char* fmt, ...);

// 任务开始 / 记录识别结果 / 登记录像分段 / 任务结束
void AuditTaskBegin(const std::string& code, const std::string& dir,
                    const std::string& device, const std::string& format,
                    int width, int height, double fps, const std::string& settings);
void AuditTaskRecord(const AuditRecord& r);
void AuditTaskVideo(const std::string& file, long long bytes);
void AuditTaskEnd(const char* status);
bool AuditTaskActive();

// 操作人（系统登录用户名）、机器名
std::string AuditOperatorName();
std::string AuditMachineName();

// 完整时间戳：YYYY-MM-DD HH:MM:SS.mmm（本地时间）
std::string AuditTimestamp();