// vbuild_process.h - one Win32 child process per Child, owned by a kill-on-close job.
//
// * args[0] is the absolute path of the executable. No shell is involved; the
//   command line is quoted for CommandLineToArgvW / the MSVC CRT.
// * stdout and stderr both go to cwd / "console.txt" (truncated), which other
//   readers may open concurrently (open it with FILE_SHARE_READ | FILE_SHARE_WRITE).
// * stdin is a private pipe when pipeInput is true (fed once by send()), NUL otherwise.
// * Only the child's own stdin/console handles are inherited (handle list), so
//   children launched concurrently never receive each other's pipe ends.
// * The parent polls done(). When the main process exits, any processes it left
//   behind in the job are terminated, so console.txt is complete once done() is true.
// * Every child has a deadline (default 1 hour). done(), send() and wait() kill the
//   whole job and throw std::runtime_error once it passes. Destroying a Child
//   that is still running kills its job as well.
#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

class Child {
public:
    Child(const std::vector<std::wstring>& args, const std::filesystem::path& cwd, bool pipeInput,
          std::chrono::milliseconds timeout = std::chrono::hours(1));
    Child(const Child&) = delete;
    Child& operator=(const Child&) = delete;
    ~Child();

    // True once the main process has exited (stragglers in its job are killed first).
    // Throws after killing the job when the deadline has passed.
    bool done();
    // Writes all bytes to the child's stdin, then closes it. Only once, only with pipeInput.
    // A child that exits without reading is not an error here; wait() reports its exit code.
    void send(const std::string& bytes);
    // Closes an unsent stdin (the child sees EOF), waits for exit, returns the exit code.
    int wait();

private:
    class Handle {
    public:
        Handle() = default;
        explicit Handle(HANDLE h) : h_(h == INVALID_HANDLE_VALUE ? nullptr : h) {}
        Handle(Handle&& o) noexcept : h_(o.h_) { o.h_ = nullptr; }
        Handle& operator=(Handle&& o) noexcept {
            if (this != &o) { reset(); h_ = o.h_; o.h_ = nullptr; }
            return *this;
        }
        Handle(const Handle&) = delete;
        Handle& operator=(const Handle&) = delete;
        ~Handle() { reset(); }
        void reset() noexcept { if (h_) { CloseHandle(h_); h_ = nullptr; } }
        HANDLE get() const noexcept { return h_; }
        explicit operator bool() const noexcept { return h_ != nullptr; }
    private:
        HANDLE h_ = nullptr;
    };

    static constexpr UINT killedCode = 0xC000013Au; // STATUS_CONTROL_C_EXIT, as for a cancelled console tool

    static std::string utf8(const std::wstring& w);
    static std::wstring quote(const std::wstring& arg);
    [[noreturn]] void fail(const char* what, DWORD error);
    [[noreturn]] void expire();
    void kill() noexcept;
    void finish();
    DWORD remaining() const;

    // Declaration order matters: the job is closed last, after process and pipe.
    Handle job_;
    Handle process_;
    Handle input_; // parent's overlapped write end of the stdin pipe
    std::string name_;
    ULONGLONG deadline_ = 0;
    unsigned long long timeoutMs_ = 0;
    bool pipeInput_ = false;
    bool sent_ = false;
    bool exited_ = false;
    int code_ = 0;
};

inline std::string Child::utf8(const std::wstring& w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return "?";
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

// Always quoted; backslashes are doubled only where they precede a quote.
inline std::wstring Child::quote(const std::wstring& arg) {
    std::wstring q = L"\"";
    size_t slashes = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') { ++slashes; continue; }
        if (c == L'"') slashes = slashes * 2 + 1;
        q.append(slashes, L'\\');
        slashes = 0;
        q += c;
    }
    q.append(slashes * 2, L'\\');
    q += L'"';
    return q;
}

inline void Child::fail(const char* what, DWORD error) {
    kill();
    throw std::runtime_error("vbuild child " + name_ + ": " + what + " failed (win32 error " + std::to_string(error) + ")");
}

inline void Child::expire() {
    kill();
    throw std::runtime_error("vbuild child " + name_ + ": timed out after " + std::to_string(timeoutMs_) + " ms, killed");
}

inline void Child::kill() noexcept {
    input_.reset();
    if (job_) TerminateJobObject(job_.get(), killedCode);
    if (process_) WaitForSingleObject(process_.get(), 10000);
}

inline DWORD Child::remaining() const {
    const ULONGLONG now = GetTickCount64();
    if (now >= deadline_) return 0;
    return static_cast<DWORD>(std::min<ULONGLONG>(deadline_ - now, INFINITE - 1));
}

inline Child::Child(const std::vector<std::wstring>& args, const std::filesystem::path& cwd, bool pipeInput,
                    std::chrono::milliseconds timeout)
    : pipeInput_(pipeInput) {
    if (args.empty() || args[0].empty()) throw std::runtime_error("vbuild child: empty command");
    name_ = utf8(std::filesystem::path(args[0]).filename().wstring());
    if (!std::filesystem::path(args[0]).is_absolute())
        throw std::runtime_error("vbuild child " + name_ + ": executable path is not absolute");
    if (timeout.count() <= 0) throw std::runtime_error("vbuild child " + name_ + ": timeout must be positive");
    std::error_code ec;
    if (!std::filesystem::is_directory(cwd, ec))
        throw std::runtime_error("vbuild child " + name_ + ": working directory does not exist: " + utf8(cwd.wstring()));

    std::wstring line;
    for (const std::wstring& a : args) {
        if (a.find(L'\0') != std::wstring::npos)
            throw std::runtime_error("vbuild child " + name_ + ": argument contains NUL");
        if (!line.empty()) line += L' ';
        line += quote(a);
    }
    if (line.size() >= 32767) throw std::runtime_error("vbuild child " + name_ + ": command line too long");

    // Job first: everything the child starts lives and dies with this (non-inheritable) handle.
    job_ = Handle(CreateJobObjectW(nullptr, nullptr));
    if (!job_) fail("CreateJobObject", GetLastError());
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits = {};
    limits.BasicLimitInformation.LimitFlags =
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION;
    if (!SetInformationJobObject(job_.get(), JobObjectExtendedLimitInformation, &limits, sizeof(limits)))
        fail("SetInformationJobObject", GetLastError());

    // Child-side handles are created non-inheritable and made inheritable only for
    // CreateProcess; the handle list keeps them out of any other child.
    const std::filesystem::path consolePath = cwd / L"console.txt";
    Handle console(CreateFileW(consolePath.c_str(), GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                               CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (!console) fail("create console.txt", GetLastError());

    Handle stdinChild;
    if (pipeInput) {
        static std::atomic<unsigned long long> serial{0};
        const std::wstring pipeName = L"\\\\.\\pipe\\vbuild-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
                                      std::to_wstring(++serial) + L"-" + std::to_wstring(GetTickCount64());
        // Server (read) end goes to the child, synchronous, like CreatePipe's read end.
        stdinChild = Handle(CreateNamedPipeW(pipeName.c_str(), PIPE_ACCESS_INBOUND | FILE_FLAG_FIRST_PIPE_INSTANCE,
                                             PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                                             1, 0, 64 * 1024, 0, nullptr));
        if (!stdinChild) fail("CreateNamedPipe", GetLastError());
        // Client (write) end stays here, overlapped so send() can give up.
        input_ = Handle(CreateFileW(pipeName.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                                    FILE_FLAG_OVERLAPPED, nullptr));
        if (!input_) fail("open stdin pipe", GetLastError());
    } else {
        stdinChild = Handle(CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                        OPEN_EXISTING, 0, nullptr));
        if (!stdinChild) fail("open NUL", GetLastError());
    }

    HANDLE inherit[2] = {stdinChild.get(), console.get()};
    SIZE_T attrBytes = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &attrBytes);
    if (!attrBytes) fail("InitializeProcThreadAttributeList", GetLastError());
    std::vector<unsigned char> attrStorage(attrBytes);
    auto attrs = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attrStorage.data());
    if (!InitializeProcThreadAttributeList(attrs, 1, 0, &attrBytes))
        fail("InitializeProcThreadAttributeList", GetLastError());
    struct AttrGuard {
        LPPROC_THREAD_ATTRIBUTE_LIST list;
        ~AttrGuard() { DeleteProcThreadAttributeList(list); }
    } attrGuard{attrs};
    if (!UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit, sizeof(inherit), nullptr, nullptr))
        fail("UpdateProcThreadAttribute", GetLastError());

    STARTUPINFOEXW si = {};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = stdinChild.get();
    si.StartupInfo.hStdOutput = console.get();
    si.StartupInfo.hStdError = console.get();
    si.lpAttributeList = attrs;

    for (HANDLE h : inherit)
        if (!SetHandleInformation(h, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT))
            fail("SetHandleInformation", GetLastError());

    PROCESS_INFORMATION pi = {};
    const std::wstring dir = cwd.wstring();
    const BOOL created = CreateProcessW(args[0].c_str(), line.data(), nullptr, nullptr, TRUE,
                                        CREATE_SUSPENDED | CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT,
                                        nullptr, dir.c_str(), &si.StartupInfo, &pi);
    const DWORD createError = GetLastError();
    // The parent never uses the child-side ends; closing them now also gives the
    // child EOF / broken-pipe semantics that depend only on the child.
    stdinChild.reset();
    console.reset();
    if (!created) fail("CreateProcess", createError);
    process_ = Handle(pi.hProcess);
    Handle thread(pi.hThread);

    // Still suspended, so it cannot have started anything outside the job yet.
    if (!AssignProcessToJobObject(job_.get(), process_.get())) {
        const DWORD err = GetLastError();
        TerminateProcess(process_.get(), killedCode);
        fail("AssignProcessToJobObject", err);
    }
    timeoutMs_ = static_cast<unsigned long long>(timeout.count());
    deadline_ = GetTickCount64() + timeoutMs_;
    if (ResumeThread(thread.get()) == static_cast<DWORD>(-1)) fail("ResumeThread", GetLastError());
}

inline Child::~Child() {
    if (!exited_) kill();
    input_.reset();
    process_.reset();
    job_.reset(); // kill-on-close covers anything still alive
}

// Main process has exited: record its code, then make sure nothing it left in the
// job keeps running or keeps console.txt open.
inline void Child::finish() {
    DWORD code = 0;
    if (!GetExitCodeProcess(process_.get(), &code)) fail("GetExitCodeProcess", GetLastError());
    input_.reset();
    JOBOBJECT_BASIC_ACCOUNTING_INFORMATION acct = {};
    if (!QueryInformationJobObject(job_.get(), JobObjectBasicAccountingInformation, &acct, sizeof(acct), nullptr))
        fail("QueryInformationJobObject", GetLastError());
    if (acct.ActiveProcesses) {
        TerminateJobObject(job_.get(), killedCode);
        const ULONGLONG until = GetTickCount64() + 10000;
        for (;;) {
            if (!QueryInformationJobObject(job_.get(), JobObjectBasicAccountingInformation, &acct, sizeof(acct), nullptr))
                fail("QueryInformationJobObject", GetLastError());
            if (!acct.ActiveProcesses) break;
            if (GetTickCount64() >= until)
                throw std::runtime_error("vbuild child " + name_ + ": leftover processes did not terminate");
            Sleep(10);
        }
    }
    code_ = static_cast<int>(code);
    exited_ = true;
}

inline bool Child::done() {
    if (exited_) return true;
    const DWORD rc = WaitForSingleObject(process_.get(), 0);
    if (rc == WAIT_OBJECT_0) {
        finish();
        return true;
    }
    if (rc != WAIT_TIMEOUT) fail("WaitForSingleObject", GetLastError());
    if (GetTickCount64() >= deadline_) expire();
    return false;
}

inline void Child::send(const std::string& bytes) {
    if (!pipeInput_) throw std::runtime_error("vbuild child " + name_ + ": send() without pipeInput");
    if (sent_) throw std::runtime_error("vbuild child " + name_ + ": send() called twice");
    sent_ = true;
    if (!input_) return; // child already exited (or wait() closed stdin)

    Handle event(CreateEventW(nullptr, TRUE, FALSE, nullptr));
    if (!event) fail("CreateEvent", GetLastError());
    size_t offset = 0;
    while (offset < bytes.size()) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(bytes.size() - offset, 64 * 1024));
        OVERLAPPED ov = {};
        ov.hEvent = event.get();
        DWORD written = 0;
        if (!WriteFile(input_.get(), bytes.data() + offset, chunk, nullptr, &ov)) {
            const DWORD err = GetLastError();
            if (err == ERROR_BROKEN_PIPE || err == ERROR_NO_DATA || err == ERROR_PIPE_NOT_CONNECTED) { input_.reset(); return; }
            if (err != ERROR_IO_PENDING) fail("WriteFile", err);
            HANDLE waits[2] = {event.get(), process_.get()};
            const DWORD rc = WaitForMultipleObjects(2, waits, FALSE, remaining());
            if (rc != WAIT_OBJECT_0) {
                const DWORD waitError = GetLastError();
                CancelIoEx(input_.get(), &ov);
                GetOverlappedResult(input_.get(), &ov, &written, TRUE); // the buffer must outlive the I/O
                if (rc == WAIT_OBJECT_0 + 1) { input_.reset(); return; } // child exited without reading
                if (rc == WAIT_TIMEOUT) expire();
                fail("WaitForMultipleObjects", waitError);
            }
        }
        if (!GetOverlappedResult(input_.get(), &ov, &written, FALSE)) {
            const DWORD err = GetLastError();
            if (err == ERROR_BROKEN_PIPE || err == ERROR_NO_DATA || err == ERROR_PIPE_NOT_CONNECTED) { input_.reset(); return; }
            fail("WriteFile", err);
        }
        offset += written;
    }
    input_.reset(); // EOF for the child once it has drained the pipe
}

inline int Child::wait() {
    input_.reset();
    while (!done()) {
        const DWORD rc = WaitForSingleObject(process_.get(), remaining());
        if (rc != WAIT_OBJECT_0 && rc != WAIT_TIMEOUT) fail("WaitForSingleObject", GetLastError());
    }
    return code_;
}
