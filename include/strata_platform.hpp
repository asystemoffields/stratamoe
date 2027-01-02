#pragma once
// StrataMoE Cross-Platform Portability Layer
// Supports:
//   - OS:  Linux (io_uring + O_DIRECT + mmap/madvise + /proc/meminfo)
//          Windows (Win32 IOCP + FILE_FLAG_NO_BUFFERING + VirtualAlloc/MEM_RESET + GlobalMemoryStatusEx)
//          macOS (F_NOCACHE + pread pool + mmap/MADV_FREE + host_statistics64)
//   - CPU: x86_64 AVX2/FMA/F16C, ARM64 NEON (Apple Silicon / Snapdragon / Pi 5),
//          and portable scalar/SSE2 fallback (older non-AVX2 x86_64 & generic CPUs)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// ============================================================================
// Compiler & SIMD Architecture Detection
// ============================================================================
#if defined(_MSC_VER)
#  define STRATA_RESTRICT __restrict
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#else
#  define STRATA_RESTRICT __restrict__
#endif

#if !defined(STRATAMOE_FORCE_SCALAR) && defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER)) && (defined(__F16C__) || defined(_MSC_VER))
#  define STRATAMOE_USE_AVX2 1
#  include <immintrin.h>
#elif !defined(STRATAMOE_FORCE_SCALAR) && (defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64))
#  define STRATAMOE_USE_NEON 1
#  include <arm_neon.h>
#else
#  define STRATAMOE_USE_SCALAR 1
#endif

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <malloc.h>
#elif defined(__APPLE__)
#  include <fcntl.h>
#  include <mach/mach.h>
#  include <mach/vm_statistics.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <sys/sysctl.h>
#  include <unistd.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace stratamoe {

// ============================================================================
// IEEE-754 FP16 <-> FP32 Conversion (Hardware F16C / NEON / Exact Software)
// ============================================================================
inline uint16_t f32_to_f16(float x) {
#if defined(STRATAMOE_USE_AVX2) && defined(_MSC_VER)
    return (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(x), _MM_FROUND_TO_NEAREST_INT), 0);
#elif defined(STRATAMOE_USE_AVX2)
    return (uint16_t)_cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT);
#else
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        // Inf / NaN
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u | (mant >> 13) : 0u));
    }
    int32_t new_exp = (int32_t)exp - 127 + 15;
    if (new_exp >= 31) {
        return (uint16_t)(sign | 0x7C00u); // Overflow -> Inf
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return (uint16_t)sign; // Underflow -> 0
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t half_m = mant >> shift;
        uint32_t rem    = mant & ((1u << shift) - 1u);
        uint32_t half   = 1u << (shift - 1u);
        if (rem > half || (rem == half && (half_m & 1u))) half_m++;
        return (uint16_t)(sign | half_m);
    }
    uint32_t half_m = mant >> 13;
    uint32_t rem    = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
        half_m++;
        if (half_m == 0x400u) {
            half_m = 0;
            new_exp++;
            if (new_exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | half_m);
#endif
}

inline float f16_to_f32(uint16_t h) {
#if defined(STRATAMOE_USE_AVX2) && defined(_MSC_VER)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h)));
#elif defined(STRATAMOE_USE_AVX2)
    return _cvtsh_ss(h);
#elif defined(STRATAMOE_USE_NEON) && defined(__ARM_FP16_FORMAT_IEEE) && !defined(_MSC_VER)
    __fp16 fp;
    memcpy(&fp, &h, sizeof(fp));
    return (float)fp;
#else
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal -> normalize
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

// ============================================================================
// Portable Virtual Memory Arena & Physical Page Release (Elastic Governor)
// ============================================================================
inline void* strata_vm_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
#if defined(_WIN32)
    return VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return (p == MAP_FAILED) ? nullptr : p;
#endif
}

inline void strata_vm_free(void* ptr, size_t bytes) {
    if (!ptr) return;
#if defined(_WIN32)
    (void)bytes;
    VirtualFree(ptr, 0, MEM_RELEASE);
#else
    munmap(ptr, bytes);
#endif
}

inline void strata_vm_release_pages(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return;
#if defined(_WIN32)
    // MEM_RESET + DiscardVirtualMemory (Win 8.1+) mark committed pages cleanly discardable
    // without unmapping virtual addresses or requiring a separate reclaim call on reuse.
    VirtualAlloc(ptr, bytes, MEM_RESET, PAGE_READWRITE);
    using DiscardVirtualMemoryFn = DWORD (WINAPI *)(PVOID, SIZE_T);
    static const DiscardVirtualMemoryFn pDiscard = []() -> DiscardVirtualMemoryFn {
        HMODULE hK32 = GetModuleHandleA("kernel32.dll");
        if (!hK32) return nullptr;
        FARPROC proc = GetProcAddress(hK32, "DiscardVirtualMemory");
        if (!proc) return nullptr;
        DiscardVirtualMemoryFn fn = nullptr;
        static_assert(sizeof(fn) == sizeof(proc), "FARPROC size mismatch");
        memcpy(&fn, &proc, sizeof(fn));
        return fn;
    }();
    if (pDiscard) {
        (void)pDiscard(ptr, bytes);
    }
#elif defined(__APPLE__)
#  if defined(MADV_FREE_REUSABLE)
    madvise(ptr, bytes, MADV_FREE_REUSABLE);
#  else
    madvise(ptr, bytes, MADV_FREE);
#  endif
#else
    madvise(ptr, bytes, MADV_DONTNEED);
#endif
}

inline void* strata_aligned_alloc(size_t align, size_t bytes) {
    if (bytes == 0) bytes = align;
#if defined(_WIN32)
    return _aligned_malloc(bytes, align);
#else
    void* p = nullptr;
    if (posix_memalign(&p, align, bytes) != 0) return nullptr;
    return p;
#endif
}

inline void strata_aligned_free(void* ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

// ============================================================================
// Portable Host Memory Telemetry (Linux / macOS / Windows)
// ============================================================================
struct HostMemStatus {
    uint64_t mem_total_mib = 0;
    uint64_t mem_avail_mib = 0;
    uint64_t cached_mib    = 0;
    uint64_t swap_used_mib = 0;
};

inline HostMemStatus query_host_memory() {
    HostMemStatus st;
#if defined(_WIN32)
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        st.mem_total_mib = ms.ullTotalPhys / (1024ULL * 1024ULL);
        st.mem_avail_mib = ms.ullAvailPhys / (1024ULL * 1024ULL);
        uint64_t phys_used = (ms.ullTotalPhys > ms.ullAvailPhys) ? (ms.ullTotalPhys - ms.ullAvailPhys) : 0;
        uint64_t commit_used = (ms.ullTotalPageFile > ms.ullAvailPageFile) ? (ms.ullTotalPageFile - ms.ullAvailPageFile) : 0;
        st.swap_used_mib = (commit_used > phys_used) ? ((commit_used - phys_used) / (1024ULL * 1024ULL)) : 0;
    }
#elif defined(__APPLE__)
    uint64_t total_bytes = 0;
    size_t sz = sizeof(total_bytes);
    if (sysctlbyname("hw.memsize", &total_bytes, &sz, nullptr, 0) == 0) {
        st.mem_total_mib = total_bytes / (1024ULL * 1024ULL);
    }
    vm_size_t page_sz = 0;
    host_page_size(mach_host_self(), &page_sz);
    vm_statistics64_data_t vmstat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vmstat, &count) == KERN_SUCCESS) {
        uint64_t avail_pages = (uint64_t)vmstat.free_count +
                               (uint64_t)vmstat.inactive_count +
                               (uint64_t)vmstat.purgeable_count;
        st.mem_avail_mib = (avail_pages * (uint64_t)page_sz) / (1024ULL * 1024ULL);
        st.cached_mib    = ((uint64_t)vmstat.external_page_count * (uint64_t)page_sz) / (1024ULL * 1024ULL);
    }
    struct xsw_usage xsw{};
    size_t xsw_sz = sizeof(xsw);
    if (sysctlbyname("vm.swapusage", &xsw, &xsw_sz, nullptr, 0) == 0) {
        st.swap_used_mib = xsw.xsu_used / (1024ULL * 1024ULL);
    }
#else
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return st;
    char key[64];
    long val = 0;
    long swap_tot = 0, swap_free = 0;
    while (fscanf(f, "%63s %ld kB\n", key, &val) == 2) {
        if (strcmp(key, "MemTotal:") == 0)          st.mem_total_mib = (uint64_t)val / 1024;
        else if (strcmp(key, "MemAvailable:") == 0) st.mem_avail_mib = (uint64_t)val / 1024;
        else if (strcmp(key, "Cached:") == 0)       st.cached_mib    = (uint64_t)val / 1024;
        else if (strcmp(key, "SwapTotal:") == 0)    swap_tot = val;
        else if (strcmp(key, "SwapFree:") == 0)     swap_free = val;
    }
    fclose(f);
    st.swap_used_mib = (uint64_t)std::max<long>(0, swap_tot - swap_free) / 1024;
#endif
    return st;
}

inline const char* strata_simd_backend_name() {
#if defined(STRATAMOE_USE_AVX2)
    return "AVX2+FMA+F16C";
#elif defined(STRATAMOE_USE_NEON)
#  if defined(__ARM_FEATURE_DOTPROD)
    return "ARM64-NEON+DOTPROD";
#  else
    return "ARM64-NEON";
#  endif
#else
    return "Portable-Scalar";
#endif
}

// ============================================================================
// Portable 64-bit File Handle Helpers (for stmoe_pack & tests across >4 GB files)
// ============================================================================
#if defined(_WIN32)
using StrataFile = HANDLE;
static inline StrataFile strata_invalid_file() { return INVALID_HANDLE_VALUE; }
static inline bool strata_file_valid(StrataFile f) { return f != INVALID_HANDLE_VALUE && f != nullptr; }

inline StrataFile strata_open_ro(const char* path) {
    return CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
}
inline StrataFile strata_open_rw_trunc(const char* path) {
    return CreateFileA(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                       CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}
inline void strata_close_file(StrataFile f) {
    if (strata_file_valid(f)) CloseHandle(f);
}
inline bool strata_file_size(StrataFile f, uint64_t& out_size) {
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(f, &li)) return false;
    out_size = (uint64_t)li.QuadPart;
    return true;
}
inline bool strata_pread_all(StrataFile f, void* buf, size_t len, uint64_t off) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < len) {
        DWORD chunk = (DWORD)std::min<size_t>(len - done, 64ULL * 1024 * 1024);
        OVERLAPPED ov{};
        uint64_t cur = off + done;
        ov.Offset     = (DWORD)(cur & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD)(cur >> 32);
        DWORD got = 0;
        if (!ReadFile(f, p + done, chunk, &got, &ov) || got == 0) return false;
        done += (size_t)got;
    }
    return true;
}
inline bool strata_pwrite_all(StrataFile f, const void* buf, size_t len, uint64_t off) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < len) {
        DWORD chunk = (DWORD)std::min<size_t>(len - done, 64ULL * 1024 * 1024);
        OVERLAPPED ov{};
        uint64_t cur = off + done;
        ov.Offset     = (DWORD)(cur & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD)(cur >> 32);
        DWORD put = 0;
        if (!WriteFile(f, p + done, chunk, &put, &ov) || put == 0) return false;
        done += (size_t)put;
    }
    return true;
}
inline bool strata_write_all(StrataFile f, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < len) {
        DWORD chunk = (DWORD)std::min<size_t>(len - done, 64ULL * 1024 * 1024);
        DWORD put = 0;
        if (!WriteFile(f, p + done, chunk, &put, nullptr) || put == 0) return false;
        done += (size_t)put;
    }
    return true;
}
inline bool strata_ftruncate(StrataFile f, uint64_t size) {
    LARGE_INTEGER li{};
    li.QuadPart = (LONGLONG)size;
    if (!SetFilePointerEx(f, li, nullptr, FILE_BEGIN)) return false;
    return SetEndOfFile(f) != 0;
}
inline void strata_flush_file(StrataFile f) {
    if (strata_file_valid(f)) FlushFileBuffers(f);
}
inline void strata_drop_page_cache(StrataFile) {}
#else
using StrataFile = int;
static inline StrataFile strata_invalid_file() { return -1; }
static inline bool strata_file_valid(StrataFile f) { return f >= 0; }

inline StrataFile strata_open_ro(const char* path) {
    return ::open(path, O_RDONLY);
}
inline StrataFile strata_open_rw_trunc(const char* path) {
    return ::open(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
}
inline void strata_close_file(StrataFile f) {
    if (f >= 0) ::close(f);
}
inline bool strata_file_size(StrataFile f, uint64_t& out_size) {
    struct stat st{};
    if (fstat(f, &st) != 0) return false;
    out_size = (uint64_t)st.st_size;
    return true;
}
inline bool strata_pread_all(StrataFile f, void* buf, size_t len, uint64_t off) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    while (done < len) {
        size_t chunk = std::min<size_t>(len - done, 64ULL * 1024 * 1024);
        ssize_t r = ::pread(f, p + done, chunk, (off_t)(off + done));
        if (r <= 0) return false;
        done += (size_t)r;
    }
    return true;
}
inline bool strata_pwrite_all(StrataFile f, const void* buf, size_t len, uint64_t off) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < len) {
        size_t chunk = std::min<size_t>(len - done, 64ULL * 1024 * 1024);
        ssize_t r = ::pwrite(f, p + done, chunk, (off_t)(off + done));
        if (r <= 0) return false;
        done += (size_t)r;
    }
    return true;
}
inline bool strata_write_all(StrataFile f, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    while (done < len) {
        size_t chunk = std::min<size_t>(len - done, 64ULL * 1024 * 1024);
        ssize_t r = ::write(f, p + done, chunk);
        if (r <= 0) return false;
        done += (size_t)r;
    }
    return true;
}
inline bool strata_ftruncate(StrataFile f, uint64_t size) {
    return ::ftruncate(f, (off_t)size) == 0;
}
inline void strata_flush_file(StrataFile f) {
    if (f >= 0) {
#if defined(__linux__)
        fdatasync(f);
#else
        fsync(f);
#endif
    }
}
inline void strata_drop_page_cache(StrataFile f) {
#if defined(__linux__)
    if (f >= 0) posix_fadvise(f, 0, 0, POSIX_FADV_DONTNEED);
#elif defined(__APPLE__)
    if (f >= 0) fcntl(f, F_NOCACHE, 1);
#else
    (void)f;
#endif
}
#endif

} // namespace stratamoe
