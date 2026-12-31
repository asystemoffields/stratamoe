#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <immintrin.h>
#include <random>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

using Clock = std::chrono::steady_clock;
static double sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

static long get_mem_kb(const char* field) {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char k[64]; long v = 0;
    while (fscanf(f, "%63s %ld kB\n", k, &v) == 2) {
        if (strcmp(k, field) == 0) { fclose(f); return v; }
    }
    fclose(f);
    return 0;
}

int main() {
    const char* path = "/data/.stratamoe_bench_tmp/nvme_test.bin";
    const uint64_t FILE_SZ = 2ULL * 1024 * 1024 * 1024;
    const uint32_t EXP_SZ = 3346432; // 3.19 MiB

    // 1. Sequential O_DIRECT peak bandwidth (4 MiB & 16 MiB)
    int fd = open(path, O_RDONLY | O_DIRECT);
    for (size_t bsz : {1048576UL, 4194304UL, 16777216UL}) {
        void* buf = nullptr;
        if (posix_memalign(&buf, 4096, bsz) != 0) return 1;
        auto t0 = Clock::now();
        uint64_t total = 0;
        for (uint64_t off = 0; off < FILE_SZ; off += bsz) {
            ssize_t r = pread(fd, buf, bsz, off);
            if (r > 0) total += r;
        }
        double dt = sec(t0);
        printf("Seq O_DIRECT %2zu MiB: %7.1f MB/s (%.2f GB/s)\n", bsz/1048576, (total/1e6)/dt, (total/1e9)/dt);
        free(buf);
    }
    // Also test 2-thread and 4-thread parallel O_DIRECT pread on 3.19 MiB random reads
    for (int nt : {1, 2, 4}) {
        std::vector<void*> bufs(nt);
        for (int i = 0; i < nt; ++i) if (posix_memalign(&bufs[i], 4096, EXP_SZ) != 0) return 1;
        uint64_t nslots = FILE_SZ / EXP_SZ;
        int ops_per_t = 240 / nt;
        auto t0 = Clock::now();
        std::vector<std::thread> ts;
        for (int t = 0; t < nt; ++t) {
            ts.emplace_back([&, t]() {
                std::mt19937_64 rng(100 + t);
                for (int i = 0; i < ops_per_t; ++i) {
                    uint64_t off = (rng() % nslots) * EXP_SZ;
                    ssize_t r = pread(fd, bufs[t], EXP_SZ, off);
                    (void)r;
                }
            });
        }
        for (auto& th : ts) th.join();
        double dt = sec(t0);
        double bytes = (double)(ops_per_t * nt) * EXP_SZ;
        printf("Rand O_DIRECT 3.19 MiB (%d threads): %7.1f MB/s (%.2f GB/s) | %.3f ms/exp\n",
               nt, (bytes/1e6)/dt, (bytes/1e9)/dt, (dt*1000.0)/(ops_per_t*nt));
        for (void* p : bufs) free(p);
    }
    close(fd);

    // 2. Fair mmap tests (cold file via POSIX_FADV_DONTNEED before each test)
    auto test_mmap = [&](const char* name, int advice, bool sequential_touch, bool willneed) {
        int mfd = open(path, O_RDONLY);
        posix_fadvise(mfd, 0, 0, POSIX_FADV_DONTNEED);
        void* mp = mmap(nullptr, FILE_SZ, PROT_READ, MAP_PRIVATE, mfd, 0);
        madvise(mp, FILE_SZ, advice);
        long c0 = get_mem_kb("Cached:");
        long a0 = get_mem_kb("MemAvailable:");
        std::mt19937_64 rng(999);
        uint64_t nslots = FILE_SZ / EXP_SZ;
        const int N = 240; // ~766 MiB = 1 full Gemma 4 token worst case
        std::vector<uint64_t> offs(N);
        for (int i = 0; i < N; ++i) offs[i] = (rng() % nslots) * EXP_SZ;

        auto t0 = Clock::now();
        volatile uint64_t sum = 0;
        for (int i = 0; i < N; ++i) {
            if (willneed) madvise((char*)mp + offs[i], EXP_SZ, MADV_WILLNEED);
            const uint64_t* p = (const uint64_t*)((const char*)mp + offs[i]);
            if (sequential_touch) {
                for (size_t k = 0; k < EXP_SZ / 8; k += 8) sum += p[k];
            } else {
                for (size_t k = 0; k < EXP_SZ / 8; k += 512) sum += p[k];
            }
        }
        double dt = sec(t0);
        long c1 = get_mem_kb("Cached:");
        long a1 = get_mem_kb("MemAvailable:");
        double mb = (double)N * EXP_SZ / 1e6;
        printf("mmap %-26s: %7.1f MB/s | %.2f ms/exp | Cached %+ld MiB, MemAvail %+ld MiB\n",
               name, mb / dt, (dt * 1000.0) / N, (c1 - c0)/1024, (a1 - a0)/1024);
        madvise(mp, FILE_SZ, MADV_DONTNEED);
        munmap(mp, FILE_SZ);
        posix_fadvise(mfd, 0, 0, POSIX_FADV_DONTNEED);
        close(mfd);
        (void)sum;
    };

    test_mmap("MADV_NORMAL (default)", MADV_NORMAL, true, false);
    test_mmap("MADV_RANDOM (stride 4K)", MADV_RANDOM, false, false);
    test_mmap("MADV_WILLNEED per exp", MADV_NORMAL, true, true);
    return 0;
}
