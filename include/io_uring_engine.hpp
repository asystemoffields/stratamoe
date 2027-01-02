#pragma once
// StrataMoE Cross-Platform Zero-Bloat Async Direct Storage Engine
// Backends (zero external dependencies):
//  1. Linux   : Native kernel io_uring + O_DIRECT (auto-falls back to O_DIRECT pread worker pool
//               when io_uring is unavailable/blocked in Docker/WSL/old kernels, and to buffered
//               pread + posix_fadvise(DONTNEED) if filesystem rejects O_DIRECT).
//  2. Windows : Native Win32 IOCP + FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED async ReadFile
//               (0 MiB Windows File Cache bloat, full NVMe queue depth on Win 10/11 x64 & ARM64).
//  3. macOS   : fcntl(F_NOCACHE, 1) + concurrent pread worker pool (0 MiB UBC bloat on Apple Silicon/Intel).
//
// Features:
//  - Automatic LBA Elevator Sorting (ascending file offset order for DRAM-less SSD FTL locality)
//  - Multi-plane scatter-gather reads (1..3 contiguous 4 KiB-aligned planes per expert)

#include "strata_platform.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#  include <sys/uio.h>
#endif

#if defined(__linux__) && !defined(STRATAMOE_FORCE_PREAD_IO)
#  include <linux/io_uring.h>
#  include <sys/syscall.h>
#  define STRATAMOE_HAS_IO_URING 1
#else
#  define STRATAMOE_HAS_IO_URING 0
#endif

namespace stratamoe {

struct IoRequest {
    uint64_t file_offset;
    uint32_t length;
    void*    dst_buf;     // Must be 4 KiB aligned (used when iov_cnt <= 1)
    uint64_t tag;         // Caller-supplied completion tag
    uint8_t  iov_cnt = 0; // 0 or 1 -> single read; 2..3 -> scatter-gather contiguous planes
    void*    iov_bufs[3] = {nullptr, nullptr, nullptr};
    uint32_t iov_lens[3] = {0, 0, 0};
};

struct IoCompletion {
    uint64_t tag;
    int32_t  result;      // Bytes read or negative error code
};

// ============================================================================
// Windows Implementation: Win32 IOCP + FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED
// ============================================================================
#if defined(_WIN32)

class DirectIoEngine {
public:
    DirectIoEngine() = default;
    ~DirectIoEngine() { close_all(); }

    DirectIoEngine(const DirectIoEngine&) = delete;
    DirectIoEngine& operator=(const DirectIoEngine&) = delete;

    bool open_file(const char* path, uint32_t ring_depth = 128) {
        close_all();
        DWORD flags = FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS;
        hfile_ = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                             OPEN_EXISTING, flags, nullptr);
        unbuffered_ = true;
        if (hfile_ == INVALID_HANDLE_VALUE) {
            // Fallback for virtual/network filesystems that disallow FILE_FLAG_NO_BUFFERING
            unbuffered_ = false;
            hfile_ = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                 OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
            if (hfile_ == INVALID_HANDLE_VALUE) {
                fprintf(stderr, "DirectIoEngine(Win32): CreateFileA('%s') failed (err=%lu)\n",
                        path, (unsigned long)GetLastError());
                return false;
            }
            fprintf(stderr, "[StrataMoE] Note: FILE_FLAG_NO_BUFFERING unavailable on '%s'; using overlapped buffered I/O\n", path);
        }

        // Dedicated synchronous handle for read_sync (avoids mixing sync/overlapped semantics)
        hsync_ = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                             OPEN_EXISTING, unbuffered_ ? FILE_FLAG_NO_BUFFERING : FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hsync_ == INVALID_HANDLE_VALUE) {
            hsync_ = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        }

        iocp_ = CreateIoCompletionPort(hfile_, nullptr, 0, 1);
        if (!iocp_) {
            fprintf(stderr, "DirectIoEngine(Win32): CreateIoCompletionPort failed (err=%lu)\n",
                    (unsigned long)GetLastError());
            close_all();
            return false;
        }

        cap_ = std::max<uint32_t>(ring_depth, 64);
        reqs_.resize(cap_);
        segs_.resize((size_t)cap_ * 3);
        free_reqs_.clear();
        free_reqs_.reserve(cap_);
        for (uint32_t i = 0; i < cap_; ++i) {
            free_reqs_.push_back(cap_ - 1 - i);
        }
        return true;
    }

    void close_all() {
        if (hfile_ != INVALID_HANDLE_VALUE) {
            CancelIoEx(hfile_, nullptr);
            CloseHandle(hfile_);
            hfile_ = INVALID_HANDLE_VALUE;
        }
        if (hsync_ != INVALID_HANDLE_VALUE) {
            CloseHandle(hsync_);
            hsync_ = INVALID_HANDLE_VALUE;
        }
        if (iocp_) {
            CloseHandle(iocp_);
            iocp_ = nullptr;
        }
        reqs_.clear();
        segs_.clear();
        free_reqs_.clear();
        ready_cq_.clear();
        inflight_ = 0;
    }

    const char* backend_name() const { return unbuffered_ ? "Win32-IOCP+NO_BUFFERING" : "Win32-IOCP"; }
    uint32_t inflight() const { return inflight_; }

    bool enqueue_read(const IoRequest& req) {
        if (free_reqs_.empty()) return false;
        uint32_t rid = free_reqs_.back();
        free_reqs_.pop_back();

        auto& st = reqs_[rid];
        st.tag       = req.tag;
        st.total_got = 0;
        st.err       = 0;

        uint8_t nseg = (req.iov_cnt >= 2 && req.iov_cnt <= 3) ? req.iov_cnt : 1;
        st.remaining = nseg;

        uint64_t off = req.file_offset;
        for (uint8_t k = 0; k < nseg; ++k) {
            void*    buf = (req.iov_cnt < 2) ? req.dst_buf : req.iov_bufs[k];
            uint32_t len = (req.iov_cnt < 2) ? req.length  : req.iov_lens[k];

            auto& seg = segs_[(size_t)rid * 3 + k];
            memset(&seg.ov, 0, sizeof(seg.ov));
            seg.ov.Offset     = (DWORD)(off & 0xFFFFFFFFULL);
            seg.ov.OffsetHigh = (DWORD)(off >> 32);
            seg.req_id        = rid;
            seg.expected_len  = len;
            off += len;

            BOOL ok = ReadFile(hfile_, buf, len, nullptr, &seg.ov);
            if (!ok) {
                DWORD gle = GetLastError();
                if (gle != ERROR_IO_PENDING) {
                    st.err = -(int32_t)gle;
                    st.remaining--;
                }
            }
            // Note: when ok == TRUE on an IOCP-bound handle (without FILE_SKIP_COMPLETION_PORT_ON_SUCCESS),
            // Windows still posts the completion packet to iocp_ automatically.
        }

        inflight_++;
        if (st.remaining == 0) {
            ready_cq_.push_back({st.tag, st.err ? st.err : st.total_got});
            free_reqs_.push_back(rid);
            if (inflight_ > 0) inflight_--;
        }
        return true;
    }

    void enqueue_batch_sorted(std::vector<IoRequest>& reqs) {
        std::sort(reqs.begin(), reqs.end(),
                  [](const IoRequest& a, const IoRequest& b) { return a.file_offset < b.file_offset; });
        for (const auto& r : reqs) {
            while (!enqueue_read(r)) {
                poll_iocp(true);
            }
        }
    }

    int submit(uint32_t min_complete = 0) {
        // Win32 ReadFile submits immediately on enqueue_read; only wait if min_complete > 0
        uint32_t start_ready = (uint32_t)ready_cq_.size();
        while ((uint32_t)ready_cq_.size() - start_ready < min_complete && inflight_ > 0) {
            if (!poll_iocp(true)) break;
        }
        return 0;
    }

    int reap(std::vector<IoCompletion>& out) {
        while (poll_iocp(false)) {}
        int count = (int)ready_cq_.size();
        for (const auto& c : ready_cq_) {
            out.push_back(c);
            if (c.result > 0) total_bytes_read_ += (uint64_t)c.result;
            total_ops_++;
        }
        ready_cq_.clear();
        return count;
    }

    int wait_and_reap(uint32_t min_c, std::vector<IoCompletion>& out) {
        while (ready_cq_.size() < min_c && inflight_ > 0) {
            if (!poll_iocp(true)) break;
        }
        return reap(out);
    }

    bool read_sync(uint64_t offset, void* aligned_buf, size_t nbytes) {
        if (hsync_ == INVALID_HANDLE_VALUE) return false;
        return strata_pread_all(hsync_, aligned_buf, nbytes, offset);
    }

    uint64_t total_bytes_read() const { return total_bytes_read_; }
    uint64_t total_ops() const { return total_ops_; }
    void reset_stats() { total_bytes_read_ = 0; total_ops_ = 0; }

private:
    struct WinReqState {
        uint64_t tag       = 0;
        int32_t  total_got = 0;
        int32_t  err       = 0;
        uint8_t  remaining = 0;
    };
    struct WinSegOp {
        OVERLAPPED ov{};
        uint32_t   req_id       = 0;
        uint32_t   expected_len = 0;
    };

    bool poll_iocp(bool blocking) {
        if (!iocp_ || inflight_ == 0) return false;
        OVERLAPPED_ENTRY entries[64];
        ULONG n_got = 0;
        BOOL ok = GetQueuedCompletionStatusEx(iocp_, entries, 64, &n_got,
                                               blocking ? INFINITE : 0, FALSE);
        if (!ok || n_got == 0) return false;

        for (ULONG i = 0; i < n_got; ++i) {
            auto* seg = reinterpret_cast<WinSegOp*>(entries[i].lpOverlapped);
            if (!seg) continue;
            uint32_t rid = seg->req_id;
            auto& st = reqs_[rid];
            if (entries[i].dwNumberOfBytesTransferred > 0) {
                st.total_got += (int32_t)entries[i].dwNumberOfBytesTransferred;
            } else if (seg->expected_len > 0 && st.err == 0) {
                st.err = -EIO;
            }
            if (st.remaining > 0) st.remaining--;
            if (st.remaining == 0) {
                ready_cq_.push_back({st.tag, st.err ? st.err : st.total_got});
                free_reqs_.push_back(rid);
                if (inflight_ > 0) inflight_--;
            }
        }
        return true;
    }

    HANDLE hfile_ = INVALID_HANDLE_VALUE;
    HANDLE hsync_ = INVALID_HANDLE_VALUE;
    HANDLE iocp_  = nullptr;
    bool   unbuffered_ = true;
    uint32_t cap_ = 0;
    std::vector<WinReqState> reqs_;
    std::vector<WinSegOp>    segs_;
    std::vector<uint32_t>    free_reqs_;
    std::vector<IoCompletion> ready_cq_;
    uint32_t inflight_ = 0;
    uint64_t total_bytes_read_ = 0;
    uint64_t total_ops_ = 0;
};

#else
// ============================================================================
// POSIX Implementation:
//   - Linux: Native io_uring + O_DIRECT, auto-falling back to concurrent pread pool
//   - macOS: fcntl(F_NOCACHE, 1) + concurrent pread worker pool (zero UBC bloat!)
// ============================================================================

class DirectIoEngine {
public:
    DirectIoEngine() = default;
    ~DirectIoEngine() { close_all(); }

    DirectIoEngine(const DirectIoEngine&) = delete;
    DirectIoEngine& operator=(const DirectIoEngine&) = delete;

    bool open_file(const char* path, uint32_t ring_depth = 128) {
        close_all();
        direct_io_ = false;
        use_uring_ = false;
        needs_fadvise_ = false;

#if defined(__linux__)
        fd_ = ::open(path, O_RDONLY | O_DIRECT);
        if (fd_ >= 0) {
            direct_io_ = true;
        } else {
            // Fallback for filesystems without O_DIRECT (tmpfs, WSL 9p, exFAT, etc.)
            fd_ = ::open(path, O_RDONLY);
            if (fd_ < 0) {
                perror("DirectIoEngine: open");
                return false;
            }
            needs_fadvise_ = true;
            fprintf(stderr, "[StrataMoE] Note: O_DIRECT unavailable on '%s'; using fadvise(DONTNEED) fallback\n", path);
        }
#if STRATAMOE_HAS_IO_URING
        if (init_ring(ring_depth)) {
            use_uring_ = true;
            return true;
        }
        fprintf(stderr, "[StrataMoE] Note: io_uring unavailable (Docker/seccomp/old kernel); using %u-thread %s pread pool\n",
                POOL_THREADS, direct_io_ ? "O_DIRECT" : "fadvise");
#endif
#elif defined(__APPLE__)
        fd_ = ::open(path, O_RDONLY);
        if (fd_ < 0) {
            perror("DirectIoEngine(macOS): open");
            return false;
        }
        if (fcntl(fd_, F_NOCACHE, 1) == 0) {
            direct_io_ = true;
        } else {
            fprintf(stderr, "[StrataMoE] Note: fcntl(F_NOCACHE) failed on '%s'; continuing with buffered pread\n", path);
        }
#else
        fd_ = ::open(path, O_RDONLY);
        if (fd_ < 0) {
            perror("DirectIoEngine: open");
            return false;
        }
#endif
        (void)ring_depth;
        start_pool();
        return true;
    }

    void close_all() {
        stop_pool();
#if STRATAMOE_HAS_IO_URING
        if (sqes_ && sqes_ != MAP_FAILED) munmap(sqes_, sqes_sz_);
        if (cq_ptr_ && cq_ptr_ != sq_ptr_ && cq_ptr_ != MAP_FAILED) munmap(cq_ptr_, cq_map_sz_);
        if (sq_ptr_ && sq_ptr_ != MAP_FAILED) munmap(sq_ptr_, sq_map_sz_);
        if (ring_fd_ >= 0) ::close(ring_fd_);
        sqes_ = nullptr; sq_ptr_ = nullptr; cq_ptr_ = nullptr;
        ring_fd_ = -1;
#endif
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
        use_uring_ = false;
        pending_submit_ = 0;
        inflight_ = 0;
    }

    int fd() const { return fd_; }
    uint32_t inflight() const { return inflight_; }
    const char* backend_name() const {
        if (use_uring_) return direct_io_ ? "Linux-io_uring+O_DIRECT" : "Linux-io_uring+fadvise";
#if defined(__APPLE__)
        return direct_io_ ? "macOS-F_NOCACHE+pread-pool" : "macOS-pread-pool";
#else
        return direct_io_ ? "POSIX-O_DIRECT+pread-pool" : "POSIX-fadvise+pread-pool";
#endif
    }

    bool enqueue_read(const IoRequest& req) {
#if STRATAMOE_HAS_IO_URING
        if (use_uring_) {
            uint32_t tail = *sq_tail_;
            uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            if (tail - head >= sq_entries_) return false;
            uint32_t idx = tail & (*sq_mask_);
            struct io_uring_sqe* sqe = &sqes_[idx];
            memset(sqe, 0, sizeof(*sqe));
            sqe->fd = fd_;
            sqe->off = req.file_offset;
            sqe->user_data = req.tag;
            if (req.iov_cnt >= 2 && req.iov_cnt <= 3) {
                struct iovec* iovs = iov_ring_[idx].data();
                for (uint8_t k = 0; k < req.iov_cnt; ++k) {
                    iovs[k].iov_base = req.iov_bufs[k];
                    iovs[k].iov_len  = req.iov_lens[k];
                }
                sqe->opcode = IORING_OP_READV;
                sqe->addr   = (uint64_t)(uintptr_t)iovs;
                sqe->len    = req.iov_cnt;
            } else {
                sqe->opcode = IORING_OP_READ;
                sqe->addr   = (uint64_t)(uintptr_t)req.dst_buf;
                sqe->len    = req.length;
            }
            sq_array_[idx] = idx;
            __atomic_store_n(sq_tail_, tail + 1, __ATOMIC_RELEASE);
            pending_submit_++;
            inflight_++;
            return true;
        }
#endif
        pending_pool_.push_back(req);
        pending_submit_++;
        inflight_++;
        return true;
    }

    void enqueue_batch_sorted(std::vector<IoRequest>& reqs) {
        std::sort(reqs.begin(), reqs.end(),
                  [](const IoRequest& a, const IoRequest& b) { return a.file_offset < b.file_offset; });
        for (const auto& r : reqs) {
            while (!enqueue_read(r)) {
                int rc = submit(1);
                if (rc < 0 && errno != EINTR && errno != EAGAIN && errno != EBUSY) break;
            }
        }
    }

    int submit(uint32_t min_complete = 0) {
#if STRATAMOE_HAS_IO_URING
        if (use_uring_) {
            uint32_t to_sub = pending_submit_;
            pending_submit_ = 0;
            if (to_sub == 0 && min_complete == 0) return 0;
            uint32_t flags = (min_complete > 0) ? IORING_ENTER_GETEVENTS : 0;
            int ret = (int)syscall(__NR_io_uring_enter, ring_fd_, to_sub, min_complete, flags, nullptr, 0);
            if (ret < 0) {
                pending_submit_ = *sq_tail_ - __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
            } else if ((uint32_t)ret < to_sub) {
                pending_submit_ = to_sub - (uint32_t)ret;
            }
            return ret;
        }
#endif
        if (!pending_pool_.empty()) {
            {
                std::lock_guard<std::mutex> lk(pool_mtx_);
                for (const auto& r : pending_pool_) {
                    pool_sq_.push_back(r);
                }
            }
            pending_pool_.clear();
            pending_submit_ = 0;
            pool_cv_sq_.notify_all();
        }
        if (min_complete > 0) {
            std::unique_lock<std::mutex> lk(pool_mtx_);
            uint32_t target = std::min<uint32_t>(min_complete, inflight_);
            pool_cv_cq_.wait(lk, [&]() { return pool_cq_.size() >= target || pool_stop_; });
        }
        return 0;
    }

    int reap(std::vector<IoCompletion>& out) {
#if STRATAMOE_HAS_IO_URING
        if (use_uring_) {
            uint32_t head = *cq_head_;
            uint32_t tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
            int count = 0;
            while (head != tail) {
                struct io_uring_cqe* cqe = &cqes_[head & (*cq_mask_)];
                out.push_back({cqe->user_data, cqe->res});
                if (cqe->res > 0) total_bytes_read_ += (uint64_t)cqe->res;
                total_ops_++;
                head++;
                count++;
                if (inflight_ > 0) inflight_--;
            }
            if (count > 0) {
                __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
            }
            return count;
        }
#endif
        std::lock_guard<std::mutex> lk(pool_mtx_);
        int count = (int)pool_cq_.size();
        for (const auto& c : pool_cq_) {
            out.push_back(c);
            if (c.result > 0) total_bytes_read_ += (uint64_t)c.result;
            total_ops_++;
            if (inflight_ > 0) inflight_--;
        }
        pool_cq_.clear();
        return count;
    }

    int wait_and_reap(uint32_t min_c, std::vector<IoCompletion>& out) {
        if (pending_submit_ > 0 || min_c > 0) {
            submit(min_c);
        }
        return reap(out);
    }

    bool read_sync(uint64_t offset, void* aligned_buf, size_t nbytes) {
        uint8_t* p = (uint8_t*)aligned_buf;
        size_t done = 0;
        while (done < nbytes) {
            size_t chunk = std::min<size_t>(nbytes - done, 16ULL * 1024 * 1024);
            ssize_t r = ::pread(fd_, p + done, chunk, (off_t)(offset + done));
            if (r <= 0) return false;
            done += (size_t)r;
        }
#if defined(__linux__)
        if (needs_fadvise_) {
            posix_fadvise(fd_, (off_t)offset, (off_t)nbytes, POSIX_FADV_DONTNEED);
        }
#endif
        return true;
    }

    uint64_t total_bytes_read() const { return total_bytes_read_; }
    uint64_t total_ops() const { return total_ops_; }
    void reset_stats() { total_bytes_read_ = 0; total_ops_ = 0; }

private:
    static constexpr uint32_t POOL_THREADS = 8;

    int32_t exec_pread_req(const IoRequest& req) {
        int32_t total = 0;
        uint64_t off = req.file_offset;
        uint8_t nseg = (req.iov_cnt >= 2 && req.iov_cnt <= 3) ? req.iov_cnt : 1;

#if defined(__linux__) || defined(__APPLE__)
        if (nseg >= 2) {
            struct iovec iovs[3];
            size_t expected = 0;
            for (uint8_t k = 0; k < nseg; ++k) {
                iovs[k].iov_base = req.iov_bufs[k];
                iovs[k].iov_len  = req.iov_lens[k];
                expected += req.iov_lens[k];
            }
            uint8_t cur = 0;
            size_t done = 0;
            while (done < expected && cur < nseg) {
                while (cur < nseg && iovs[cur].iov_len == 0) ++cur;
                if (cur >= nseg) break;
                ssize_t r = ::preadv(fd_, &iovs[cur], (int)(nseg - cur), (off_t)(off + (uint64_t)done));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    return -errno;
                }
                if (r == 0) return -EIO;
                size_t got = (size_t)r;
                done += got;
                size_t rem = got;
                while (rem > 0 && cur < nseg) {
                    if (rem >= iovs[cur].iov_len) {
                        rem -= iovs[cur].iov_len;
                        iovs[cur].iov_len = 0;
                        ++cur;
                    } else {
                        iovs[cur].iov_base = (uint8_t*)iovs[cur].iov_base + rem;
                        iovs[cur].iov_len -= rem;
                        rem = 0;
                    }
                }
            }
            total = (int32_t)done;
        } else
#endif
        {
            for (uint8_t k = 0; k < nseg; ++k) {
                uint8_t* buf = (uint8_t*)((req.iov_cnt < 2) ? req.dst_buf : req.iov_bufs[k]);
                uint32_t len = (req.iov_cnt < 2) ? req.length : req.iov_lens[k];
                uint32_t done = 0;
                while (done < len) {
                    ssize_t r = ::pread(fd_, buf + done, len - done, (off_t)(off + done));
                    if (r < 0) {
                        if (errno == EINTR) continue;
                        return -errno;
                    }
                    if (r == 0) return -EIO;
                    done += (uint32_t)r;
                }
                off += len;
                total += (int32_t)len;
            }
        }
#if defined(__linux__)
        if (needs_fadvise_ && total > 0) {
            posix_fadvise(fd_, (off_t)req.file_offset, (off_t)total, POSIX_FADV_DONTNEED);
        }
#endif
        return total;
    }

    void start_pool() {
        stop_pool();
        pool_stop_ = false;
        workers_.reserve(POOL_THREADS);
        for (uint32_t i = 0; i < POOL_THREADS; ++i) {
            workers_.emplace_back([this]() {
                for (;;) {
                    IoRequest req{};
                    {
                        std::unique_lock<std::mutex> lk(pool_mtx_);
                        pool_cv_sq_.wait(lk, [this]() { return !pool_sq_.empty() || pool_stop_; });
                        if (pool_stop_ && pool_sq_.empty()) return;
                        req = pool_sq_.front();
                        pool_sq_.pop_front();
                    }
                    int32_t res = exec_pread_req(req);
                    {
                        std::lock_guard<std::mutex> lk(pool_mtx_);
                        pool_cq_.push_back({req.tag, res});
                    }
                    pool_cv_cq_.notify_one();
                }
            });
        }
    }

    void stop_pool() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(pool_mtx_);
                pool_stop_ = true;
            }
            pool_cv_sq_.notify_all();
            pool_cv_cq_.notify_all();
            for (auto& t : workers_) {
                if (t.joinable()) t.join();
            }
            workers_.clear();
        }
        pool_sq_.clear();
        pool_cq_.clear();
        pending_pool_.clear();
    }

#if STRATAMOE_HAS_IO_URING
    bool init_ring(uint32_t entries) {
        struct io_uring_params p;
        memset(&p, 0, sizeof(p));
        ring_fd_ = (int)syscall(__NR_io_uring_setup, entries, &p);
        if (ring_fd_ < 0) return false;
        sq_entries_ = p.sq_entries;
        sq_map_sz_ = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_map_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_map_sz_ > sq_map_sz_) sq_map_sz_ = cq_map_sz_;
            cq_map_sz_ = sq_map_sz_;
        }
        sq_ptr_ = mmap(nullptr, sq_map_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                       ring_fd_, IORING_OFF_SQ_RING);
        if (sq_ptr_ == MAP_FAILED) return false;
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr_ = sq_ptr_;
        } else {
            cq_ptr_ = mmap(nullptr, cq_map_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                           ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ptr_ == MAP_FAILED) return false;
        }
        sqes_sz_ = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes_ = (struct io_uring_sqe*)mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE,
                                           MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES);
        if (sqes_ == MAP_FAILED) return false;

        sq_head_  = (uint32_t*)((char*)sq_ptr_ + p.sq_off.head);
        sq_tail_  = (uint32_t*)((char*)sq_ptr_ + p.sq_off.tail);
        sq_mask_  = (uint32_t*)((char*)sq_ptr_ + p.sq_off.ring_mask);
        sq_array_ = (uint32_t*)((char*)sq_ptr_ + p.sq_off.array);

        cq_head_  = (uint32_t*)((char*)cq_ptr_ + p.cq_off.head);
        cq_tail_  = (uint32_t*)((char*)cq_ptr_ + p.cq_off.tail);
        cq_mask_  = (uint32_t*)((char*)cq_ptr_ + p.cq_off.ring_mask);
        cqes_     = (struct io_uring_cqe*)((char*)cq_ptr_ + p.cq_off.cqes);
        iov_ring_.assign(sq_entries_, {});
        return true;
    }

    int ring_fd_ = -1;
    uint32_t sq_entries_ = 0;
    void* sq_ptr_ = nullptr; size_t sq_map_sz_ = 0;
    void* cq_ptr_ = nullptr; size_t cq_map_sz_ = 0;
    struct io_uring_sqe* sqes_ = nullptr; size_t sqes_sz_ = 0;
    std::vector<std::array<struct iovec, 3>> iov_ring_;

    uint32_t* sq_head_ = nullptr;
    uint32_t* sq_tail_ = nullptr;
    uint32_t* sq_mask_ = nullptr;
    uint32_t* sq_array_ = nullptr;

    uint32_t* cq_head_ = nullptr;
    uint32_t* cq_tail_ = nullptr;
    uint32_t* cq_mask_ = nullptr;
    struct io_uring_cqe* cqes_ = nullptr;
#endif

    int fd_ = -1;
    bool direct_io_ = false;
    bool use_uring_ = false;
    bool needs_fadvise_ = false;

    std::vector<IoRequest>    pending_pool_;
    std::deque<IoRequest>     pool_sq_;
    std::vector<IoCompletion> pool_cq_;
    std::mutex                pool_mtx_;
    std::condition_variable   pool_cv_sq_;
    std::condition_variable   pool_cv_cq_;
    std::vector<std::thread>  workers_;
    bool                      pool_stop_ = false;

    uint32_t pending_submit_ = 0;
    uint32_t inflight_ = 0;
    uint64_t total_bytes_read_ = 0;
    uint64_t total_ops_ = 0;
};

#endif

} // namespace stratamoe
