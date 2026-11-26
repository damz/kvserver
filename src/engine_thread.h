// engine_thread.h - the one thread that calls the engine. Other threads hand it closures with run()
// and wait for the result; between closures it runs scheduling rounds for as long as there is work.
// A closure therefore never overlaps an evaluation, and waits for one round at most.
#pragma once

#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <mutex>
#include <thread>
#include <type_traits>

namespace kv {

class EngineThread {
public:
    // `round` does one scheduling round and returns true while more work is waiting.
    explicit EngineThread(std::function<bool()> round) : round_(std::move(round)), thread_([this] { loop(); }) {}

    ~EngineThread() {
        {
            const std::scoped_lock lk(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }

    EngineThread(const EngineThread &) = delete;
    EngineThread & operator=(const EngineThread &) = delete;

    bool on_thread() const { return std::this_thread::get_id() == thread_.get_id(); }

    // Runs `f` on the engine thread and returns its result; an exception of `f` is thrown here.
    template <typename F>
    auto run(F && f) -> std::invoke_result_t<F> {
        if (on_thread()) {
            return f();
        }
        std::packaged_task<std::invoke_result_t<F>()> task(std::forward<F>(f));
        auto result = task.get_future();
        {
            const std::scoped_lock lk(mutex_);
            tasks_.emplace_back([&task] { task(); });
        }
        cv_.notify_all();
        return result.get();
    }

    // There is work for round(): called from any thread.
    void wake() {
        {
            const std::scoped_lock lk(mutex_);
            work_ = true;
        }
        cv_.notify_all();
    }

private:
    void loop() {
        for (;;) {
            std::deque<std::function<void()>> tasks;
            {
                std::unique_lock lk(mutex_);
                cv_.wait(lk, [this] { return stop_ || work_ || !tasks_.empty(); });
                if (stop_ && tasks_.empty()) {
                    return;
                }
                tasks.swap(tasks_);
                work_ = false;
            }
            for (std::function<void()> & task : tasks) {
                task();
            }
            if (round_()) {
                const std::scoped_lock lk(mutex_);
                work_ = true;
            }
        }
    }

    std::function<bool()> round_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::function<void()>> tasks_;
    bool work_ = false;
    bool stop_ = false;
    std::thread thread_;   // last: it starts in the constructor and uses the members above
};

}   // namespace kv
