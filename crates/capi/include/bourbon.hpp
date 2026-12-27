// C++17 wrapper over bourbon.h: RAII handles, std::vector buffers, exceptions.
#pragma once

#include "bourbon.h"

#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace bourbon {

inline void check(int code) {
    if (code != 0) throw std::runtime_error(rl_last_error());
}

inline std::vector<std::string> tasks() {
    std::vector<std::string> out;
    for (size_t i = 0; const char *name = rl_task_name(i); ++i) out.emplace_back(name);
    return out;
}

// Batch of built-in environments. Results of the last reset or step are public members.
class Env {
  public:
    std::vector<float> obs, reward, final_obs;
    std::vector<uint8_t> terminated, truncated;

    Env(const std::string &task, size_t count, uint64_t seed = 1, size_t threads = 0) {
        rl_env *p = nullptr;
        check(rl_env_create(task.c_str(), count, seed, threads, &p));
        env_.reset(p);
        check(rl_env_size(p, &count_, &obs_dim_, &act_dim_));
        obs.resize(count_ * obs_dim_);
        final_obs.resize(obs.size());
        reward.resize(count_);
        terminated.resize(count_);
        truncated.resize(count_);
        reset();
    }
    rl_env *get() const { return env_.get(); } // For functions of bourbon.h, such as rl_recorder_create_env.
    size_t size() const { return count_; }
    size_t obs_dim() const { return obs_dim_; }
    size_t act_dim() const { return act_dim_; }
    const std::vector<float> &reset() {
        check(rl_env_reset(env_.get(), nullptr, obs.data(), obs.size()));
        return obs;
    }
    void step(const std::vector<float> &actions) {
        check(rl_env_step(env_.get(), actions.data(), actions.size(), obs.data(), obs.size(),
                          reward.data(), terminated.data(), truncated.data(), count_,
                          final_obs.data(), final_obs.size()));
    }

  private:
    struct Free {
        void operator()(rl_env *p) const { rl_env_free(p); }
    };
    std::unique_ptr<rl_env, Free> env_;
    size_t count_ = 0, obs_dim_ = 0, act_dim_ = 0;
};

class Policy {
  public:
    // A policy file or a run folder.
    explicit Policy(const std::string &path) {
        rl_policy *p = nullptr;
        check(rl_policy_load(path.c_str(), &p));
        policy_.reset(p);
        check(rl_policy_size(p, &obs_dim_, &act_dim_));
    }
    const rl_policy *get() const { return policy_.get(); }
    size_t obs_dim() const { return obs_dim_; }
    size_t act_dim() const { return act_dim_; }
    // One row of actions per row of observations. Give `count`, the number of rows, to have it checked: without it, the
    // observations of another task pass if their number happens to fit.
    std::vector<float> act(const std::vector<float> &obs, size_t count = 0) const {
        const size_t n = count ? count : obs.size() / obs_dim_;
        std::vector<float> out(n * act_dim_);
        check(rl_policy_act(policy_.get(), n, obs.data(), obs.size(), out.data(), out.size()));
        return out;
    }

  private:
    struct Free {
        void operator()(rl_policy *p) const { rl_policy_free(p); }
    };
    std::unique_ptr<rl_policy, Free> policy_;
    size_t obs_dim_ = 0, act_dim_ = 0;
};

// Train a built-in task and return its run directory. The callback may return false to stop.
inline std::string train(const std::string &task, rl_train_options options = {},
                         std::function<bool(const rl_stats &)> report = nullptr) {
    char dir[4096];
    std::exception_ptr failure;
    struct Context {
        std::function<bool(const rl_stats &)> &report;
        std::exception_ptr &failure;
    } context{report, failure};
    auto call = [](const rl_stats *s, void *user) -> int {
        auto &c = *static_cast<Context *>(user);
        try {
            return !c.report || c.report(*s) ? 0 : 1;
        } catch (...) { // Exceptions must not cross the C boundary.
            c.failure = std::current_exception();
            return 1;
        }
    };
    check(rl_train(task.c_str(), &options, call, &context, dir, sizeof dir));
    if (failure) std::rethrow_exception(failure);
    return dir;
}

} // namespace bourbon
