// Train CartPole, then run the policy on 16 environments.
#include "bourbon.hpp"
#include <cstdio>

int main() try {
    rl_train_options options{};
    options.iterations = 40;
    options.record = "replay"; // small 3D HTML clips in <run>/clips
    auto dir = bourbon::train("cartpole", options, [](const rl_stats &s) {
        if (int(s.iteration) % 10 == 0)
            std::printf("iteration %3.0f  reward/step %.3f\n", s.iteration, s.reward_per_step);
        return true;
    });

    bourbon::Policy policy(dir + "/latest.policy");
    bourbon::Env env("cartpole", 16);
    int failures = 0;
    for (int i = 0; i < 500; ++i) {
        env.step(policy.act(env.obs));
        for (auto t : env.terminated) failures += t;
    }
    std::printf("%s: %d failures in 8000 steps\n", dir.c_str(), failures);
    return failures > 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
