/* Build a robot through the C interface and check a mistake is reported, not fatal. */
#include "bourbon.h"
#include <math.h>
#include <stdio.h>

#define CHECK(call) \
    if ((call) != 0) { fprintf(stderr, "error: %s\n", rl_last_error()); return 1; }

int main(void) {
    if (rl_abi_version() != RL_ABI_VERSION) return 1;
    rl_model *model = NULL;
    rl_sim *sim = NULL;
    size_t arm, joint, id;
    const double y[3] = {0, 1, 0}, size[3] = {0.02, 0.5, 0}, center[3] = {0, 0, -0.5};
    CHECK(rl_model_create(&model));
    CHECK(rl_model_options(model, 0.001, NULL, RL_RK4, 20, 0));
    CHECK(rl_model_body(model, 0, NULL, NULL, &arm));
    CHECK(rl_model_joint(model, arm, RL_HINGE, y, NULL, 0, 0, 0, 0, 0, &joint));
    CHECK(rl_model_geom(model, arm, RL_CAPSULE, size, center, NULL, 1.0, 0.8, 0.0, NULL, 0, &id));
    CHECK(rl_sim_create(model, 2, 0, &sim));

    const double q[2] = {0.5, -0.5}, v[2] = {0, 0};
    const uint8_t mask[2] = {1, 1};
    CHECK(rl_sim_write(sim, mask, 2, q, 2, v, 2));
    CHECK(rl_sim_step(sim, NULL, 0, 1000));
    double now[2];
    CHECK(rl_sim_read(sim, RL_Q, now, 2));
    printf("angles after 1 s: %.6f %.6f\n", now[0], now[1]);

    if (rl_sim_read(sim, RL_Q, now, 1) == 0) return 1; /* wrong length must fail */
    printf("expected error: %s\n", rl_last_error());
    rl_sim_free(sim);
    rl_model_free(model);
    return fabs(now[0] + now[1]) < 1e-12 ? 0 : 1; /* mirror symmetry */
}
