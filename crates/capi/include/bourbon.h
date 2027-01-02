/* bourbon: 3D reinforcement learning simulator, C interface.
 *
 * Conventions
 *   - Functions returning int give 0 on success and -1 on failure;
 *     rl_last_error() then describes the problem (per thread). Its text is valid until the next
 *     failure on that thread; success does not clear it.
 *   - Arrays are contiguous, row-major, one row per environment, and owned by the caller.
 *     They are only used during the call. Lengths count elements, not bytes.
 *   - Units are SI and radians. World Z points up. Quaternions are (w, x, y, z).
 *   - q holds, per joint in order: free = position(3) + quaternion(4), hinge or slide = 1.
 *     v holds: free = world linear velocity(3) + world angular velocity(3), others = 1.
 *   - One handle must not be used from two threads at the same time.
 *   - Set structs to zero before you fill them in: rl_config c = {0};
 *   - Every *_create, *_load and rl_learner_policy result needs its *_free. NULL is allowed.
 */
#ifndef BOURBON_H
#define BOURBON_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RL_ABI_VERSION 1

typedef struct rl_env rl_env;           /* batch of built-in task environments */
typedef struct rl_model rl_model;       /* robot and world description */
typedef struct rl_sim rl_sim;           /* batch of simulations of one model */
typedef struct rl_learner rl_learner;   /* PPO without environments */
typedef struct rl_policy rl_policy;     /* trained network */
typedef struct rl_recorder rl_recorder; /* motion of one simulation */
typedef struct rl_live rl_live;         /* browser view of a running training */

uint32_t rl_abi_version(void);
int rl_cpu_is_v3(void); /* 1 if this processor can run a library built for x86-64-v3 (AVX2) */
const char *rl_last_error(void);
const char *rl_task_name(size_t i); /* NULL past the last task */
size_t rl_task_iterations(const char *task); /* default training length; 0 if unknown */

/* ---- Built-in tasks. Environments reset themselves when an episode ends. ---- */
int rl_env_create(const char *task, size_t count, uint64_t seed, size_t threads, rl_env **out);
int rl_env_size(const rl_env *, size_t *count, size_t *obs_dim, size_t *act_dim);
int rl_env_reset(rl_env *, const uint64_t *seed /* or NULL */, float *obs, size_t obs_len);
int rl_env_step(rl_env *, const float *actions, size_t actions_len, float *obs, size_t obs_len,
                float *reward, uint8_t *terminated, uint8_t *truncated, size_t count,
                float *final_obs /* before reset; or NULL */, size_t final_obs_len);
double rl_env_control_dt(const rl_env *); /* seconds per step */
void rl_env_free(rl_env *);

/* ---- Custom robots. Body 0 is the world. Pointers marked "or NULL" have defaults. ---- */
enum { RL_FREE = 0, RL_HINGE = 1, RL_SLIDE = 2 };
enum { RL_PLANE = 0, RL_SPHERE = 1, RL_CAPSULE = 2, RL_BOX = 3 };
enum { RL_FORCE = 0, RL_POSITION = 1 };
enum { RL_SEMI_IMPLICIT = 0, RL_RK4 = 1 };

int rl_model_create(rl_model **out);
/* Without this call dt is 0.002 and gravity (0, 0, -9.81). */
int rl_model_options(rl_model *, double dt, const double gravity[3] /* or NULL */, int integrator,
                     size_t solver_iterations, int self_collision);
/* Loose bodies that stay slower than `speed` (m/s) for `seconds` fall asleep, alone or all that touch each other
 * together: they stay where they are and cost next to nothing until something touches or pushes them, or their
 * state is written. Speed 0 turns it off, as it is without this call. Not with RL_RK4: whichever of the two is
 * asked for second is refused. With 0 seconds, what is slow sleeps in its second step: the first one shows that it
 * does not gain speed. Where there is gravity, only what rests on something fixed sleeps. Try 0.001 and 0.5. */
int rl_model_sleep(rl_model *, double speed, double seconds);
int rl_model_body(rl_model *, size_t parent, const double position[3] /* or NULL */,
                  const double quaternion[4] /* or NULL */, size_t *id);
/* Replaces the mass from geoms. inertia: xx, yy, zz, xy, xz, yz about com, body axes. Whether a body
 * can have it (no main value above the sum of the others) is not checked. */
int rl_model_mass(rl_model *, size_t body, double mass, const double com[3] /* or NULL */,
                  const double inertia[6]);
/* Joints must be added in body order. No limit when lower >= upper. Free joints have no spring and no limits. */
int rl_model_joint(rl_model *, size_t body, int kind, const double axis[3] /* or NULL: z */,
                   const double anchor[3] /* or NULL */, double lower, double upper,
                   double damping, double stiffness, double armature, size_t *id);
/* rest: where the spring is relaxed. friction: dry friction (N or N m). Not for free joints. */
int rl_model_joint_passive(rl_model *, size_t joint, double rest, double friction);
/* Two geoms that touch have the friction sqrt(a * b) and the larger bounce of the two.
 * size: sphere {r}, capsule {r, half length along z}, box {half x, half y, half z}. */
int rl_model_geom(rl_model *, size_t body, int shape, const double size[3],
                  const double position[3] /* or NULL */, const double quaternion[4] /* or NULL */,
                  double mass, double friction, double bounce /* 0..1 */, const float color[3] /* or NULL */, int collide,
                  size_t *id);
/* Convex hull of points (x, y, z each): what a mesh collides as. corners: 4 to 64, 0 means 64. */
int rl_model_hull(rl_model *, size_t body, const double *points, size_t count, size_t corners,
                  const double position[3] /* or NULL */, const double quaternion[4] /* or NULL */,
                  double mass, double friction, double bounce /* 0..1 */, const float color[3] /* or NULL */, int collide,
                  size_t *id);
/* Let two geoms collide. After the first call, only pairs given this way do. */
int rl_model_pair(rl_model *, size_t geom_a, size_t geom_b, double friction);
/* Heights in ny rows of nx values, `cell` apart: heights[iy * nx + ix]. (x, y) is where the first one is. */
int rl_model_terrain(rl_model *, size_t nx, size_t ny, double cell, double x, double y,
                     const float *heights, size_t heights_len);
/* drive: RL_FORCE gives a force of gain * control, RL_POSITION a spring of stiffness gain that pulls to control, a
 * position of the joint. Neither gives more than max_force. */
int rl_model_actuator(rl_model *, size_t joint, int drive, double gain, double max_force,
                      size_t *id);
/* Let an actuator also pull with -damping times the speed of its joint. All of it together stays within max_force. */
int rl_model_actuator_damping(rl_model *, size_t id, double damping);
void rl_model_free(rl_model *);

enum {
    RL_Q = 0,
    RL_V = 1,
    RL_BODY_POSITION = 2,         /* bodies x 3 */
    RL_BODY_QUATERNION = 3,       /* bodies x 4 */
    RL_BODY_LINEAR_VELOCITY = 4,  /* bodies x 3, at the body origin, world frame */
    RL_BODY_ANGULAR_VELOCITY = 5, /* bodies x 3, world frame */
    RL_BODY_CONTACT_FORCE = 6,    /* bodies x 3, world frame, mean over the last rl_sim_step, all substeps */
    RL_ACTUATORS = 7              /* rl_sim_width only */
};
int rl_sim_create(const rl_model *, size_t count, size_t threads, rl_sim **out);
/* The same on the graphics chip, in single precision. It pays off with several thousand copies.
   `engine` is what rl_gpu_engine() of the separate library bourbon_gpu returns; link that library
   too, or load it at run time, and keep it loaded. The integrator rk4 is not available there, and
   a step does a fifth of the solver passes set in rl_model_options, at most. */
typedef struct rl_gpu_engine_t rl_gpu_engine_t;
const rl_gpu_engine_t *rl_gpu_engine(void); /* in bourbon_gpu */
int rl_sim_create_gpu(const rl_model *, size_t count, const rl_gpu_engine_t *engine, rl_sim **out);
/* Name of the chip and how it is driven, such as "Apple M1 (Metal)". */
int rl_gpu_name(const rl_gpu_engine_t *engine, char *out, size_t out_len);
size_t rl_sim_width(const rl_sim *, int field); /* values per simulation */
int rl_sim_step(rl_sim *, const double *ctrl, size_t ctrl_len, size_t substeps);
int rl_sim_read(const rl_sim *, int field, double *out, size_t out_len);
/* Rotate n vectors (x, y, z) in place by n quaternions (w, x, y, z) of any length above 0, or back if `back` is not 0. */
int rl_rotate(const double *q, size_t q_len, double *v, size_t v_len, int back);
/* Force on `body` from `other`, mean over the last step, world frame: count x 3. */
int rl_sim_contact(const rl_sim *, size_t body, size_t other, double *out, size_t out_len);
/* Fastest approach of two bodies that touched in the last step (m/s), or 0: count values. */
int rl_sim_impact(const rl_sim *, size_t body, size_t other, double *out, size_t out_len);
int rl_sim_write(rl_sim *, const uint8_t *mask, size_t mask_len, const double *q, size_t q_len,
                 const double *v, size_t v_len);
/* Move a body that has no joints and is attached to the world, where mask is nonzero, until the
   next rl_sim_write. poses: count x 7, position and quaternion (w, x, y, z). */
int rl_sim_place(rl_sim *, const uint8_t *mask, size_t mask_len, size_t body, const double *poses,
                 size_t poses_len);
/* Move bodies that have no joints and are attached to the world, whatever they touch or carry,
   until changed or rl_sim_write. velocities: count x bodies x 6, linear(3) and angular(3), world
   frame; zero for all other bodies. */
int rl_sim_move(rl_sim *, const double *velocities, size_t velocities_len);
/* External force(3) and torque(3) per body, world frame, until changed. rl_sim_write ends it in the copies it writes. */
int rl_sim_wrench(rl_sim *, const double *wrench, size_t wrench_len);
void rl_sim_free(rl_sim *);

/* ---- Learning. Every 0 in rl_config means the default, also seed (1) and entropy; for no entropy bonus at
 * all give 1e-30. threads = 0 uses all cores.
 * The usual sizes are 64 envs and a horizon of 64. ---- */
typedef struct {
    size_t envs, horizon, epochs, minibatches, hidden_units, hidden_layers, threads;
    uint64_t seed;
    double gamma, lambda, clip, learning_rate, target_kl, entropy;
} rl_config;

typedef struct {
    double iteration, total_steps, reward_per_step, episode_return, episode_length, kl,
        learning_rate, std, level /* of difficulty; nan without levels */, sim_seconds, learn_seconds;
} rl_stats;

/* Your loop: horizon times { act, step your environments, record }, then update. */
int rl_learner_create(size_t obs_dim, size_t act_dim, const rl_config * /* or NULL */,
                      rl_learner **out);
/* Actions are option indices: one of choices[k] options for each of `heads` choices. */
int rl_learner_create_choices(size_t obs_dim, const size_t *choices, size_t heads,
                              const rl_config * /* or NULL */, rl_learner **out);
int rl_learner_size(const rl_learner *, size_t *envs, size_t *horizon);
/* Actions scatter around the best one and may go beyond -1..1: cut them in your environment. */
int rl_learner_act(rl_learner *, const float *obs, size_t obs_len, float *actions,
                   size_t actions_len);
int rl_learner_record(rl_learner *, const float *reward, const uint8_t *terminated,
                      const uint8_t *truncated, size_t count,
                      const float *final_obs /* or NULL if nothing was truncated */,
                      size_t final_obs_len);
int rl_learner_update(rl_learner *, const float *next_obs, size_t next_obs_len, rl_stats *stats);
/* Learn on the graphics chip from now on: the same result up to rounding. Pays off with several
   thousand environments. */
int rl_learner_use_gpu(rl_learner *, const rl_gpu_engine_t *engine);
int rl_learner_save(const rl_learner *, const char *path);
int rl_learner_resume(rl_learner *, const char *path /* a file or a run folder */);
int rl_learner_policy(const rl_learner *, rl_policy **out);
void rl_learner_free(rl_learner *);

int rl_policy_load(const char *path /* a file or a run folder */, rl_policy **out);
/* Write an ONNX model: input "obs", output "action", both with one row per observation. */
int rl_policy_export(const rl_policy *, const char *path);
int rl_policy_size(const rl_policy *, size_t *obs_dim, size_t *act_dim);
int rl_policy_act(const rl_policy *, size_t count, const float *obs, size_t obs_len,
                  float *actions, size_t actions_len);
void rl_policy_free(rl_policy *);

typedef struct {
    rl_config config;
    size_t iterations;
    const char *dir;    /* an earlier run there is kept under other names */
    const char *resume; /* a policy file or a run folder */
    const char *live;   /* port, or address:port; NULL for none */
    const char *record; /* "off", "replay", "video", "both" */
    size_t record_every;
    double clip_seconds;
    size_t keep; /* newest clips to keep; 0 keeps all */
} rl_train_options;
typedef int (*rl_report)(const rl_stats *, void *user); /* return nonzero to stop */
int rl_train(const char *task, const rl_train_options * /* or NULL */, rl_report, void *user,
             char *dir_out /* or NULL */, size_t dir_len);

/* ---- Recording and live view ---- */
int rl_recorder_create(const rl_sim *, double fps, const char *title,
                       double distance /* of the camera; 0 for the default */, rl_recorder **out);
int rl_recorder_create_env(const rl_env *, const char *title, rl_recorder **out);
/* Camera: angle around z (usually -1), angle above the ground (0.3), both in radians, and distance (m), where 0 keeps it. */
int rl_recorder_look(rl_recorder *, double yaw, double pitch, double distance);
int rl_recorder_push(rl_recorder *, const rl_sim *, size_t index, const double focus[3] /* or NULL */,
                     const double goal[3] /* or NULL */);
int rl_recorder_push_env(rl_recorder *, const rl_env *, size_t index);
int rl_recorder_save_html(const rl_recorder *, const char *path);
int rl_recorder_save_mp4(const rl_recorder *, const char *path, size_t width, size_t height,
                         double distance, size_t threads);
void rl_recorder_free(rl_recorder *);

/* curves: comma-separated names of the values given to rl_live_point; NULL for one curve. */
int rl_live_create(const char *at, const char *title, const char *curves, uint16_t *port,
                   rl_live **out);
int rl_live_point(const rl_live *, size_t iteration, const double *rewards, size_t count);
int rl_live_wanted(const rl_live *, size_t iteration);
int rl_live_clip(const rl_live *, size_t iteration, const rl_recorder *);
/* Say that the training has ended. Waits up to 5 s for a browser that is watching to hear of it. */
int rl_live_done(const rl_live *);
void rl_live_free(rl_live *);

#ifdef __cplusplus
}
#endif
#endif
