/*
 * Native Apple Silicon Metal GPU Batch Rollout Engine for IGO-SF.
 * Zero external dependencies: compiles with macOS clang -O3 -fobjc-arc -framework Metal -framework Foundation.
 * Uses Unified Memory (MTLResourceStorageModeShared) + runtime MSL compilation (newLibraryWithSource:).
 *
 * Each GPU thread executes 1 complete IGO-SF fast-mode RK2 saturation-forwarding rollout
 * (including static & dynamic OBB SAT clearance, curved roads, and Route-2 Modes 0/1/2/3).
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float x0[6];
    float w0;
    float b0[2];
    float lf0;

    float v_cruise, ay_max, eps, c4_sat, c5_slew, lam, a_min, j_brk, j_max;
    float k_lim, ay_drift;
    float tau, gain_sc, act_bias, tc_ms;
    float hard, obs_span, curb_span, delay;
    float end_s, last_vis_s;
    float t_pre_use;
    float term_tail_sec, term_beta, fixed_t_plan;

    int32_t approach, robust;
    int32_t term_mode, horizon_mode;
    int32_t k0, M;
    float rg_s0, rg_gds;
    int32_t rg_n;

    int32_t is_straight, road_type_id, n_road_pts;
    float k_amp, road_s_min, road_ds;

    int32_t n_obs, n_batch, traj_stride, game_mode;
} MetalParams;

typedef struct {
    float wx, wy, bx, by, len, wid, s, l;
    float vx, vy, target_l, v_des;
    float origin_l, w_yield, w_assert;
    int32_t is_cut_in;
} MetalObs;

typedef struct {
    int32_t valid;
    int32_t reason_code;
    int32_t n_steps;
    int32_t n_traj;

    float mg, mc, peak, tv, lat_travel, elapsed, hard_loss;
    float x_end[6];
    float first_limit;
    int32_t has_first;

    float t_obstacle, t_edge, t_l2_clear, t_ay_int, t_rturn_int, t_v_loss_int, t_response;
    float term_cost, term_j_tail, term_v_res, term_b_brake;
    int32_t term_brake_safe;
    float term_brake_mg, term_tail_mg;
    float lyap_y1, lyap_y2, lyap_y3, lyap_vlat, lyap_vlon;

    float fail_s, fail_t, fail_l, fail_v, fail_e, fail_k, fail_mg, fail_mc, fail_ay;
    int32_t has_fail;
    float mg_s, mg_t, mg_l, mg_v;
    float mc_s, mc_t, mc_l, mc_v;
    int32_t mc_side;
    float ay_s, ay_t, ay_l, ay_v, ay_k;
} MetalOut;

static NSString *const kMetalRolloutMSL = @R"MSL(
#include <metal_stdlib>
using namespace metal;

constant float VEH_LEN = 4.0f;
constant float VEH_WID = 1.55f;
constant float H_LEN = 2.0f;
constant float H_WID = 0.775f;
constant float P_FRONT = 3.175f;
constant float R_REAR = 0.825f;
constant float COM_OFF = 1.175f;
constant float AD_ROAD_L_MIN = -3.75f;
constant float AD_ROAD_L_MAX = 3.75f;
constant float AD_RIGHT_TURN_DIV_L = -1.25f;
constant float KNOT_DS = 10.5f;
constant float NOMINAL_C[9] = { 0.45f, 0.65f, 0.76f, 1.05f, 1.15f, 1.15f, 1.85f, 0.0f, 0.25f };

struct MetalParams {
    float x0[6];
    float w0;
    float b0[2];
    float lf0;

    float v_cruise, ay_max, eps, c4_sat, c5_slew, lam, a_min, j_brk, j_max;
    float k_lim, ay_drift;
    float tau, gain_sc, act_bias, tc_ms;
    float hard, obs_span, curb_span, delay;
    float end_s, last_vis_s;
    float t_pre_use;
    float term_tail_sec, term_beta, fixed_t_plan;

    int approach, robust;
    int term_mode, horizon_mode;
    int k0, M;
    float rg_s0, rg_gds;
    int rg_n;

    int is_straight, road_type_id, n_road_pts;
    float k_amp, road_s_min, road_ds;

    int n_obs, n_batch, traj_stride, game_mode;
};

struct MetalObs {
    float wx, wy, bx, by, len, wid, s, l;
    float vx, vy, target_l, v_des;
    float origin_l, w_yield, w_assert;
    int is_cut_in;
};

struct MetalOut {
    int valid;
    int reason_code;
    int n_steps;
    int n_traj;

    float mg, mc, peak, tv, lat_travel, elapsed, hard_loss;
    float x_end[6];
    float first_limit;
    int has_first;

    float t_obstacle, t_edge, t_l2_clear, t_ay_int, t_rturn_int, t_v_loss_int, t_response;
    float term_cost, term_j_tail, term_v_res, term_b_brake;
    int term_brake_safe;
    float term_brake_mg, term_tail_mg;
    float lyap_y1, lyap_y2, lyap_y3, lyap_vlat, lyap_vlon;

    float fail_s, fail_t, fail_l, fail_v, fail_e, fail_k, fail_mg, fail_mc, fail_ay;
    int has_fail;
    float mg_s, mg_t, mg_l, mg_v;
    float mc_s, mc_t, mc_l, mc_v;
    int mc_side;
    float ay_s, ay_t, ay_l, ay_v, ay_k;
};

inline float clamp_f(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
inline float sat_f(float x, float lim) { return clamp_f(x, -lim, lim); }

inline float sat_c2_f(float x, float lim) {
    float b = fabs(lim);
    if (b <= 1e-9f) return 0.0f;
    float r = fabs(x);
    if (r <= 0.95f * b) return x;
    if (r >= 1.05f * b) return x >= 0.0f ? b : -b;
    float h = 0.10f * b;
    float z = (r - 0.95f * b) / h;
    float val = 0.95f * b + h * (z - z * z * z + 0.5f * z * z * z * z);
    return x >= 0.0f ? val : -val;
}

inline float step_ref_delay_f(float lf, float l_raw, float tau_ret, float h) {
    bool returning = (lf * l_raw > 0.02f) && (fabs(l_raw) < fabs(lf));
    float tau_eff = returning ? max(tau_ret, 0.12f) : 0.12f;
    return l_raw + (lf - l_raw) * exp(-h / tau_eff);
}

inline float eval_road_k(float s, constant MetalParams &p) {
    if (p.road_type_id == 0) return 0.0f;
    if (p.road_type_id == 1) return p.k_amp;
    if (p.road_type_id == 2) return p.k_amp * sin((6.2831853f * s) / 110.0f);
    if (p.road_type_id == 3) {
        if (s < 35.0f) return 0.0f;
        float u = fmod(s - 35.0f, 95.0f);
        if (u < 0.0f) u += 95.0f;
        float k_peak = clamp_f(fabs(p.k_amp), 0.06f, 0.28f);
        float len = 1.5707963f / k_peak;
        if (u < len) {
            float cyc = floor((s - 35.0f) / 95.0f);
            float dir = (fmod(cyc, 2.0f) == 0.0f) ? 1.0f : -1.0f;
            float sp = sin((3.14159265f * u) / len);
            return dir * k_peak * 2.0f * sp * sp;
        }
    }
    return 0.0f;
}

inline void road_sample_m(
    float s, constant MetalParams &p,
    device const float *rX, device const float *rY, device const float *rTh, device const float *rK,
    thread float &rx, thread float &ry, thread float &th, thread float &tx, thread float &ty,
    thread float &nx, thread float &ny, thread float &k
) {
    if (p.is_straight || p.n_road_pts < 2) {
        rx = s; ry = 0.0f; th = 0.0f; tx = 1.0f; ty = 0.0f; nx = 0.0f; ny = 1.0f; k = 0.0f;
        return;
    }
    float f = (s - p.road_s_min) / p.road_ds;
    int i0 = clamp((int)floor(f), 0, p.n_road_pts - 2);
    float a = clamp_f(f - (float)i0, 0.0f, 1.0f);
    int i1 = i0 + 1;
    th = rTh[i0] + a * (rTh[i1] - rTh[i0]);
    tx = cos(th); ty = sin(th); nx = -ty; ny = tx;
    rx = rX[i0] + a * (rX[i1] - rX[i0]);
    ry = rY[i0] + a * (rY[i1] - rY[i0]);
    k = rK[i0] + a * (rK[i1] - rK[i0]);
}

inline void road_f2w_m(
    float s, float l, float e, constant MetalParams &p,
    device const float *rX, device const float *rY, device const float *rTh, device const float *rK,
    thread float &wx, thread float &wy, thread float &yaw
) {
    if (p.is_straight || p.n_road_pts < 2) {
        wx = s; wy = l; yaw = e;
        return;
    }
    float rx, ry, th, tx, ty, nx, ny, k;
    road_sample_m(s, p, rX, rY, rTh, rK, rx, ry, th, tx, ty, nx, ny, k);
    wx = rx + l * nx;
    wy = ry + l * ny;
    yaw = th + e;
}

inline float obb_gap_m(float rx, float ry, float yaw, MetalObs o) {
    float c1 = cos(yaw), s1 = sin(yaw);
    float dx = (rx + COM_OFF * c1) - o.wx;
    float dy = (ry + COM_OFF * s1) - o.wy;
    float hl2 = o.len * 0.5f, hw2 = o.wid * 0.5f;
    float r_b = sqrt(hl2 * hl2 + hw2 * hw2);
    float r_e = sqrt(H_LEN * H_LEN + H_WID * H_WID);
    if (fabs(dx) > r_b + r_e + 3.0f || fabs(dy) > r_b + r_e + 3.0f) {
        return sqrt(dx * dx + dy * dy) - (r_b + r_e);
    }
    float c2 = o.bx, s2 = o.by;
    float a11 = fabs(c1 * c2 + s1 * s2);
    float a12 = fabs(-c1 * s2 + s1 * c2);
    float g1 = fabs(dx * c1 + dy * s1) - (H_LEN + hl2 * a11 + hw2 * a12);
    float g2 = fabs(-dx * s1 + dy * c1) - (H_WID + hl2 * a12 + hw2 * a11);
    float g3 = fabs(dx * c2 + dy * s2) - (hl2 + H_LEN * a11 + H_WID * a12);
    float g4 = fabs(-dx * s2 + dy * c2) - (hw2 + H_LEN * a12 + H_WID * a11);
    return max(max(g1, g2), max(g3, g4));
}

inline float risk_m(float gap, float span, float v, float k, float hard, float delay) {
    float room = gap - hard - delay * max(0.0f, v) * fabs(k);
    if (room >= span) return 0.0f;
    float ratio = (span - room) / max(0.05f, span);
    return ratio * ratio;
}

inline float obs_feedback_m(MetalObs o, float l, float rx, float ry, float c, float sn, float v, float k, float hard, float obs_span, float delay) {
    float ex = rx + COM_OFF * c - o.wx;
    float ey = ry + COM_OFF * sn - o.wy;
    float along = ex * c + ey * sn;
    float side_raw = -ex * sn + ey * c;
    float side = fabs(side_raw) > 0.08f ? (side_raw >= 0.0f ? 1.0f : -1.0f) : (l >= o.l ? 1.0f : -1.0f);
    float ahead = 1.0f - clamp_f(along / (H_LEN + o.len * 0.5f + 1.5f), 0.0f, 1.0f);
    float g = obb_gap_m(rx, ry, atan2(sn, c), o);
    return side * (0.35f + 0.65f * ahead) * risk_m(g, obs_span, v, k, hard, delay);
}

inline float eval_road_v_m(float s, float rg_s0, float rg_gds, int rg_n, device const float *rg_vcap) {
    if (rg_n <= 0) return 10.0f;
    float f = (s - rg_s0) / rg_gds;
    int i0 = clamp((int)floor(f), 0, rg_n - 1);
    int i1 = min(i0 + 1, rg_n - 1);
    float a = clamp_f(f - (float)i0, 0.0f, 1.0f);
    return rg_vcap[i0] + a * (rg_vcap[i1] - rg_vcap[i0]);
}

inline void eval_policy_m(
    float s, int k0, int M, device const float *l_arr, device const float *v_knot,
    float rg_s0, float rg_gds, int rg_n, device const float *rg_vcap,
    thread float &out_L, thread float &out_V
) {
    float f = s / KNOT_DS - (float)k0;
    int i0 = clamp((int)floor(f), 0, M - 1);
    int i1 = min(i0 + 1, M - 1);
    float a = clamp_f(f - (float)i0, 0.0f, 1.0f);
    float s_a = a * a * (3.0f - 2.0f * a);
    out_L = l_arr[i0] + s_a * (l_arr[i1] - l_arr[i0]);
    float vk = v_knot[i0] + a * (v_knot[i1] - v_knot[i0]);
    float vr = eval_road_v_m(s, rg_s0, rg_gds, rg_n, rg_vcap);
    out_V = min(vk, vr);
}

inline void plant_deriv_m(const thread float x[6], const thread float u[2], constant MetalParams &p, thread float dx[6]) {
    float s = x[0], l = x[1], v = x[2], a = x[3], e = x[4], k = x[5];
    float kr = eval_road_k(s, p);
    float den = max(0.30f, 1.0f - kr * l);
    float ce = cos(e), se = sin(e);
    dx[0] = (v * ce) / den;
    dx[1] = v * se;
    dx[2] = a;
    dx[3] = u[0];
    dx[4] = v * k - kr * dx[0] + (v > 0.5f ? p.ay_drift / max(2.0f, v) : 0.0f);
    dx[5] = u[1];
}

inline void step_plant_rk2_m(thread float x[6], const thread float u[2], constant MetalParams &p, float h) {
    float k1[6], xm[6], k2[6];
    plant_deriv_m(x, u, p, k1);
    for (int i = 0; i < 6; i++) xm[i] = x[i] + 0.5f * h * k1[i];
    xm[2] = max(0.0f, xm[2]);
    xm[3] = clamp_f(xm[3], p.a_min, 3.0f);
    xm[5] = sat_f(xm[5], p.k_lim);
    plant_deriv_m(xm, u, p, k2);
    x[0] += h * k2[0];
    x[1] += h * k2[1];
    x[2] = max(0.0f, x[2] + h * k2[2]);
    x[3] = clamp_f(x[3] + h * k2[3], p.a_min, 3.0f);
    x[4] += h * k2[4];
    x[5] = sat_f(x[5] + h * k2[5], p.k_lim);
    if (x[2] == 0.0f && x[3] < 0.0f) x[3] = 0.0f;
}

inline void shaped_act_step_m(const thread float u[2], float prev_w, const thread float b[2], float tau, float dt, thread float end_b[2], thread float avg_b[2]) {
    if (tau <= 1e-6f) {
        end_b[0] = u[0]; end_b[1] = u[1];
        avg_b[0] = u[0]; avg_b[1] = 0.5f * (prev_w + u[1]);
        return;
    }
    float d = 1.0f - exp(-dt / tau);
    float r_end = 1.0f - d;
    float r_avg = (d * tau) / dt;
    end_b[0] = u[0] + (b[0] - u[0]) * r_end;
    end_b[1] = u[1] + (b[1] - u[1]) * r_end;
    avg_b[0] = u[0] + (b[0] - u[0]) * r_avg;
    avg_b[1] = u[1] + (b[1] - u[1]) * r_avg;
}

inline float sig_f(float z) {
    return 1.0f / (1.0f + exp(-clamp_f(z, -20.0f, 20.0f)));
}

inline bool is_dyn_obs_m(MetalObs o) {
    return (o.is_cut_in != 0) || (fabs(o.v_des) > 1e-4f) || (fabs(o.vx) > 1e-4f);
}

inline void step_coupled_branch_m(
    thread MetalObs *loc_obs, int n_obs, float pol, const thread float x_ego[6], constant MetalParams &p,
    device const float *rX, device const float *rY, device const float *rTh, device const float *rK,
    float h, thread float *sr_out
) {
    float ego_s = x_ego[0], ego_l = x_ego[1], ego_v = x_ego[2];
    float snap_s[16], snap_l[16], snap_vx[16], snap_len[16];
    for (int i = 0; i < n_obs; i++) {
        snap_s[i] = loc_obs[i].s;
        snap_l[i] = loc_obs[i].l;
        snap_vx[i] = loc_obs[i].vx;
        snap_len[i] = loc_obs[i].len;
        sr_out[i] = 0.0f;
    }
    for (int i = 0; i < n_obs; i++) {
        MetalObs o = loc_obs[i];
        if (!is_dyn_obs_m(o)) continue;
        float s_o = snap_s[i], l_o = snap_l[i], vx_o = snap_vx[i], len_o = snap_len[i];
        float a_cmd = clamp_f(1.4f * (o.v_des - vx_o), -3.5f, 2.0f);
        float dl_ego = fabs(ego_l - l_o);
        if (dl_ego < 2.6f) {
            float ds = ego_s - s_o - 4.3f;
            if (ds > 0.0f && ds < 22.0f) {
                float dv = vx_o - ego_v;
                float s_star = 2.2f + (0.65f + 0.85f * pol) * vx_o + max(0.0f, vx_o * dv) / 3.5f;
                if (ds < s_star) {
                    float lat_ov = sig_f(3.2f * (1.85f - dl_ego));
                    float ratio = s_star / max(0.8f, ds);
                    a_cmd = min(a_cmd, -lat_ov * (0.35f + 0.65f * pol) * 3.8f * min(2.2f, ratio * ratio - 1.0f));
                }
            }
        }
        for (int j = 0; j < n_obs; j++) {
            if (j == i) continue;
            if (fabs(snap_l[j] - l_o) < 1.85f) {
                float ds_k = snap_s[j] - s_o - (0.5f * (snap_len[j] + len_o) + 0.3f);
                if (ds_k > 0.0f && ds_k < 22.0f) {
                    float dv_k = vx_o - snap_vx[j];
                    float s_star_k = 2.2f + 1.15f * vx_o + max(0.0f, vx_o * dv_k) / 3.5f;
                    if (ds_k < s_star_k) {
                        float ratio_k = s_star_k / max(0.8f, ds_k);
                        a_cmd = min(a_cmd, -3.4f * min(2.2f, ratio_k * ratio_k - 1.0f));
                    }
                }
            }
        }
        a_cmd = clamp_f(a_cmd, -5.5f, 2.0f);
        float vx_next = clamp_f(vx_o + a_cmd * h, 0.0f, max(o.v_des, 14.0f));
        float s_next = s_o + 0.5f * (vx_o + vx_next) * h;
        float vy = 0.0f, abort_pen = 0.0f;
        if (o.is_cut_in != 0) {
            float rel_s = ego_s - s_o;
            float alpha_s = sig_f(0.8f * (rel_s + 5.0f)) * sig_f(0.8f * (7.0f - rel_s));
            float alpha_l = sig_f(2.4f * (1.55f - fabs(ego_l - o.target_l)));
            float alpha_v = sig_f(1.5f * (ego_v - vx_o + 0.8f));
            float yield_blend = clamp_f(pol * alpha_s * alpha_l * alpha_v, 0.0f, 1.0f);
            float go_win = sig_f(0.35f * (40.0f - (s_o - ego_s))) * sig_f(0.5f * ((s_o - ego_s) + 6.0f));
            float vy_go = clamp_f(0.85f * (o.target_l - l_o), -1.05f, 1.05f) * go_win;
            float vy_back = clamp_f(0.85f * (o.origin_l - l_o), -0.95f, 0.95f);
            vy = (1.0f - yield_blend) * vy_go + yield_blend * vy_back;
            abort_pen = yield_blend * fabs(o.target_l - l_o);
        }
        float l_next = clamp_f(l_o + vy * h, -3.4f, 3.4f);
        float yaw_rel = fabs(vy) > 1e-4f ? clamp_f(atan2(vy, max(2.5f, vx_next)), -0.32f, 0.32f) : 0.0f;
        float owx, owy, oyaw;
        road_f2w_m(s_next, l_next, yaw_rel, p, rX, rY, rTh, rK, owx, owy, oyaw);
        o.s = s_next; o.l = l_next; o.vx = vx_next; o.vy = vy;
        o.wx = owx; o.wy = owy; o.bx = cos(oyaw); o.by = sin(oyaw);
        loc_obs[i] = o;
        float brk_ex = max(0.0f, -a_cmd - 0.4f);
        sr_out[i] = 0.28f * brk_ex * brk_ex + 0.35f * abort_pen * abort_pen;
    }
}

inline void clearance_m_coupled(
    const thread float x[6], constant MetalParams &p,
    device const float *rX, device const float *rY, device const float *rTh, device const float *rK,
    thread const MetalObs *loc_obs_y, thread const MetalObs *loc_obs_a, int n_obs,
    thread float &mg, thread float &mc, thread float &ml, thread float &mr, thread float &force, thread float &cvar_rate
) {
    float s = x[0], l = x[1], v = x[2], e = x[4], k = x[5];
    float rx, ry, yaw;
    road_f2w_m(s, l, e, p, rX, rY, rTh, rK, rx, ry, yaw);
    float c = cos(yaw), sn = sin(yaw);
    mg = 99.0f; ml = 99.0f; mr = 99.0f; force = 0.0f; cvar_rate = 0.0f;
    for (int i = 0; i < n_obs; i++) {
        MetalObs oy = loc_obs_y[i];
        if (is_dyn_obs_m(oy)) {
            MetalObs oa = loc_obs_a[i];
            float wy = oy.w_yield, wa = oy.w_assert;
            float d_y = obb_gap_m(rx, ry, yaw, oy);
            float d_a = obb_gap_m(rx, ry, yaw, oa);
            if (wy >= 0.15f && d_y < mg) mg = d_y;
            if (wa >= 0.15f && d_a < mg) mg = d_a;
            if (wy < 0.15f && wa < 0.15f) mg = min(mg, min(d_y, d_a));
            if (d_y <= 2.2f) force += wy * obs_feedback_m(oy, l, rx, ry, c, sn, v, k, p.hard, p.obs_span, p.delay);
            if (d_a <= 2.2f) force += wa * obs_feedback_m(oa, l, rx, ry, c, sn, v, k, p.hard, p.obs_span, p.delay);
            float tg = (p.hard + 0.45f) - d_a;
            if (tg > 0.0f) cvar_rate += 1.6f * wa * tg * tg;
        } else {
            float d = obb_gap_m(rx, ry, yaw, oy);
            if (d < mg) mg = d;
            if (d <= 2.2f) force += obs_feedback_m(oy, l, rx, ry, c, sn, v, k, p.hard, p.obs_span, p.delay);
        }
    }
    for (int corner = 0; corner < 4; corner++) {
        float h_off = corner < 2 ? P_FRONT : -R_REAR;
        float z_off = (corner & 1) ? H_WID : -H_WID;
        float L_val = (p.is_straight || p.n_road_pts < 2) ? (ry + h_off * sn + z_off * c) : l;
        if (!(p.is_straight || p.n_road_pts < 2)) {
            float cx = rx + h_off * c - z_off * sn, cy = ry + h_off * sn + z_off * c, st = s + h_off;
            for (int it = 0; it < 3; it++) {
                float fx, fy, fth, ftx, fty, fnx, fny, fk;
                road_sample_m(st, p, rX, rY, rTh, rK, fx, fy, fth, ftx, fty, fnx, fny, fk);
                float ddx = cx - fx, ddy = cy - fy;
                L_val = ddx * fnx + ddy * fny;
                st += clamp_f((ddx * ftx + ddy * fty) / max(0.15f, 1.0f - L_val * fk), -2.0f, 2.0f);
            }
        }
        float right = L_val - AD_ROAD_L_MIN, left = AD_ROAD_L_MAX - L_val;
        mr = min(mr, right); ml = min(ml, left);
        force += (h_off > 0.0f ? 1.0f : 0.35f) * (risk_m(right, p.curb_span, v, k, p.hard, p.delay) - risk_m(left, p.curb_span, v, k, p.hard, p.delay));
    }
    mc = min(ml, mr);
}

inline void clearance_m(
    const thread float x[6], float elapsed, constant MetalParams &p,
    device const float *rX, device const float *rY, device const float *rTh, device const float *rK,
    device const MetalObs *obs,
    thread float &mg, thread float &mc, thread float &ml, thread float &mr, thread float &force
) {
    float s = x[0], l = x[1], v = x[2], e = x[4], k = x[5];
    float rx, ry, yaw;
    road_f2w_m(s, l, e, p, rX, rY, rTh, rK, rx, ry, yaw);
    float c = cos(yaw), sn = sin(yaw);
    mg = 99.0f; ml = 99.0f; mr = 99.0f; force = 0.0f;

    for (int i = 0; i < p.n_obs; i++) {
        MetalObs oi = obs[i];
        if (elapsed > 1e-6f && (fabs(oi.vx) > 1e-4f || fabs(oi.vy) > 1e-4f)) {
            float st_o = oi.s + oi.vx * elapsed;
            float lt_o = oi.l;
            if (fabs(oi.vy) > 1e-4f) {
                float dl_max = fabs(oi.vy) * elapsed;
                lt_o = oi.l + clamp_f(oi.target_l - oi.l, -dl_max, dl_max);
            }
            float yaw_rel = (fabs(oi.vy) > 1e-4f && fabs(oi.target_l - lt_o) > 0.05f)
                ? clamp_f(atan2(oi.vy, max(2.5f, oi.vx)), -0.32f, 0.32f)
                : 0.0f;
            float owx, owy, oyaw;
            road_f2w_m(st_o, lt_o, yaw_rel, p, rX, rY, rTh, rK, owx, owy, oyaw);
            oi.wx = owx; oi.wy = owy; oi.bx = cos(oyaw); oi.by = sin(oyaw);
            oi.s = st_o; oi.l = lt_o;
        }
        float d = obb_gap_m(rx, ry, yaw, oi);
        if (d < mg) mg = d;
        if (d <= 2.2f) {
            force += obs_feedback_m(oi, l, rx, ry, c, sn, v, k, p.hard, p.obs_span, p.delay);
        }
    }

    for (int corner = 0; corner < 4; corner++) {
        float h_off = corner < 2 ? P_FRONT : -R_REAR;
        float z_off = (corner & 1) ? H_WID : -H_WID;
        float L_val;
        if (p.is_straight || p.n_road_pts < 2) {
            L_val = ry + h_off * sn + z_off * c;
        } else {
            float cx = rx + h_off * c - z_off * sn;
            float cy = ry + h_off * sn + z_off * c;
            float st = s + h_off;
            L_val = 0.0f;
            for (int it = 0; it < 3; it++) {
                float fx, fy, fth, ftx, fty, fnx, fny, fk;
                road_sample_m(st, p, rX, rY, rTh, rK, fx, fy, fth, ftx, fty, fnx, fny, fk);
                float ddx = cx - fx, ddy = cy - fy;
                L_val = ddx * fnx + ddy * fny;
                st += clamp_f((ddx * ftx + ddy * fty) / max(0.15f, 1.0f - L_val * fk), -2.0f, 2.0f);
            }
        }
        float right = L_val - AD_ROAD_L_MIN;
        float left = AD_ROAD_L_MAX - L_val;
        mr = min(mr, right);
        ml = min(ml, left);
        force += (h_off > 0.0f ? 1.0f : 0.35f) * (risk_m(right, p.curb_span, v, k, p.hard, p.delay) - risk_m(left, p.curb_span, v, k, p.hard, p.delay));
    }
    mc = min(ml, mr);
}

inline void forward_m(
    const thread float x[6], const thread float b[2], float w, float lf, float h,
    float pre_rem, float end_s_use, float geo_force,
    constant MetalParams &p,
    const thread float c_arr[9],
    float evL, float evP_L, float evM_L, float lim_pol,
    thread float u_out[2], thread float &lf_next_out, thread float &limit_out
) {
    float s = x[0], l = x[1], v = x[2], a = x[3], e = x[4], k = x[5];
    float kr = eval_road_k(s, p);
    float tau = p.tau, eps = p.eps, G = p.c5_slew;
    float tau_ret = c_arr[0], tau_lead = c_arr[1], alpha_lam = c_arr[3];
    bool pre_active = (pre_rem > 0.01f && v < 0.45f);

    float lf_next = pre_active ? evL : step_ref_delay_f(lf, evL, tau_ret, h);
    float L = lf_next;
    float E = 0.0f;
    if (!pre_active) {
        float hold_ratio = min(1.0f, 0.5f / max(0.12f, tau_ret));
        E = atan((evP_L - evM_L) / 5.0f) * 0.25f * (0.4f + 0.6f * hold_ratio);
    }

    float kr_p = eval_road_k(s + clamp_f((0.46f * tau_lead + tau) * v, 0.5f, 2.4f), p);
    float kr_use = fabs(kr_p) > fabs(kr) ? (0.45f * kr + 0.55f * kr_p) : kr;
    float K = clamp_f(kr_use / max(0.35f, 1.0f - kr_use * l), -p.k_lim, p.k_lim);

    float v_ratio = clamp_f(v / max(2.0f, p.v_cruise), 0.15f, 1.0f);
    float rate = (0.20f + 0.08f * (1.0f - v_ratio)) * (p.lam / 1.65f) * alpha_lam;
    float lam = (4.2f + 0.8f * (1.0f - v_ratio)) * (0.85f + 0.15f * alpha_lam);
    float dk = k - K + tau * b[1] + w * 0.06f;
    float de = e - E;
    float dl = l - L;
    float b3_igo = clamp_f(p.c4_sat * c_arr[6], p.c4_sat, eps);
    float m_cap = min(1.0f, 0.65f * (1.0f - v_ratio) + 2.4f * fabs(kr_use) + 0.32f * fabs(dl));
    float dyn_cap = p.c4_sat + (eps - p.c4_sat) * m_cap;
    float cap = pre_active ? eps : min(eps, max(b3_igo, dyn_cap));

    float x1 = rate * rate * dl, x2 = 1.73f * rate * de / 3.0f, x3 = dk / 3.0f;
    float y1 = x1 + 2.0f * x2 + x3, y2 = x2 + x3, y3 = x3;
    float s1 = sat_c2_f(lam * y1, lam * rate * 0.95f * c_arr[4]);
    float s2 = sat_c2_f(lam * y2 + s1, lam * 0.17f * c_arr[5]);
    float fb = -sat_c2_f(lam * y3 + s2, cap);

    if (pre_active && fabs(dl) > 0.25f) {
        float sgn_le = dl >= 0.0f ? 1.0f : -1.0f;
        float k_des_pre = clamp_f(-sgn_le * min(p.k_lim, 0.12f + 0.08f * fabs(dl)), -p.k_lim, p.k_lim);
        fb = sat_c2_f(3.5f * (k_des_pre - k), eps);
    }
    float denom = max(0.3f, 1.0f - kr * l);
    float ff = sat_c2_f((eval_road_k(s + 0.5f, p) - eval_road_k(s - 0.5f, p)) * v / (denom * denom * denom), eps * 0.88f);
    float barrier = sat_c2_f(0.0035f * geo_force, 0.022f) * min(1.0f, v / 6.0f);
    float goal = pre_active ? fb : (ff + fb + barrier);

    float limit = lim_pol, j_cmd = 0.0f;
    if (!pre_active) {
        float gamma_dec = c_arr[8];
        if (gamma_dec > 0.02f) {
            float k_gap = fabs(fb) / max(0.04f, eps);
            limit = min(limit, p.v_cruise / (1.0f + gamma_dec * k_gap * k_gap));
        }
        float k_pred = max(fabs(k), fabs(k + w * (h + tau + 0.08f)));
        if (k_pred > 0.004f) {
            limit = min(limit, sqrt(0.92f * p.ay_max / k_pred));
        }
        float err = limit - v - tau * a;
        float gain_v = 2.1f + 1.6f * (1.0f - v_ratio);
        float demand = sat_c2_f(gain_v * err, err < 0.0f ? -p.a_min : 3.0f);
        j_cmd = 4.6f * (demand - a - b[0] * tau);
        if (a < 0.0f && v - limit < a * a / (2.0f * p.j_max) + 0.05f) {
            j_cmd = max(j_cmd, -a * 7.0f);
        }
        j_cmd = sat_c2_f(j_cmd, j_cmd < 0.0f ? p.j_brk : p.j_max);
    } else {
        j_cmd = v <= 0.0f ? min(p.j_max, -a / h) : -p.j_brk;
    }
    j_cmd = clamp_f(j_cmd, (p.a_min - a) / h, (3.0f - a) / h);

    float dt_a = h + tau + 0.12f;
    float vf = max(v, v + dt_a * a + 0.5f * max(0.0f, j_cmd) * dt_a * dt_a);
    float bound = max(0.0f, min(p.k_lim - 1e-4f, 0.935f * p.ay_max / max(0.1f, vf * vf)));
    float dt_s = h + tau + 0.035f;
    float stop = G * dt_s;
    float dt_sm = max(0.06f, dt_s);
    float d_hi = bound - k;
    float r_hi = clamp_f(d_hi > 0.0f ? (sqrt(stop * stop + 2.0f * G * d_hi) - stop) : (d_hi / dt_sm), -eps, eps);
    float d_lo = bound + k;
    float r_lo = clamp_f(d_lo > 0.0f ? (sqrt(stop * stop + 2.0f * G * d_lo) - stop) : (d_lo / dt_sm), -eps, eps);

    goal = clamp_f(goal, -min(eps, r_lo), min(eps, r_hi));
    float dw = sat_c2_f(goal - w, G * h);
    u_out[0] = j_cmd;
    u_out[1] = w + dw;
    lf_next_out = lf_next;
    limit_out = limit;
}

kernel void metal_batch_rollout(
    constant MetalParams &p [[buffer(0)]],
    device const float *rX [[buffer(1)]],
    device const float *rY [[buffer(2)]],
    device const float *rTh [[buffer(3)]],
    device const float *rK [[buffer(4)]],
    device const MetalObs *obs [[buffer(5)]],
    device const float *rg_vcap [[buffer(6)]],
    device const float *batch_l [[buffer(7)]],
    device const float *batch_vk [[buffer(8)]],
    device const float *batch_c [[buffer(9)]],
    device MetalOut *batch_out [[buffer(10)]],
    device float *batch_traj [[buffer(11)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((int)gid >= p.n_batch) return;

    device const float *l_arr = batch_l + gid * (uint)p.M;
    device const float *v_knot = batch_vk + gid * (uint)p.M;
    float c_arr[9];
    for (int d = 0; d < 9; d++) c_arr[d] = batch_c[gid * 9u + (uint)d];

    float x[6];
    for (int j = 0; j < 6; j++) x[j] = p.x0[j];
    float w = p.w0, b[2] = { p.b0[0], p.b0[1] }, lf = p.lf0;
    float pre_rem = p.t_pre_use < 0.0f ? c_arr[7] : p.t_pre_use;
    float elapsed = 0.0f;

    float mg = 99.0f, mc = 99.0f, peak = 0.0f, tv = 0.0f;
    float lat_travel = 0.0f, hard_loss = 0.0f;
    float t_obs = 0.0f, t_edge = 0.0f, l2_clear = 0.0f, ay_int = 0.0f, rturn_int = 0.0f, v_loss_int = 0.0f, t_resp = 0.0f;
    bool coupled_on = (p.game_mode == 1 && p.n_obs > 0 && p.n_obs <= 16);
    MetalObs loc_obs_y[16];
    MetalObs loc_obs_a[16];
    if (coupled_on) {
        for (int oi = 0; oi < p.n_obs; oi++) {
            loc_obs_y[oi] = obs[oi];
            loc_obs_a[oi] = obs[oi];
        }
    }
    int reason = 0, has_fail = 0, has_first = 0;
    float first_limit = 0.0f;

    MetalOut o;
    o.has_fail = 0;
    o.mg_s = x[0]; o.mg_t = 0.0f; o.mg_l = x[1]; o.mg_v = x[2];
    o.mc_s = x[0]; o.mc_t = 0.0f; o.mc_l = x[1]; o.mc_v = x[2]; o.mc_side = 0;
    o.ay_s = x[0]; o.ay_t = 0.0f; o.ay_l = x[1]; o.ay_v = x[2]; o.ay_k = x[5];

    float obs_pref = p.hard + min(p.obs_span, 0.48f);
    float curb_pref = p.hard + 0.28f;
    float hard_chk = p.hard + 0.02f;
    float ay_chk = p.ay_max * 0.975f;
    float ay_m = max(1.0f, p.ay_max);

    int n_pts = 0, n_traj = 0;
    float s_hist_20[20];
    device float *traj_dst = batch_traj + gid * (uint)(p.traj_stride * 4);

    for (int i = 0; i < 320; i++) {
        float s = x[0], l = x[1], v = x[2], e = x[4], k = x[5];
        float g_mg, g_mc, g_ml, g_mr, g_force, g_cvar = 0.0f;
        if (coupled_on) clearance_m_coupled(x, p, rX, rY, rTh, rK, loc_obs_y, loc_obs_a, p.n_obs, g_mg, g_mc, g_ml, g_mr, g_force, g_cvar);
        else clearance_m(x, elapsed, p, rX, rY, rTh, rK, obs, g_mg, g_mc, g_ml, g_mr, g_force);

        if (g_mg < mg) { mg = g_mg; o.mg_s = s; o.mg_t = elapsed; o.mg_l = l; o.mg_v = v; }
        if (g_mc < mc) { mc = g_mc; o.mc_s = s; o.mc_t = elapsed; o.mc_l = l; o.mc_v = v; o.mc_side = (g_mr <= g_ml ? 1 : -1); }
        float ay = v * v * fabs(k);
        if (ay > peak) { peak = ay; o.ay_s = s; o.ay_t = elapsed; o.ay_l = l; o.ay_v = v; o.ay_k = k; }

        if (n_traj < p.traj_stride && (i % 3 == 0 || s >= p.end_s)) {
            traj_dst[n_traj * 4 + 0] = s;
            traj_dst[n_traj * 4 + 1] = l;
            traj_dst[n_traj * 4 + 2] = v;
            traj_dst[n_traj * 4 + 3] = elapsed;
            n_traj++;
        }
        float s_prev20 = s_hist_20[i % 20];
        s_hist_20[i % 20] = s;
        n_pts++;

        if (!isfinite(s + l + v + x[3] + e + k)) { reason = 1; break; }
        if (fabs(k) > p.k_lim + 1e-7f && !reason) reason = 2;
        if (peak > ay_chk && !reason) reason = 3;
        if ((g_mg <= hard_chk || g_mc <= hard_chk) && !reason) reason = (g_mg <= hard_chk ? 4 : 5);
        if (!has_fail && reason) {
            has_fail = 1;
            o.fail_s = s; o.fail_t = elapsed; o.fail_l = l; o.fail_v = v; o.fail_e = e; o.fail_k = k;
            o.fail_mg = g_mg; o.fail_mc = g_mc; o.fail_ay = ay;
        }
        if (s >= p.end_s) break;
        if (p.horizon_mode == 1 && p.fixed_t_plan > 0.5f && elapsed >= p.fixed_t_plan) break;

        if (elapsed > (p.t_pre_use < 0.0f ? c_arr[7] : p.t_pre_use) + 1.2f && i >= 20 && v < 0.10f && fabs(w) < 0.03f && (s - s_prev20 < 0.18f) && (p.end_s - s > 1.0f)) {
            reason = 9;
            if (!has_fail) {
                has_fail = 1;
                o.fail_s = s; o.fail_t = elapsed; o.fail_l = l; o.fail_v = v; o.fail_e = e; o.fail_k = k;
                o.fail_mg = g_mg; o.fail_mc = g_mc; o.fail_ay = ay;
            }
            break;
        }

        float mesh;
        if (pre_rem > 0.01f) mesh = 0.06f;
        else mesh = min(((g_mg < 1.5f || g_mc < 0.4f) ? 0.55f : 1.05f) / max(1.5f, v), 0.12f);
        float h = (p.tc_ms >= 20.0f) ? (p.tc_ms * 0.001f) : mesh;

        float dO = max(0.0f, obs_pref - g_mg);
        float dC = max(0.0f, curb_pref - g_mc);
        float hO = g_mg <= p.hard ? 900.0f * (p.hard - g_mg + 0.08f) * (p.hard - g_mg + 0.08f) : 0.0f;
        float hC = g_mc <= p.hard ? 1000.0f * (p.hard - g_mc + 0.08f) * (p.hard - g_mc + 0.08f) : 0.0f;
        t_obs += h * 26.0f * dO * dO;
        t_edge += h * 34.0f * dC * dC;
        hard_loss += h * (hO + hC);
        l2_clear += h * (s < p.last_vis_s ? 0.04f : 1.0f) * l * l;
        lat_travel += h * fabs(v * sin(e));
        ay_int += h * (ay / ay_m) * (ay / ay_m);
        float rt_pen = max(0.0f, (AD_RIGHT_TURN_DIV_L + 0.35f) - l);
        rturn_int += h * rt_pen * rt_pen;
        float v_des = eval_road_v_m(s, p.rg_s0, p.rg_gds, p.rg_n, rg_vcap);
        float v_def = max(0.0f, v_des - v);
        v_loss_int += h * (v_def * v_def) / max(9.0f, v_des * v_des);

        bool pre_active = (pre_rem > 0.01f && v < 0.45f);
        float lead_base = max(1.8f, c_arr[1] * max(3.0f, v));
        float lead = min((pre_active && lead_base < 6.2f) ? 6.2f : lead_base, max(0.0f, p.end_s - s));
        float evL, tmpV, evP_L = 0.0f, evM_L = 0.0f, lim_pol = 0.0f;
        eval_policy_m(s + lead, p.k0, p.M, l_arr, v_knot, p.rg_s0, p.rg_gds, p.rg_n, rg_vcap, evL, tmpV);
        if (!pre_active) {
            eval_policy_m(min(p.end_s, s + lead + 2.5f), p.k0, p.M, l_arr, v_knot, p.rg_s0, p.rg_gds, p.rg_n, rg_vcap, evP_L, tmpV);
            eval_policy_m(max(s, s + lead - 2.5f), p.k0, p.M, l_arr, v_knot, p.rg_s0, p.rg_gds, p.rg_n, rg_vcap, evM_L, tmpV);
            eval_policy_m(s + v * (c_arr[2] + p.tau + p.delay), p.k0, p.M, l_arr, v_knot, p.rg_s0, p.rg_gds, p.rg_n, rg_vcap, tmpV, lim_pol);
        }

        if (coupled_on) {
            float sr_y[16], sr_a[16];
            step_coupled_branch_m(loc_obs_y, p.n_obs, 0.85f, x, p, rX, rY, rTh, rK, h, sr_y);
            step_coupled_branch_m(loc_obs_a, p.n_obs, 0.05f, x, p, rX, rY, rTh, rK, h, sr_a);
            float soc_sum = g_cvar;
            for (int oi = 0; oi < p.n_obs; oi++) {
                soc_sum += loc_obs_y[oi].w_yield * sr_y[oi] + loc_obs_y[oi].w_assert * sr_a[oi];
            }
            t_resp += h * soc_sum / (1.0f + 0.20f * elapsed * elapsed);
        }
        float u[2], lf_next, lim_val;
        forward_m(x, b, w, lf, h, pre_rem, p.end_s, g_force, p, c_arr, evL, evP_L, evM_L, lim_pol, u, lf_next, lim_val);
        if (!has_first) { has_first = 1; first_limit = lim_val; }
        tv += fabs(u[1] - w);

        float bn[2], mean[2];
        shaped_act_step_m(u, w, b, p.tau, h, bn, mean);
        float u_real[2] = { mean[0] * p.gain_sc, mean[1] * p.gain_sc + p.act_bias };
        step_plant_rk2_m(x, u_real, p, h);
        b[0] = bn[0]; b[1] = bn[1]; w = u[1]; lf = lf_next;
        pre_rem = max(0.0f, pre_rem - h);
        elapsed += h;
    }

    if (n_traj < p.traj_stride) {
        traj_dst[n_traj * 4 + 0] = x[0];
        traj_dst[n_traj * 4 + 1] = x[1];
        traj_dst[n_traj * 4 + 2] = x[2];
        traj_dst[n_traj * 4 + 3] = elapsed;
        n_traj++;
    }

    bool reached_time = (p.horizon_mode == 1 && p.fixed_t_plan > 0.5f && elapsed >= p.fixed_t_plan);
    if (!reached_time && x[0] < p.end_s && !reason) reason = 10;

    /* Route-2 terminal evaluation on GPU */
    float end_clear = x[0] >= p.last_vis_s ? 1.0f : 0.05f;
    float l_nom = (x[1] >= 1.25f) ? 2.5f : 0.0f;

    float term_cost = 0.0f, j_tail = 0.0f, v_res = 0.0f, b_brake = 0.0f;
    int brake_safe = 1;
    float brake_mg = mg, tail_mg = mg;
    float ly1 = 0.0f, ly2 = 0.0f, ly3 = 0.0f, lvlat = 0.0f, lvlon = 0.0f;

    if (p.term_mode == 0) {
        term_cost = 0.58f * end_clear * x[1] * x[1];
    } else if (p.term_mode == 1) {
        float vr = eval_road_v_m(x[0], p.rg_s0, p.rg_gds, p.rg_n, rg_vcap);
        float kr = eval_road_k(x[0], p);
        float dl = x[1] - l_nom;
        float dk = x[5] - kr / max(0.35f, 1.0f - kr * x[1]);
        float vd = max(0.0f, vr - x[2]) / max(3.0f, vr);
        term_cost = max(0.05f, end_clear) * 0.85f * dl * dl + 6.0f * x[4] * x[4] + 120.0f * dk * dk + 1.20f * vd * vd + 0.08f * x[3] * x[3];
    } else {
        /* Mode 3: Layer 1 jerk-limited braking feasibility gate (continues dual belief branches when coupled) */
        if (p.term_mode == 3 && x[2] > 0.15f) {
            float xb[6]; for (int j = 0; j < 6; j++) xb[j] = x[j];
            float wb = w, bb[2] = { b[0], b[1] }, t_loc = 0.0f;
            float bmg = 99.0f, bmc = 99.0f, bay = 0.0f;
            float dt_b = 0.05f;
            MetalObs brk_y[16], brk_a[16];
            if (coupled_on) {
                for (int oi = 0; oi < p.n_obs; oi++) { brk_y[oi] = loc_obs_y[oi]; brk_a[oi] = loc_obs_a[oi]; }
            }
            for (int it = 0; it < 140; it++) {
                float gm, gc, gl, gr, gf, gcvar = 0.0f;
                if (coupled_on) clearance_m_coupled(xb, p, rX, rY, rTh, rK, brk_y, brk_a, p.n_obs, gm, gc, gl, gr, gf, gcvar);
                else clearance_m(xb, elapsed + t_loc, p, rX, rY, rTh, rK, obs, gm, gc, gl, gr, gf);
                bmg = min(bmg, gm); bmc = min(bmc, gc);
                bay = max(bay, xb[2] * xb[2] * fabs(xb[5]));
                if (xb[2] <= 1e-3f) break;
                if (coupled_on) {
                    float sr_tmp[16];
                    step_coupled_branch_m(brk_y, p.n_obs, 0.85f, xb, p, rX, rY, rTh, rK, dt_b, sr_tmp);
                    step_coupled_branch_m(brk_a, p.n_obs, 0.05f, xb, p, rX, rY, rTh, rK, dt_b, sr_tmp);
                }
                float krb = eval_road_k(xb[0], p);
                float keq = clamp_f(krb / max(0.35f, 1.0f - krb * xb[1]), -p.k_lim, p.k_lim);
                float wdes = sat_c2_f(3.2f * (keq - xb[5]) - 0.6f * xb[4] + 0.002f * gf, p.eps * 0.8f);
                float dw = sat_c2_f(wdes - wb, p.c5_slew * dt_b);
                float jb = clamp_f(-p.j_brk, (p.a_min - xb[3]) / dt_b, (3.0f - xb[3]) / dt_b);
                float ub[2] = { jb, wb + dw };
                float bnb[2], mb[2];
                shaped_act_step_m(ub, wb, bb, p.tau, dt_b, bnb, mb);
                float urb[2] = { mb[0] * p.gain_sc, mb[1] * p.gain_sc + p.act_bias };
                step_plant_rk2_m(xb, urb, p, dt_b);
                bb[0] = bnb[0]; bb[1] = bnb[1]; wb = ub[1]; t_loc += dt_b;
            }
            brake_mg = bmg;
            float hchk = p.hard + 0.015f;
            float ay_lim = p.ay_max * 1.05f;
            bool sok = xb[2] <= 0.10f;
            bool kok = fabs(xb[5]) <= p.k_lim + 1e-5f;
            brake_safe = (sok && kok && bmg > hchk && bmc > hchk && bay <= ay_lim) ? 1 : 0;
            if (brake_safe) {
                b_brake = 0.0f;
            } else {
                float gv = max(0.0f, hchk - bmg);
                float cv = max(0.0f, hchk - bmc);
                float av = max(0.0f, bay - ay_lim) / max(1.0f, p.ay_max);
                float vv = !sok ? max(0.0f, xb[2] - 0.10f) / max(1.0f, p.v_cruise) : 0.0f;
                float kv = !kok ? max(0.0f, fabs(xb[5]) - p.k_lim) / max(0.05f, p.k_lim) : 0.0f;
                b_brake = gv + cv + av + vv + kv;
            }
        }
        /* Layer 2: Frozen nominal rollout (NOMINAL_C, continues dual belief branches when coupled) */
        float t_tail = clamp_f(p.term_tail_sec, 0.5f, 4.0f);
        float beta = max(0.0f, p.term_beta);
        float xt[6]; for (int j = 0; j < 6; j++) xt[j] = x[j];
        float wt = w, bt[2] = { b[0], b[1] }, lft = lf, tau_loc = 0.0f;
        float nom_c[9]; for (int d = 0; d < 9; d++) nom_c[d] = NOMINAL_C[d];
        float s_tail_end = x[0] + max(35.0f, (p.v_cruise + 4.0f) * t_tail + 20.0f);
        tail_mg = 99.0f;
        MetalObs tail_y[16], tail_a[16];
        if (coupled_on) {
            for (int oi = 0; oi < p.n_obs; oi++) { tail_y[oi] = loc_obs_y[oi]; tail_a[oi] = loc_obs_a[oi]; }
        }
        for (int it = 0; it < 42; it++) {
            if (tau_loc >= t_tail - 1e-6f) break;
            float ht = min(0.10f, t_tail - tau_loc);
            float t_cur = elapsed + tau_loc;
            float disc = exp(-beta * tau_loc);
            float gm, gc, gl, gr, gf, gcvar = 0.0f;
            if (coupled_on) clearance_m_coupled(xt, p, rX, rY, rTh, rK, tail_y, tail_a, p.n_obs, gm, gc, gl, gr, gf, gcvar);
            else clearance_m(xt, t_cur, p, rX, rY, rTh, rK, obs, gm, gc, gl, gr, gf);
            tail_mg = min(tail_mg, gm);
            float ay = xt[2] * xt[2] * fabs(xt[5]);
            float dO = max(0.0f, obs_pref - gm), dC = max(0.0f, curb_pref - gc);
            float hO = gm <= p.hard ? 900.0f * (p.hard - gm + 0.08f) * (p.hard - gm + 0.08f) : 0.0f;
            float hC = gc <= p.hard ? 1000.0f * (p.hard - gc + 0.08f) * (p.hard - gc + 0.08f) : 0.0f;
            float k_loc = fabs(eval_road_k(xt[0], p));
            float v_des = min(p.v_cruise, k_loc > 0.002f ? sqrt(0.80f * p.ay_max / k_loc) : p.v_cruise);
            float vd = max(0.0f, v_des - xt[2]);
            float dl = xt[1] - l_nom;
            float rt_pen = max(0.0f, (AD_RIGHT_TURN_DIV_L + 0.35f) - xt[1]);
            j_tail += disc * ht * (
                26.0f * dO * dO + 34.0f * dC * dC + hO + hC
                + 0.35f * (ay / ay_m) * (ay / ay_m)
                + 2.4f * (vd * vd) / max(9.0f, v_des * v_des)
                + 0.24f * dl * dl + 2.4f * rt_pen * rt_pen
            );
            if (coupled_on) {
                float sr_y[16], sr_a[16];
                step_coupled_branch_m(tail_y, p.n_obs, 0.85f, xt, p, rX, rY, rTh, rK, ht, sr_y);
                step_coupled_branch_m(tail_a, p.n_obs, 0.05f, xt, p, rX, rY, rTh, rK, ht, sr_a);
                float soc_sum = gcvar;
                for (int oi = 0; oi < p.n_obs; oi++) soc_sum += tail_y[oi].w_yield * sr_y[oi] + tail_y[oi].w_assert * sr_a[oi];
                j_tail += disc * ht * soc_sum / (1.0f + 0.20f * t_cur * t_cur);
            }
            float ut[2], lfn, limt;
            forward_m(xt, bt, wt, lft, ht, 0.0f, s_tail_end, gf, p, nom_c, l_nom, l_nom, l_nom, v_des, ut, lfn, limt);
            j_tail += disc * 1.8f * fabs(ut[1] - wt);
            float bnt[2], mt[2];
            shaped_act_step_m(ut, wt, bt, p.tau, ht, bnt, mt);
            float urt[2] = { mt[0] * p.gain_sc, mt[1] * p.gain_sc + p.act_bias };
            step_plant_rk2_m(xt, urt, p, ht);
            bt[0] = bnt[0]; bt[1] = bnt[1]; wt = ut[1]; lft = lfn; tau_loc += ht;
        }
        /* Layer 3: Exact Closed-Form Continuous Lyapunov Solution (zero magic weights) */
        float kr_e = eval_road_k(xt[0], p);
        float vr_e = min(p.v_cruise, fabs(kr_e) > 0.002f ? sqrt(0.80f * p.ay_max / fabs(kr_e)) : p.v_cruise);
        float dl = xt[1] - l_nom;
        float de = xt[4];
        float dk = xt[5] - kr_e / max(0.35f, 1.0f - kr_e * xt[1]);
        float v_eff = max(1.5f, xt[2]);
        float vc2 = max(2.0f, p.v_cruise);
        float vr_lat = clamp_f(v_eff / vc2, 0.15f, 1.0f);
        float r_l = (0.20f + 0.08f * (1.0f - vr_lat)) * (p.lam / 1.65f) * NOMINAL_C[3];
        float lam_l = (4.2f + 0.8f * (1.0f - vr_lat)) * (0.85f + 0.15f * NOMINAL_C[3]);
        float a0 = lam_l * r_l * r_l, a1 = 1.73f * lam_l * r_l, a2 = lam_l;
        float q2 = 0.35f * (v_eff * v_eff * v_eff * v_eff) / max(1.0f, p.ay_max * p.ay_max);
        float p02 = 0.24f / (2.0f * a0);
        float delta = max(1e-6f, a1 * a2 - a0 * v_eff);
        float p12 = (a2 * (a2 * p02) + a0 * (0.5f * q2)) / delta;
        float p22 = (v_eff * (a2 * p02) + a1 * (0.5f * q2)) / delta;
        float p01 = (a0 * p22 + a2 * p02) / v_eff;
        float p00 = (a0 * p12 + a1 * p02) / v_eff;
        float p11 = (a1 * p22 + a2 * p12 - v_eff * p02) / v_eff;
        float q_lat = max(0.0f, p00 * dl * dl + p11 * de * de + p22 * dk * dk + 2.0f * (p01 * dl * de + p02 * dl * dk + p12 * de * dk));

        float vr_lon = clamp_f(max(0.0f, xt[2]) / vc2, 0.15f, 1.0f);
        float b0 = 4.6f * (2.1f + 1.6f * (1.0f - vr_lon)), b1 = 4.6f;
        float qv = 2.4f / max(9.0f, vr_e * vr_e);
        float pva = qv / (2.0f * b0);
        float paa = (0.08f + 2.0f * pva) / (2.0f * b1);
        float pvv = b0 * paa + b1 * pva;
        float dv = xt[2] - vr_e;
        float q_lon = max(0.0f, pvv * dv * dv + 2.0f * pva * dv * xt[3] + paa * xt[3] * xt[3]);

        lvlat = log(1.0f + q_lat);
        lvlon = log(1.0f + q_lon);
        v_res = log(1.0f + q_lat + q_lon);
        float x1 = r_l * r_l * dl, x2 = (1.73f / 3.0f) * r_l * de, x3 = dk / 3.0f;
        ly1 = x1 + 2.0f * x2 + x3; ly2 = x2 + x3; ly3 = x3;
        term_cost = j_tail + v_res;
    }

    o.valid = (reason == 0) ? 1 : 0;
    o.reason_code = reason;
    o.n_steps = n_pts;
    o.n_traj = n_traj;
    o.mg = mg; o.mc = mc; o.peak = peak; o.tv = tv;
    o.lat_travel = lat_travel; o.elapsed = elapsed; o.hard_loss = hard_loss;
    for (int j = 0; j < 6; j++) o.x_end[j] = x[j];
    o.first_limit = first_limit; o.has_first = has_first;
    o.t_obstacle = t_obs; o.t_edge = t_edge; o.t_l2_clear = l2_clear;
    o.t_ay_int = ay_int; o.t_rturn_int = rturn_int; o.t_v_loss_int = v_loss_int; o.t_response = t_resp;
    o.term_cost = term_cost; o.term_j_tail = j_tail; o.term_v_res = v_res; o.term_b_brake = b_brake;
    o.term_brake_safe = brake_safe; o.term_brake_mg = brake_mg; o.term_tail_mg = tail_mg;
    o.lyap_y1 = ly1; o.lyap_y2 = ly2; o.lyap_y3 = ly3; o.lyap_vlat = lvlat; o.lyap_vlon = lvlon;
    o.has_fail = has_fail;
    batch_out[gid] = o;
}
)MSL";

/* Persistent GPU state */
static id<MTLDevice> gDev = nil;
static id<MTLCommandQueue> gQueue = nil;
static id<MTLComputePipelineState> gPSO = nil;
static char gDevName[128] = "Unavailable";
static int gInitTried = 0;

static id<MTLBuffer> gBufParams = nil;
static id<MTLBuffer> gBufRX = nil, gBufRY = nil, gBufRTh = nil, gBufRK = nil;
static id<MTLBuffer> gBufObs = nil, gBufRg = nil;
static id<MTLBuffer> gBufL = nil, gBufV = nil, gBufC = nil;
static id<MTLBuffer> gBufOut = nil, gBufTraj = nil;
static int gCapRoad = 0, gCapObs = 0, gCapRg = 0, gCapBatch = 0, gCapM = 0, gCapStride = 0;

static id<MTLBuffer> ensure_buf(id<MTLBuffer> cur, size_t need_bytes) {
    if (need_bytes < 16) need_bytes = 16;
    if (cur && cur.length >= need_bytes) return cur;
    return [gDev newBufferWithLength:need_bytes options:MTLResourceStorageModeShared];
}

int metal_init(void) {
    if (gInitTried) return gPSO != nil ? 1 : 0;
    gInitTried = 1;
    @autoreleasepool {
        gDev = MTLCreateSystemDefaultDevice();
        if (!gDev) {
            snprintf(gDevName, sizeof(gDevName), "No Metal GPU Device");
            return 0;
        }
        snprintf(gDevName, sizeof(gDevName), "%s", gDev.name.UTF8String);
        NSError *err = nil;
        id<MTLLibrary> lib = [gDev newLibraryWithSource:kMetalRolloutMSL options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "[metal_rollout] MSL compile error: %s\n", err.localizedDescription.UTF8String);
            return 0;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"metal_batch_rollout"];
        if (!fn) return 0;
        gPSO = [gDev newComputePipelineStateWithFunction:fn error:&err];
        if (!gPSO) {
            fprintf(stderr, "[metal_rollout] PSO error: %s\n", err.localizedDescription.UTF8String);
            return 0;
        }
        gQueue = [gDev newCommandQueue];
        gBufParams = [gDev newBufferWithLength:sizeof(MetalParams) options:MTLResourceStorageModeShared];
    }
    return 1;
}

int metal_is_available(void) {
    return metal_init();
}

const char *metal_device_name(void) {
    metal_init();
    return gDevName;
}

int metal_batch_rollout(
    const MetalParams *params,
    const float *rX, const float *rY, const float *rTh, const float *rK,
    const MetalObs *obs,
    const float *rg_vcap,
    const float *batch_l, const float *batch_vk, const float *batch_c,
    MetalOut *batch_out,
    float *batch_traj
) {
    if (!metal_init() || !params || params->n_batch <= 0) return -1;
    @autoreleasepool {
        int n_batch = params->n_batch;
        int M = params->M;
        int n_road = params->n_road_pts > 0 ? params->n_road_pts : 1;
        int n_obs = params->n_obs > 0 ? params->n_obs : 1;
        int rg_n = params->rg_n > 0 ? params->rg_n : 1;
        int stride = params->traj_stride > 0 ? params->traj_stride : 32;

        gBufParams = ensure_buf(gBufParams, sizeof(MetalParams));
        memcpy(gBufParams.contents, params, sizeof(MetalParams));

        gBufRX = ensure_buf(gBufRX, (size_t)n_road * sizeof(float));
        gBufRY = ensure_buf(gBufRY, (size_t)n_road * sizeof(float));
        gBufRTh = ensure_buf(gBufRTh, (size_t)n_road * sizeof(float));
        gBufRK = ensure_buf(gBufRK, (size_t)n_road * sizeof(float));
        if (params->n_road_pts > 0 && rX && rY && rTh && rK) {
            size_t rb = (size_t)params->n_road_pts * sizeof(float);
            memcpy(gBufRX.contents, rX, rb);
            memcpy(gBufRY.contents, rY, rb);
            memcpy(gBufRTh.contents, rTh, rb);
            memcpy(gBufRK.contents, rK, rb);
        }
        gCapRoad = n_road;

        gBufObs = ensure_buf(gBufObs, (size_t)n_obs * sizeof(MetalObs));
        if (params->n_obs > 0 && obs) memcpy(gBufObs.contents, obs, (size_t)params->n_obs * sizeof(MetalObs));
        gCapObs = n_obs;

        gBufRg = ensure_buf(gBufRg, (size_t)rg_n * sizeof(float));
        if (params->rg_n > 0 && rg_vcap) memcpy(gBufRg.contents, rg_vcap, (size_t)params->rg_n * sizeof(float));
        gCapRg = rg_n;

        size_t lv_bytes = (size_t)n_batch * (size_t)M * sizeof(float);
        size_t c_bytes = (size_t)n_batch * 9u * sizeof(float);
        size_t out_bytes = (size_t)n_batch * sizeof(MetalOut);
        size_t tr_bytes = (size_t)n_batch * (size_t)stride * 4u * sizeof(float);

        gBufL = ensure_buf(gBufL, lv_bytes);
        gBufV = ensure_buf(gBufV, lv_bytes);
        gBufC = ensure_buf(gBufC, c_bytes);
        gBufOut = ensure_buf(gBufOut, out_bytes);
        gBufTraj = ensure_buf(gBufTraj, tr_bytes);
        gCapBatch = n_batch; gCapM = M; gCapStride = stride;

        memcpy(gBufL.contents, batch_l, lv_bytes);
        memcpy(gBufV.contents, batch_vk, lv_bytes);
        memcpy(gBufC.contents, batch_c, c_bytes);

        id<MTLCommandBuffer> cb = [gQueue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:gPSO];
        [enc setBuffer:gBufParams offset:0 atIndex:0];
        [enc setBuffer:gBufRX offset:0 atIndex:1];
        [enc setBuffer:gBufRY offset:0 atIndex:2];
        [enc setBuffer:gBufRTh offset:0 atIndex:3];
        [enc setBuffer:gBufRK offset:0 atIndex:4];
        [enc setBuffer:gBufObs offset:0 atIndex:5];
        [enc setBuffer:gBufRg offset:0 atIndex:6];
        [enc setBuffer:gBufL offset:0 atIndex:7];
        [enc setBuffer:gBufV offset:0 atIndex:8];
        [enc setBuffer:gBufC offset:0 atIndex:9];
        [enc setBuffer:gBufOut offset:0 atIndex:10];
        [enc setBuffer:gBufTraj offset:0 atIndex:11];

        NSUInteger tg = gPSO.threadExecutionWidth;
        if (tg == 0) tg = 32;
        if ((NSUInteger)n_batch < tg) tg = (NSUInteger)n_batch;
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n_batch, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        memcpy(batch_out, gBufOut.contents, out_bytes);
        if (batch_traj) memcpy(batch_traj, gBufTraj.contents, tr_bytes);
    }
    return 0;
}
