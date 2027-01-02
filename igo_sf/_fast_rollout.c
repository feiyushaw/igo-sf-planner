/*
 * Native C accelerator for IGO-SF fast_mode rollout + Route-2 terminal evaluation.
 * 1:1 IEEE-754 double port of MultiSatSolver.rollout(fast_mode=True) and terminal_eval.py.
 * Built with: clang -O3 -shared -fPIC _fast_rollout.c -o libfast_rollout.dylib -lm
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define VEH_LEN 4.0
#define VEH_WID 1.55
#define WHEELBASE 2.55
#define FRONT_OVERHANG 0.625
#define REAR_OVERHANG 0.825
#define P_FRONT (WHEELBASE + FRONT_OVERHANG)   /* 3.175 */
#define R_REAR REAR_OVERHANG                   /* 0.825 */
#define H_LEN (VEH_LEN * 0.5)                  /* 2.000 */
#define H_WID (VEH_WID * 0.5)                  /* 0.775 */
#define COM_OFF (H_LEN - R_REAR)               /* 1.175 */

#define AD_ROAD_L_MIN -3.75
#define AD_ROAD_L_MAX 3.75
#define AD_LANE_DIV_L 1.25
#define AD_RIGHT_TURN_DIV_L -1.25
#define KNOT_DS 10.5
#define TURN_ARC 46.0
#define SOLID_LENGTH 15.0
#define BAY_START 32.0
#define PAIR_BROAD_LIMIT 6.639813515760329

static const double GL_C[3] = {
    0.11270166537925831148,
    0.5,
    0.88729833462074168852
};
static const double GL_W[3] = {
    5.0 / 18.0,
    8.0 / 18.0,
    5.0 / 18.0
};

/* Response modes matching pair.py RESPONSE_MODES */
static const double RESP_MODES[6][4] = {
    { 2.5,  0.85,  0.04, 0.25 },
    { 0.0,  0.95,  0.00, 0.45 },
    {-1.3,  1.15, -0.08, 0.30 },
    {-3.8,  0.80,  0.03, 0.18 },
    { 0.6,  1.35, -0.14, 0.65 },
    {-0.6,  1.40,  0.15, 0.55 },
};

static const double NOMINAL_C[9] = {
    0.45, 0.65, 0.76, 1.05, 1.15, 1.15, 1.85, 0.0, 0.25
};

static inline double clamp_d(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline double sat_d(double v, double lim) {
    return clamp_d(v, -lim, lim);
}

static inline double sat_c2_d(double x, double b) {
    if (b <= 1e-9) return 0.0;
    double r = fabs(x);
    if (r <= 0.95 * b) return x;
    if (r >= 1.05 * b) return x >= 0.0 ? b : -b;
    double h = 0.10 * b;
    double z = (r - 0.95 * b) / h;
    double val = 0.95 * b + h * (z - z * z * z + 0.5 * z * z * z * z);
    return x >= 0.0 ? val : -val;
}

static inline double soft_unit_d(double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    double y = x < (1.0 - x) ? x : (1.0 - x);
    double t = y / 0.12;
    if (t >= 1.0) return x;
    double z = y * t * t * (6.0 - 8.0 * t + 3.0 * t * t);
    return x < 0.5 ? z : (1.0 - z);
}

static inline double smooth_range_d(double x, double lo, double hi) {
    if (hi <= lo) return x >= hi ? 1.0 : 0.0;
    return soft_unit_d((x - lo) / (hi - lo));
}

static inline double stop_fraction_d(double t_sec, double hold) {
    if (!isfinite(hold)) return 1.0 - smooth_range_d(t_sec, 1.0, 4.2);
    return 1.0 - smooth_range_d(t_sec, 1.0, 4.2) + smooth_range_d(t_sec, hold, hold + 2.8);
}

static inline double step_ref_delay_d(double lf, double l_raw, double tau_ret, double h) {
    int returning = (lf * l_raw > 0.02) && (fabs(l_raw) < fabs(lf));
    double tau_eff = returning ? (tau_ret > 0.12 ? tau_ret : 0.12) : 0.12;
    return l_raw + (lf - l_raw) * exp(-h / tau_eff);
}

/* Road curvature matching road.py eval_road_kappa */
/* road_type_id: 0=straight, 1=const_curve, 2=s_curve, 3=right_angle, 4=nav_turn */
static double eval_road_kappa_c(double s, int road_type_id, double k_amp) {
    if (road_type_id == 0) return 0.0;
    if (road_type_id == 1) return k_amp;
    if (road_type_id == 2) return k_amp * sin((2.0 * M_PI * s) / 110.0);
    if (road_type_id == 4) {
        double u = (s - k_amp) / TURN_ARC;
        if (u <= 0.0 || u >= 1.0) return 0.0;
        double sn = sin(M_PI * u);
        return (-M_PI / TURN_ARC) * sn * sn;
    }
    if (road_type_id == 3) {
        double k_abs = fabs(k_amp);
        if (k_abs < 1e-4) return 0.0;
        double sgn = k_amp >= 0.0 ? 1.0 : -1.0;
        double k_eff = k_abs > 0.04 ? k_abs : 0.04;
        double sig = sqrt(M_PI) / (2.0 * k_eff);
        if (sig > 20.0) sig = 20.0;
        double period = 5.5 * sig + 28.0;
        if (period < 82.0) period = 82.0;
        double s0c = 38.0;
        long n_base = (long)floor((s - s0c) / period);
        double total = 0.0;
        for (long dn = -1; dn <= 2; dn++) {
            long idx = n_base + dn;
            if (idx < 0) continue;
            double d = (s - (s0c + period * (double)idx)) / sig;
            double alt = (idx & 1L) ? -1.0 : 1.0;
            total += alt * exp(-d * d);
        }
        return sgn * k_abs * total;
    }
    return 0.0;
}

typedef struct {
    int is_straight;
    int road_type_id;
    double k_amp;
    double turn_at; /* 0 if none */
    double s_min;
    double ds;
    int n_pts;
    const double *X;
    const double *Y;
    const double *th;
    const double *k;
} RoadC;

static inline double road_k_c(const RoadC *rd, double s) {
    if (rd->turn_at != 0.0) return eval_road_kappa_c(s, 4, rd->turn_at);
    return eval_road_kappa_c(s, rd->road_type_id, rd->k_amp);
}

static inline void road_sample_c(
    const RoadC *rd, double s,
    double *rx, double *ry, double *th,
    double *tx, double *ty, double *nx, double *ny, double *k
) {
    if (rd->is_straight || rd->n_pts < 2) {
        *rx = s; *ry = 0.0; *th = 0.0;
        *tx = 1.0; *ty = 0.0; *nx = 0.0; *ny = 1.0; *k = 0.0;
        return;
    }
    double f = (s - rd->s_min) / rd->ds;
    int n_lim = rd->n_pts - 2;
    int i0 = f >= 0.0 ? (int)f : 0;
    if (i0 < 0) i0 = 0;
    else if (i0 > n_lim) i0 = n_lim;
    double a = f - (double)i0;
    if (a < 0.0) a = 0.0;
    else if (a > 1.0) a = 1.0;
    int i1 = i0 + 1;
    double th_v = rd->th[i0] + a * (rd->th[i1] - rd->th[i0]);
    double tx_v = cos(th_v), ty_v = sin(th_v);
    *rx = rd->X[i0] + a * (rd->X[i1] - rd->X[i0]);
    *ry = rd->Y[i0] + a * (rd->Y[i1] - rd->Y[i0]);
    *th = th_v;
    *tx = tx_v; *ty = ty_v;
    *nx = -ty_v; *ny = tx_v;
    *k = rd->k[i0] + a * (rd->k[i1] - rd->k[i0]);
}

static inline void road_f2w_c(const RoadC *rd, double s, double l, double e, double *wx, double *wy, double *yaw) {
    if (rd->is_straight || rd->n_pts < 2) {
        *wx = s; *wy = l; *yaw = e;
        return;
    }
    double rx, ry, th, tx, ty, nx, ny, k;
    road_sample_c(rd, s, &rx, &ry, &th, &tx, &ty, &nx, &ny, &k);
    *wx = rx + l * nx;
    *wy = ry + l * ny;
    *yaw = th + e;
}

typedef struct {
    double wx, wy, bx, by, len, wid, s, l;
    double vx, vy, target_l;
    double v_des, origin_l, politeness;
    double w_yield, w_assert;
    int is_cut_in;
} ObsC;

static inline double obb_gap_c(double rx, double ry, double yaw, const ObsC *o) {
    double c1 = cos(yaw), s1 = sin(yaw);
    double cx1 = rx + COM_OFF * c1;
    double cy1 = ry + COM_OFF * s1;
    double dx = cx1 - o->wx;
    double dy = cy1 - o->wy;
    double hl2 = o->len * 0.5, hw2 = o->wid * 0.5;
    double r = hypot(H_LEN, H_WID) + hypot(hl2, hw2);
    if (fabs(dx) > r + 3.0 || fabs(dy) > r + 3.0) {
        return hypot(dx, dy) - r;
    }
    double c2 = o->bx, s2 = o->by;
    double ax[4] = { c1, -s1, c2, -s2 };
    double ay[4] = { s1,  c1, s2,  c2 };
    double max_sep = -1e9;
    for (int i = 0; i < 4; i++) {
        double a_x = ax[i], a_y = ay[i];
        double d_proj = fabs(dx * a_x + dy * a_y);
        double p1 = H_LEN * fabs(c1 * a_x + s1 * a_y) + H_WID * fabs(-s1 * a_x + c1 * a_y);
        double p2 = hl2 * fabs(c2 * a_x + s2 * a_y) + hw2 * fabs(-s2 * a_x + c2 * a_y);
        double sep = d_proj - (p1 + p2);
        if (sep > max_sep) max_sep = sep;
    }
    return max_sep;
}

static inline double risk_c(double g, double span, double v, double k, double hard, double delay) {
    double u = soft_unit_d((g - hard) / span);
    double load = 2.5 * v * v / (100.0 + v * v) + 0.5 * k * k / (0.0004 + k * k) + 3.0 * delay;
    return (1.0 + load) * (1.0 - u) / (1.0 + load * (1.0 - u));
}

static inline double obs_feedback_c(
    const ObsC *o, double l, double rx, double ry,
    double c, double sn, double v, double k,
    double hard, double obs_span, double delay
) {
    double force = 0.0;
    double side = l >= o->l ? 1.0 : -1.0;
    double along = c * o->bx + sn * o->by;
    double cross = sn * o->bx - c * o->by;
    double dx = rx - o->wx;
    double dy = ry - o->wy;
    double o_hl = o->len * 0.5, o_hw = o->wid * 0.5;
    double ac = fabs(cross), aa = fabs(along);
    for (int end_i = 0; end_i < 2; end_i++) {
        double h = end_i ? -R_REAR : P_FRONT;
        double t = dx * o->bx + dy * o->by + h * along;
        double u = dy * o->bx - dx * o->by + h * cross;
        double g1 = fabs(t) - o_hl - H_WID * ac;
        double g2 = side * u - o_hw - H_WID * aa;
        double gap = g1 > g2 ? g1 : g2;
        force += side * (h > 0.0 ? 1.0 : 0.35) * risk_c(gap, obs_span, v, k, hard, delay);
    }
    return force;
}

static inline double follow_limit_c(double s, double v, double lead_s, double lead_v, double hw) {
    double ds = lead_s - s - VEH_LEN - 1.3 - hw * v;
    double out = lead_v + sat_c2_d(0.65 * ds, 3.8);
    return out > 0.0 ? out : 0.0;
}

/* Peer structure for both cooperative (mode=1) and non-cooperative 6-mode bank (mode=2) */
typedef struct {
    int peer_mode; /* 0=none, 1=coop, 2=noncoop_bank */
    int first;
    int straight;
    double own;
    double belief_mean;
    double cruise;
    double move;
    double lane;
    double other_lane;
    double headway;
    double self_l;
    int peer_step;
    int has_stop_demo;
    double stop_demo;
    int has_prev_limit;
    double prev_limit;
    int has_rec_cap;
    double rec_cap;
    double y[5];
    double weights[6];
    /* Coop peer_at table */
    int has_plan;
    double age;
    double s0, l0, v0, e0;
    int n_plan;
    const double *plan_t;
    const double *plan_s;
    const double *plan_l;
    const double *plan_v;
    const double *plan_e;
} PeerC;

typedef struct {
    double s, l, v, a, e;
    double fs, fl, fv, fa, fe;
    double weight;
    double t;
} RespStateC;

static void init_resp_bank_c(const PeerC *peer, RespStateC bank[6]) {
    double s = peer->y[0], l = peer->y[1], v = peer->y[2], a = peer->y[3], e = peer->y[4];
    double v0 = v * smooth_range_d(v, 0.12, 0.30);
    double a0 = a * peer->move;
    for (int j = 0; j < 6; j++) {
        bank[j].s = s; bank[j].l = l; bank[j].v = v0; bank[j].a = a0; bank[j].e = e;
        bank[j].fs = s; bank[j].fl = l; bank[j].fv = v0; bank[j].fa = a0; bank[j].fe = e;
        bank[j].weight = peer->weights[j];
        bank[j].t = 0.0;
    }
}

static inline void advance_one_resp_c(
    double *bs, double *bl, double *bv, double *ba, double *be,
    const double m[4], double h, const PeerC *peer, double lag, double follow, double aim, double k_veh
) {
    double wants = peer->cruise + 0.6 * (peer->belief_mean - 0.5);
    double normal = clamp_d(1.5 * (wants - *bv), -2.8, 2.0);
    double d1 = peer->move * (m[0] + lag * (normal - m[0]));
    double demand = d1 < follow ? d1 : follow;
    double da = clamp_d(demand - *ba, -9.0 * h, 8.0 * h);
    double v = *bv + h * (*ba + 0.5 * da);
    if (v < 0.0) v = 0.0;
    double ds = 0.5 * (*bv + v) * h;
    double vl = clamp_d(1.4 * (aim - *bl), -1.45, 1.45);
    double turning = peer->straight ? smooth_range_d(fabs(peer->y[4]), 0.04, 0.16) : 0.0;
    double cone = 0.32 + 0.12 * turning;
    double denom = v > 2.0 ? v : 2.0;
    double angle = asin(clamp_d(vl / denom, -cone, cone));
    double phi1 = (0.24 + 0.22 * turning) * h;
    double phi2 = k_veh * ds;
    double phi = phi1 < phi2 ? phi1 : phi2;
    *be += clamp_d(angle - *be, -phi, phi);
    *bs += ds * cos(*be);
    *bl += ds * sin(*be);
    *bv = v;
    *ba += da;
}

static void step_resp_bank_c(RespStateC bank[6], const PeerC *peer, const double x[6], double target_time, double k_veh) {
    double tip = peer->y[1] + P_FRONT * sin(peer->y[4]);
    double sgn_tip = tip > 0.0 ? 1.0 : (tip < 0.0 ? -1.0 : 0.0);
    double parallel = peer->straight ? sgn_tip * smooth_range_d(fabs(tip), 0.28, 0.68) : 0.0;
    double y1_pos = peer->y[1] > 0.0 ? peer->y[1] : 0.0;
    for (int j = 0; j < 6; j++) {
        RespStateC *b = &bank[j];
        double h = target_time - b->t;
        if (h <= 0.0) continue;
        const double *m = RESP_MODES[j];
        double gap = x[0] - b->s;
        double lag = clamp_d((b->t - m[1]) / 0.65, 0.0, 1.0);
        double cap = 1e18;
        if ((peer->first && b->t >= m[3]) || (gap > 0.0 && fabs(x[1] - b->l) < 1.55)) {
            double hw = 0.78 - 0.28 * peer->belief_mean + 0.25 * m[3];
            double f_lim = follow_limit_c(b->s, b->v, x[0], x[2], hw);
            cap = clamp_d(2.0 * (f_lim - b->v), -3.6, 2.0);
        }
        double clear = (peer->first ? gap : -gap) + 0.5 * (peer->first ? (x[2] - b->v) : (b->v - x[2]));
        double g_dir = peer->first ? gap : -gap;
        double room = clear < g_dir ? clear : g_dir;
        double blend = clamp_d((room - 3.8) / 3.0, 0.0, 1.0);
        double t_lane = peer->other_lane * (1.0 - blend * blend * (3.0 - 2.0 * blend));
        double aim = parallel * 2.5 + (t_lane < y1_pos ? t_lane : y1_pos) + m[2];
        advance_one_resp_c(&b->fs, &b->fl, &b->fv, &b->fa, &b->fe, m, h, peer, lag, 1e18, parallel * 2.5 + m[2], k_veh);
        advance_one_resp_c(&b->s, &b->l, &b->v, &b->a, &b->e, m, h, peer, lag, cap, aim, k_veh);
        b->t = target_time;
    }
}

static void peer_at_c(const PeerC *peer, double t_sec, ObsC *out_box, double *out_v) {
    double s = peer->s0, l = peer->l0, v = peer->v0, e = peer->e0;
    if (!peer->has_plan || peer->n_plan < 1) {
        s = peer->s0 + peer->v0 * t_sec;
    } else {
        double tt = t_sec + peer->age;
        int n = peer->n_plan;
        if (tt <= peer->plan_t[0]) {
            s = peer->plan_s[0]; l = peer->plan_l[0]; v = peer->plan_v[0]; e = peer->plan_e[0];
        } else if (tt >= peer->plan_t[n - 1]) {
            double dt = tt - peer->plan_t[n - 1];
            s = peer->plan_s[n - 1] + peer->plan_v[n - 1] * dt;
            l = peer->plan_l[n - 1]; v = peer->plan_v[n - 1]; e = peer->plan_e[n - 1];
        } else {
            int i = 0;
            while (i + 1 < n && peer->plan_t[i + 1] < tt) i++;
            double span = peer->plan_t[i + 1] - peer->plan_t[i];
            double f = span > 1e-12 ? (tt - peer->plan_t[i]) / span : 0.0;
            s = peer->plan_s[i] + f * (peer->plan_s[i + 1] - peer->plan_s[i]);
            l = peer->plan_l[i] + f * (peer->plan_l[i + 1] - peer->plan_l[i]);
            v = peer->plan_v[i] + f * (peer->plan_v[i + 1] - peer->plan_v[i]);
            e = peer->plan_e[i] + f * (peer->plan_e[i + 1] - peer->plan_e[i]);
        }
    }
    double c = cos(e), sn = sin(e);
    out_box->wx = s + COM_OFF * c;
    out_box->wy = l + COM_OFF * sn;
    out_box->bx = c; out_box->by = sn;
    out_box->len = VEH_LEN; out_box->wid = VEH_WID;
    out_box->s = s; out_box->l = l;
    *out_v = v;
}

typedef struct {
    int k0;
    int M;
    const double *l_arr;
    const double *v_knot;
    double rg_s0;
    double rg_gds;
    int rg_n;
    const double *rg_vcap;
    double c[9];
} PolicyC;

static inline double eval_road_v_c(const PolicyC *pol, double s) {
    double z = clamp_d((s - pol->rg_s0) / pol->rg_gds, 0.0, (double)(pol->rg_n - 1));
    int i = (int)z;
    if (i > pol->rg_n - 2) i = pol->rg_n - 2;
    return pol->rg_vcap[i] + (z - (double)i) * (pol->rg_vcap[i + 1] - pol->rg_vcap[i]);
}

static inline void eval_policy_c(const PolicyC *pol, double s, double *L_out, double *V_out) {
    double z = clamp_d(s / KNOT_DS - (double)pol->k0, 0.0, (double)(pol->M - 1));
    int i = (int)z;
    if (i > pol->M - 2) i = pol->M - 2;
    double t = z - (double)i;
    double f = 0.5 - 0.5 * cos(M_PI * t);
    *L_out = pol->l_arr[i] + f * (pol->l_arr[i + 1] - pol->l_arr[i]);
    double vk = pol->v_knot[i] + t * (pol->v_knot[i + 1] - pol->v_knot[i]);
    double vr = eval_road_v_c(pol, s);
    *V_out = vk < vr ? vk : vr;
}

static inline void plant_deriv_c(
    const double x[6], const double u[2],
    const RoadC *rd, double a_min, double k_lim, double ay_drift, double dx[6]
) {
    double s = x[0], l = x[1], v = x[2], a = x[3], epsi = x[4], kap = x[5];
    double v_cl = v > 0.0 ? v : 0.0;
    double kr = road_k_c(rd, s);
    double one_minus_kl = 1.0 - kr * l;
    if (one_minus_kl < 0.25) one_minus_kl = 0.25;
    double j = u[0], dkap = u[1];
    if (a >= 3.0 && j > 0.0) j = 0.0;
    else if (a <= a_min && j < 0.0) j = 0.0;
    if (kap >= k_lim && dkap > 0.0) dkap = 0.0;
    else if (kap <= -k_lim && dkap < 0.0) dkap = 0.0;
    double dv = a;
    if (v <= 0.0 && dv < 0.0) dv = 0.0;
    double ds = (v_cl * cos(epsi)) / one_minus_kl;
    double dl = v_cl * sin(epsi);
    double depsi = v_cl * kap - kr * ds + ((v_cl > 0.5 && ay_drift != 0.0) ? (ay_drift / v_cl) : 0.0);
    dx[0] = ds; dx[1] = dl; dx[2] = dv; dx[3] = j; dx[4] = depsi; dx[5] = dkap;
}

static inline void step_plant_fast_c(
    double x[6], const double u[2],
    const RoadC *rd, double a_min, double k_lim, double ay_drift, double h
) {
    double k1[6], xm[6], k2[6];
    plant_deriv_c(x, u, rd, a_min, k_lim, ay_drift, k1);
    xm[0] = x[0] + 0.5 * h * k1[0];
    xm[1] = x[1] + 0.5 * h * k1[1];
    xm[2] = x[2] + 0.5 * h * k1[2]; if (xm[2] < 0.0) xm[2] = 0.0;
    xm[3] = clamp_d(x[3] + 0.5 * h * k1[3], a_min, 3.0);
    xm[4] = x[4] + 0.5 * h * k1[4];
    xm[5] = sat_d(x[5] + 0.5 * h * k1[5], k_lim);
    plant_deriv_c(xm, u, rd, a_min, k_lim, ay_drift, k2);
    x[0] = x[0] + h * k2[0];
    x[1] = x[1] + h * k2[1];
    x[2] = x[2] + h * k2[2]; if (x[2] < 0.0) x[2] = 0.0;
    x[3] = clamp_d(x[3] + h * k2[3], a_min, 3.0);
    x[4] = x[4] + h * k2[4];
    x[5] = sat_d(x[5] + h * k2[5], k_lim);
    if (x[2] == 0.0 && x[3] < 0.0) x[3] = 0.0;
}

static inline void step_plant_rk4_c(
    double x[6], const double u[2],
    const RoadC *rd, double a_min, double k_lim, double ay_drift, double h
) {
    double a[6], b[6], c[6], d[6], xt[6];
    plant_deriv_c(x, u, rd, a_min, k_lim, ay_drift, a);
    for (int i = 0; i < 6; i++) xt[i] = x[i] + 0.5 * h * a[i];
    plant_deriv_c(xt, u, rd, a_min, k_lim, ay_drift, b);
    for (int i = 0; i < 6; i++) xt[i] = x[i] + 0.5 * h * b[i];
    plant_deriv_c(xt, u, rd, a_min, k_lim, ay_drift, c);
    for (int i = 0; i < 6; i++) xt[i] = x[i] + h * c[i];
    plant_deriv_c(xt, u, rd, a_min, k_lim, ay_drift, d);
    double h6 = h / 6.0;
    for (int i = 0; i < 6; i++) x[i] += h6 * (a[i] + 2.0 * b[i] + 2.0 * c[i] + d[i]);
    if (x[2] < 0.0) x[2] = 0.0;
    x[3] = clamp_d(x[3], a_min, 3.0);
    x[5] = sat_d(x[5], k_lim);
    if (x[2] == 0.0 && x[3] < 0.0) x[3] = 0.0;
}

static inline void shaped_act_step_c(
    const double u[2], double prev_w, const double b[2], double tau, double dt,
    double end[2], double avg[2]
) {
    if (tau <= 1e-6) {
        end[0] = u[0]; end[1] = u[1];
        avg[0] = u[0]; avg[1] = 0.5 * (prev_w + u[1]);
        return;
    }
    double d = -expm1(-dt / tau);
    double r_end = 1.0 - d;
    double r_avg = (d * tau) / dt;
    end[0] = u[0] + (b[0] - u[0]) * r_end;
    end[1] = u[1] + (b[1] - u[1]) * r_end;
    avg[0] = u[0] + (b[0] - u[0]) * r_avg;
    double h = dt / tau;
    double corr = 0.0;
    for (int gi = 0; gi < 3; gi++) {
        double r = GL_C[gi];
        corr += GL_W[gi] * exp(-h * (1.0 - r)) * (1.0 - r * r * (3.0 - 2.0 * r));
    }
    end[1] += h * (prev_w - u[1]) * corr;
    avg[1] = 0.5 * (prev_w + u[1]) - (end[1] - b[1]) / h;
}

static inline void held_input_c(
    const double u[2], double prev_w, const double b[2], double tau, double h,
    double end[2], double avg[2]
) {
    double dt = 0.005;
    shaped_act_step_c(u, prev_w, b, tau, dt, end, avg);
    double hold = h - dt;
    if (hold <= 0.0) return;
    double alpha = tau > 1e-6 ? -expm1(-hold / tau) : 1.0;
    for (int i = 0; i < 2; i++) {
        double diff = end[i] - u[i];
        avg[i] = (avg[i] * dt + u[i] * hold + diff * tau * alpha) / h;
        end[i] = u[i] + diff * (1.0 - alpha);
    }
}

typedef struct {
    double mg, mc, ml, mr, force;
    double obs_l, obs_s;
    int has_obs;
    int has_peer_box;
    double peer_s, peer_l, peer_v;
    double mode_loss;
    double cvar_rate;
} GeoC;

static inline double sig_d(double z) {
    return 1.0 / (1.0 + exp(-clamp_d(z, -20.0, 20.0)));
}

static inline int is_dyn_obs_c(const ObsC *o) {
    return o->is_cut_in || fabs(o->v_des) > 1e-4 || fabs(o->vx) > 1e-4;
}

static void step_coupled_branch_c(
    ObsC *obs, int n_obs, double pol, const double x_ego[6], const RoadC *rd, double h, double *sr_out
) {
    double ego_s = x_ego[0], ego_l = x_ego[1], ego_v = x_ego[2];
    double snap_s[32], snap_l[32], snap_vx[32], snap_len[32];
    for (int i = 0; i < n_obs; i++) {
        snap_s[i] = obs[i].s;
        snap_l[i] = obs[i].l;
        snap_vx[i] = obs[i].vx;
        snap_len[i] = obs[i].len;
        sr_out[i] = 0.0;
    }
    for (int i = 0; i < n_obs; i++) {
        ObsC *o = &obs[i];
        if (!is_dyn_obs_c(o)) continue;
        double s_o = snap_s[i], l_o = snap_l[i], vx_o = snap_vx[i], len_o = snap_len[i];
        double a_cmd = clamp_d(1.4 * (o->v_des - vx_o), -3.5, 2.0);
        double dl_ego = fabs(ego_l - l_o);
        if (dl_ego < 2.6) {
            double ds = ego_s - s_o - 4.3;
            if (ds > 0.0 && ds < 22.0) {
                double dv = vx_o - ego_v;
                double s_star = 2.2 + (0.65 + 0.85 * pol) * vx_o + (dv > 0.0 ? vx_o * dv : 0.0) / 3.5;
                if (ds < s_star) {
                    double lat_ov = sig_d(3.2 * (1.85 - dl_ego));
                    double ratio = s_star / (ds > 0.8 ? ds : 0.8);
                    double r2 = ratio * ratio - 1.0; if (r2 > 2.2) r2 = 2.2;
                    double idm_b = -lat_ov * (0.35 + 0.65 * pol) * 3.8 * r2;
                    if (idm_b < a_cmd) a_cmd = idm_b;
                }
            }
        }
        for (int j = 0; j < n_obs; j++) {
            if (j == i) continue;
            if (fabs(snap_l[j] - l_o) < 1.85) {
                double ds_k = snap_s[j] - s_o - (0.5 * (snap_len[j] + len_o) + 0.3);
                if (ds_k > 0.0 && ds_k < 22.0) {
                    double dv_k = vx_o - snap_vx[j];
                    double s_star_k = 2.2 + 1.15 * vx_o + (dv_k > 0.0 ? vx_o * dv_k : 0.0) / 3.5;
                    if (ds_k < s_star_k) {
                        double ratio_k = s_star_k / (ds_k > 0.8 ? ds_k : 0.8);
                        double r2_k = ratio_k * ratio_k - 1.0; if (r2_k > 2.2) r2_k = 2.2;
                        double idm_k = -3.4 * r2_k;
                        if (idm_k < a_cmd) a_cmd = idm_k;
                    }
                }
            }
        }
        a_cmd = clamp_d(a_cmd, -5.5, 2.0);
        double vmax = o->v_des > 14.0 ? o->v_des : 14.0;
        double vx_next = clamp_d(vx_o + a_cmd * h, 0.0, vmax);
        double s_next = s_o + 0.5 * (vx_o + vx_next) * h;

        double vy = 0.0, abort_pen = 0.0;
        if (o->is_cut_in) {
            double rel_s = ego_s - s_o;
            double alpha_s = sig_d(0.8 * (rel_s + 5.0)) * sig_d(0.8 * (7.0 - rel_s));
            double alpha_l = sig_d(2.4 * (1.55 - fabs(ego_l - o->target_l)));
            double alpha_v = sig_d(1.5 * (ego_v - vx_o + 0.8));
            double yield_blend = clamp_d(pol * alpha_s * alpha_l * alpha_v, 0.0, 1.0);
            double go_win = sig_d(0.35 * (40.0 - (s_o - ego_s))) * sig_d(0.5 * ((s_o - ego_s) + 6.0));
            double vy_go = clamp_d(0.85 * (o->target_l - l_o), -1.05, 1.05) * go_win;
            double vy_back = clamp_d(0.85 * (o->origin_l - l_o), -0.95, 0.95);
            vy = (1.0 - yield_blend) * vy_go + yield_blend * vy_back;
            abort_pen = yield_blend * fabs(o->target_l - l_o);
        }
        double l_next = clamp_d(l_o + vy * h, -3.4, 3.4);
        double yaw_rel = (fabs(vy) > 1e-4) ? clamp_d(atan2(vy, vx_next > 2.5 ? vx_next : 2.5), -0.32, 0.32) : 0.0;
        double owx, owy, oyaw;
        road_f2w_c(rd, s_next, l_next, yaw_rel, &owx, &owy, &oyaw);
        o->s = s_next; o->l = l_next; o->vx = vx_next; o->vy = vy;
        o->wx = owx; o->wy = owy; o->bx = cos(oyaw); o->by = sin(oyaw);

        double brk_ex = -a_cmd - 0.4; if (brk_ex < 0.0) brk_ex = 0.0;
        sr_out[i] = 0.28 * brk_ex * brk_ex + 0.35 * abort_pen * abort_pen;
    }
}

static void clearance_c(
    const double x[6], const RoadC *rd, const ObsC *obs, const ObsC *obs_assert, int n_obs,
    double hard, double obs_span, double curb_span, double delay,
    double act_delay, const PeerC *peer, RespStateC bank[6], double elapsed, double k_veh,
    int fast_mode, int coupled_obs_live,
    GeoC *geo
) {
    double s = x[0], l = x[1], v = x[2], e = x[4], k = x[5];
    double rx, ry, yaw;
    road_f2w_c(rd, s, l, e, &rx, &ry, &yaw);
    double c = cos(yaw), sn = sin(yaw);
    double mg = 99.0, ml = 99.0, mr = 99.0, force = 0.0, cvar_rate = 0.0;
    double obs_l = 0.0, obs_s = 0.0;
    int has_obs = 0;

    for (int i = 0; i < n_obs; i++) {
        if (coupled_obs_live && obs_assert != NULL && is_dyn_obs_c(&obs[i])) {
            const ObsC *oy = &obs[i];
            const ObsC *oa = &obs_assert[i];
            double wy = oy->w_yield, wa = oy->w_assert;
            double d_y = obb_gap_c(rx, ry, yaw, oy);
            double d_a = obb_gap_c(rx, ry, yaw, oa);
            if (wy >= 0.15 && d_y < mg) { mg = d_y; obs_l = oy->l; obs_s = oy->s; has_obs = 1; }
            if (wa >= 0.15 && d_a < mg) { mg = d_a; obs_l = oa->l; obs_s = oa->s; has_obs = 1; }
            if (wy < 0.15 && wa < 0.15) {
                if (d_y < mg) { mg = d_y; obs_l = oy->l; obs_s = oy->s; has_obs = 1; }
                if (d_a < mg) { mg = d_a; obs_l = oa->l; obs_s = oa->s; has_obs = 1; }
            }
            if (d_y <= 2.2) force += wy * obs_feedback_c(oy, l, rx, ry, c, sn, v, k, hard, obs_span, delay);
            if (d_a <= 2.2) force += wa * obs_feedback_c(oa, l, rx, ry, c, sn, v, k, hard, obs_span, delay);
            double tg = (hard + 0.45) - d_a;
            if (tg > 0.0) cvar_rate += 1.6 * wa * tg * tg;
            continue;
        }
        ObsC oi = obs[i];
        if (!coupled_obs_live && elapsed > 1e-6 && (fabs(oi.vx) > 1e-4 || fabs(oi.vy) > 1e-4)) {
            double st_o = oi.s + oi.vx * elapsed;
            double lt_o = oi.l;
            if (fabs(oi.vy) > 1e-4) {
                double dl_max = fabs(oi.vy) * elapsed;
                double dl_rem = oi.target_l - oi.l;
                lt_o = oi.l + clamp_d(dl_rem, -dl_max, dl_max);
            }
            double owx, owy, oyaw;
            double o_yaw_rel = (fabs(oi.vy) > 1e-4 && fabs(oi.target_l - lt_o) > 0.05)
                ? clamp_d(atan2(oi.vy, oi.vx > 2.5 ? oi.vx : 2.5), -0.32, 0.32)
                : 0.0;
            road_f2w_c(rd, st_o, lt_o, o_yaw_rel, &owx, &owy, &oyaw);
            oi.wx = owx; oi.wy = owy; oi.bx = cos(oyaw); oi.by = sin(oyaw);
            oi.s = st_o; oi.l = lt_o;
        }
        double d = obb_gap_c(rx, ry, yaw, &oi);
        if (d < mg) {
            mg = d; obs_l = oi.l; obs_s = oi.s; has_obs = 1;
        }
        if (d > 2.2) continue;
        force += obs_feedback_c(&oi, l, rx, ry, c, sn, v, k, hard, obs_span, delay);
    }

    double t_act = elapsed + act_delay;
    int has_pb = 0;
    double pb_s = 0.0, pb_l = 0.0, pb_v = 0.0, mode_loss = 0.0;

    if (peer->peer_mode == 2) {
        if (elapsed == 0.0) {
            int n_st = (int)ceil(t_act / 0.05);
            for (int j = 1; j < n_st; j++) step_resp_bank_c(bank, peer, x, 0.05 * j, k_veh);
            step_resp_bank_c(bank, peer, x, t_act, k_veh);
        }
        double j_gap = 1e18, expected = 0.0, worst = 0.0, disturbance = 0.0;
        double ps = 0.0, pl = 0.0, pv = 0.0;
        for (int j = 0; j < 6; j++) {
            const RespStateC *b = &bank[j];
            double far = fabs(rx - b->s) - PAIR_BROAD_LIMIT;
            double g;
            if (far > 2.2) {
                g = far;
            } else {
                double cb = cos(b->e), sb = sin(b->e);
                ObsC vb = { b->s + COM_OFF * cb, b->l + COM_OFF * sb, cb, sb, VEH_LEN, VEH_WID, b->s, b->l, 0.0, 0.0, b->l, 0.0, b->l, 0.45, 0.5, 0.5, 0 };
                g = obb_gap_c(rx, ry, yaw, &vb);
            }
            double d = 1.15 - g; if (d < 0.0) d = 0.0;
            double loss = d * d;
            if (g < j_gap) j_gap = g;
            double wt = b->weight;
            expected += wt * loss;
            if (loss > worst) worst = loss;
            ps += wt * b->s; pv += wt * b->v; pl += wt * b->l;
            double dv = b->fv - b->v; if (dv < 0.0) dv = 0.0;
            double brk = b->fa - b->a; if (brk < 0.0) brk = 0.0;
            double dl = b->l - b->fl;
            double fv_den = b->fv > 2.0 ? b->fv : 2.0;
            double lag_t = (b->fs - b->s > 0.0 ? b->fs - b->s : 0.0) / fv_den;
            disturbance += wt * (0.4 * dv * dv + 0.15 * brk * brk + 0.8 * dl * dl + 0.3 * lag_t * lag_t);
        }
        double j_loss = (14.0 * expected + 10.0 * worst) / (1.0 + 0.20 * t_act * t_act);
        double move = peer->move;
        if (move < 1.0 && j_gap < 2.2) {
            double cp = cos(peer->y[4]), sp = sin(peer->y[4]);
            ObsC op = { ps + COM_OFF * cp, pl + COM_OFF * sp, cp, sp, VEH_LEN, VEH_WID, ps, pl, 0.0, 0.0, pl, 0.0, pl, 0.45, 0.5, 0.5, 0 };
            force += (1.0 - move) * smooth_range_d(2.2 - j_gap, 0.0, 0.4) * obs_feedback_c(&op, l, rx, ry, c, sn, v, k, hard, obs_span, delay);
        }
        double burden = peer->first ? 0.025 : (0.60 - 0.20 * peer->own);
        mode_loss = j_loss + move * burden * disturbance / (1.0 + 0.2 * t_act * t_act);
        has_pb = 1; pb_s = ps; pb_l = pl; pb_v = pv;
        double slack = 4.0 * move * smooth_range_d(t_act, 1.5, 1.9);
        double peer_mg = j_gap - 0.08 + slack;
        if (peer_mg < mg) { mg = peer_mg; obs_l = pl; obs_s = ps; has_obs = 1; }
    } else if (peer->peer_mode == 1) {
        ObsC pb; double pv = 0.0;
        peer_at_c(peer, t_act, &pb, &pv);
        double peer_mg = obb_gap_c(rx, ry, yaw, &pb);
        has_pb = 1; pb_s = pb.s; pb_l = pb.l; pb_v = pv;
        if (peer_mg < mg) { mg = peer_mg; obs_l = pb.l; obs_s = pb.s; has_obs = 1; }
    }

    int is_str = rd->is_straight && rd->turn_at == 0.0;
    int n_it = fast_mode ? 3 : 5;
    for (int corner = 0; corner < 4; corner++) {
        double h_off = corner < 2 ? P_FRONT : -R_REAR;
        double z_off = (corner & 1) ? H_WID : -H_WID;
        double L_val, st;
        if (is_str) {
            L_val = ry + h_off * sn + z_off * c;
            st = rx + h_off * c - z_off * sn;
        } else {
            double cx = rx + h_off * c - z_off * sn;
            double cy = ry + h_off * sn + z_off * c;
            st = s + h_off;
            L_val = 0.0;
            for (int it = 0; it < n_it; it++) {
                double fx, fy, fth, ftx, fty, fnx, fny, fk;
                road_sample_c(rd, st, &fx, &fy, &fth, &ftx, &fty, &fnx, &fny, &fk);
                double ddx = cx - fx, ddy = cy - fy;
                L_val = ddx * fnx + ddy * fny;
                double den = 1.0 - L_val * fk;
                if (den < 0.15) den = 0.15;
                st += clamp_d((ddx * ftx + ddy * fty) / den, -2.0, 2.0);
            }
        }
        double right = L_val - AD_ROAD_L_MIN;
        double left = ((rd->turn_at != 0.0 && st >= rd->turn_at) ? AD_RIGHT_TURN_DIV_L : AD_ROAD_L_MAX) - L_val;
        if (right < mr) mr = right;
        if (left < ml) ml = left;
        force += (h_off > 0.0 ? 1.0 : 0.35) * (risk_c(right, curb_span, v, k, hard, delay) - risk_c(left, curb_span, v, k, hard, delay));
    }

    geo->mg = mg;
    geo->mc = ml < mr ? ml : mr;
    geo->ml = ml; geo->mr = mr;
    geo->force = force;
    geo->obs_l = obs_l; geo->obs_s = obs_s; geo->has_obs = has_obs;
    geo->has_peer_box = has_pb; geo->peer_s = pb_s; geo->peer_l = pb_l; geo->peer_v = pb_v;
    geo->mode_loss = mode_loss;
    geo->cvar_rate = cvar_rate;
}

typedef struct {
    /* Params */
    double v_cruise, ay_max, eps, c4_sat, c5_slew, lam, a_min, j_brk, j_max;
    double k_lim, k_veh, ay_drift;
    double tau, act_delay, gain_sc, act_bias, tc_ms;
    double hard, obs_span, curb_span, delay;
    double end_s, last_vis_s;
    double nav_s, nav_gap;
    int nav_right;
    int approach, robust;
    double t_pre_use;
    /* Route-2 terminal params */
    int term_mode;
    double term_tail_sec;
    double term_beta;
    int fast_mode; /* 1=fast RK2, 0=exact RK4 */
    int horizon_mode; /* 0=spatial_plus_tail, 1=fixed_time_plus_tail */
    double fixed_t_plan;
    int game_mode; /* 0=open-loop dynamic, 1=multi-agent coupled Stackelberg */
} RolloutParamsC;

static void forward_c(
    const double x[6], const double b[2], double w, double lf, double h,
    const RolloutParamsC *rp, const PolicyC *pol, const RoadC *rd, const PeerC *peer,
    const GeoC *geo, double pre_rem, double elapsed,
    double u_out[2], double *lf_next_out, double *limit_out
) {
    double s = x[0], l = x[1], v = x[2], a = x[3], e = x[4], k = x[5];
    double kr = road_k_c(rd, s);
    double tau = rp->tau, eps = rp->eps, G = rp->c5_slew;
    double tau_ret = pol->c[0], tau_lead = pol->c[1], tau_v_lead = pol->c[2];
    double alpha_lam = pol->c[3];
    int pre_active = (pre_rem > 0.01 && v < 0.45);

    double v3 = v > 3.0 ? v : 3.0;
    double lead_base = tau_lead * v3;
    if (lead_base < 1.8) lead_base = 1.8;
    double lead_pre = (pre_active && lead_base < 6.2) ? 6.2 : lead_base;
    double rem_end = rp->end_s - s; if (rem_end < 0.0) rem_end = 0.0;
    double lead = lead_pre < rem_end ? lead_pre : rem_end;

    double evL, evV;
    eval_policy_c(pol, s + lead, &evL, &evV);
    if (geo->has_peer_box && peer->peer_mode != 0) {
        double sign = peer->first ? 1.0 : -1.0;
        double opening = sign * (s - geo->peer_s + 0.55 * (v - geo->peer_v));
        double hold;
        if (peer->peer_mode == 2) {
            double ds_dir = sign * (s - geo->peer_s);
            double mn = opening < ds_dir ? opening : ds_dir;
            hold = 1.0 - soft_unit_d((mn - VEH_LEN) / 2.8);
        } else {
            hold = 1.0 - soft_unit_d((opening - 2.4) / 3.2);
        }
        double sl_pos = peer->self_l > 0.0 ? peer->self_l : 0.0;
        double home = (peer->peer_mode == 2) ? (peer->lane < sl_pos ? peer->lane : sl_pos) : peer->lane;
        double keep = hold * peer->move;
        evL = evL * (1.0 - keep) + home * keep;
        if (peer->straight) evL = clamp_d(evL, -0.08, 0.08);
    }

    double lf_next = pre_active ? evL : step_ref_delay_d(lf, evL, tau_ret, h);
    double L = lf_next;
    double E = 0.0;
    if (!pre_active) {
        double sp = s + lead + 2.5; if (sp > rp->end_s) sp = rp->end_s;
        double sm = s + lead - 2.5; if (sm < s) sm = s;
        double evP_L, evM_L, tmpV;
        eval_policy_c(pol, sp, &evP_L, &tmpV);
        eval_policy_c(pol, sm, &evM_L, &tmpV);
        double hold_ratio = 0.5 / (tau_ret > 0.12 ? tau_ret : 0.12);
        if (hold_ratio > 1.0) hold_ratio = 1.0;
        E = atan((evP_L - evM_L) / 5.0) * 0.25 * (0.4 + 0.6 * hold_ratio);
    }

    double kr_p = road_k_c(rd, s + clamp_d((0.46 * tau_lead + tau) * v, 0.5, 2.4));
    double kr_use = fabs(kr_p) > fabs(kr) ? (0.45 * kr + 0.55 * kr_p) : kr;
    double d_kl = 1.0 - kr_use * l; if (d_kl < 0.35) d_kl = 0.35;
    double K = clamp_d(kr_use / d_kl, -rp->k_lim, rp->k_lim);

    double vc2 = rp->v_cruise > 2.0 ? rp->v_cruise : 2.0;
    double v_ratio = clamp_d(v / vc2, 0.15, 1.0);
    double rate = (0.20 + 0.08 * (1.0 - v_ratio)) * (rp->lam / 1.65) * alpha_lam;
    double lam = (4.2 + 0.8 * (1.0 - v_ratio)) * (0.85 + 0.15 * alpha_lam);
    double dk = k - K + tau * b[1] + w * 0.06;
    double de = e - E;
    double dl = l - L;
    double sat1_m = pol->c[4], sat2_m = pol->c[5], sat3_m = pol->c[6];
    double b3_igo = clamp_d(rp->c4_sat * sat3_m, rp->c4_sat, eps);
    double m_cap = 0.65 * (1.0 - v_ratio) + 2.4 * fabs(kr_use) + 0.32 * fabs(dl);
    if (m_cap > 1.0) m_cap = 1.0;
    double dyn_cap = rp->c4_sat + (eps - rp->c4_sat) * m_cap;
    double cap_u = b3_igo > dyn_cap ? b3_igo : dyn_cap;
    double cap = pre_active ? eps : (eps < cap_u ? eps : cap_u);

    double x1 = rate * rate * dl, x2 = 1.73 * rate * de / 3.0, x3 = dk / 3.0;
    double y1 = x1 + 2.0 * x2 + x3, y2 = x2 + x3, y3 = x3;
    double s1 = sat_c2_d(lam * y1, lam * rate * 0.95 * sat1_m);
    double s2 = sat_c2_d(lam * y2 + s1, lam * 0.17 * sat2_m);
    double fb = -sat_c2_d(lam * y3 + s2, cap);

    if (pre_active && fabs(dl) > 0.25) {
        double sgn_le = dl >= 0.0 ? 1.0 : -1.0;
        double kl_t = 0.12 + 0.08 * fabs(dl);
        if (kl_t > rp->k_lim) kl_t = rp->k_lim;
        double k_des_pre = clamp_d(-sgn_le * kl_t, -rp->k_lim, rp->k_lim);
        fb = sat_c2_d(3.5 * (k_des_pre - k), eps);
    }
    double denom = 1.0 - kr * l; if (denom < 0.3) denom = 0.3;
    double ff = sat_c2_d((road_k_c(rd, s + 0.5) - road_k_c(rd, s - 0.5)) * v / (denom * denom * denom), eps * 0.88);
    double v_bar = v / 6.0; if (v_bar > 1.0) v_bar = 1.0;
    double barrier = sat_c2_d(0.0035 * geo->force, 0.022) * v_bar;
    double goal = pre_active ? fb : (ff + fb + barrier);

    double limit = 0.0, j_cmd = 0.0;
    if (!pre_active) {
        double t_look = tau_v_lead + tau + rp->delay;
        double tmpL;
        eval_policy_c(pol, s + v * t_look, &tmpL, &limit);
        double gamma_dec = pol->c[8];
        if (gamma_dec > 0.02) {
            double eps_d = eps > 0.04 ? eps : 0.04;
            double k_gap = fabs(fb) / eps_d;
            double lg = rp->v_cruise / (1.0 + gamma_dec * k_gap * k_gap);
            if (lg < limit) limit = lg;
        }
        double kp1 = fabs(k), kp2 = fabs(k + w * (h + tau + 0.08));
        double k_pred = kp1 > kp2 ? kp1 : kp2;
        if (k_pred > 0.004) {
            double vay = sqrt(0.92 * rp->ay_max / k_pred);
            if (vay < limit) limit = vay;
        }
        if (geo->has_peer_box && peer->peer_mode != 0 && !peer->first) {
            double buf = (peer->peer_mode == 2 && peer->straight) ? 1.65 * (1.0 - peer->move) : 0.0;
            double nom = follow_limit_c(s, v, geo->peer_s - buf, geo->peer_v, peer->headway);
            double flw = peer->straight ? nom * (peer->move + (1.0 - peer->move) * smooth_range_d(nom, 0.18, 0.65)) : nom;
            if (peer->peer_mode == 2) {
                double ov = 1.0 - smooth_range_d(fabs(l - geo->peer_l), VEH_WID, 2.35);
                int merging = (peer->lane != peer->other_lane && peer->lane > 0.0);
                double yw = ov + (1.0 - ov) * (merging ? peer->move : 0.0);
                double diff_lim = limit - flw; if (diff_lim < 0.0) diff_lim = 0.0;
                limit -= yw * diff_lim;
            } else {
                if (flw < limit) limit = flw;
            }
        }
        if (peer->peer_mode != 0 && peer->has_stop_demo) {
            double t_demo = 0.005 * (double)peer->peer_step + elapsed;
            double sd = rp->v_cruise * stop_fraction_d(t_demo, peer->stop_demo);
            if (sd < limit) limit = sd;
        }
        if (peer->peer_mode != 0 && peer->has_rec_cap) {
            double rc = peer->rec_cap + 3.0 * elapsed;
            if (rc < limit) limit = rc;
        }

        double err = limit - v - tau * a;
        double gain_v = 2.1 + 1.6 * (1.0 - v_ratio);
        int comfort = (geo->has_peer_box && geo->mg > 0.32);
        int yielding = (peer->peer_mode == 2 && peer->lane != 0.0 && !peer->first && x[1] > 1.5 && geo->peer_s < x[0]);
        double dec_lim = -rp->a_min;
        if (comfort) {
            double c_cap = yielding ? 3.5 : 2.8;
            if (c_cap < dec_lim) dec_lim = c_cap;
        }
        double demand = sat_c2_d(gain_v * err, err < 0.0 ? dec_lim : 3.0);
        j_cmd = 4.6 * (demand - a - b[0] * tau);
        double coast = (peer->peer_mode != 0 && peer->straight) ? (0.05 * smooth_range_d(limit, 0.0, 0.35)) : 0.05;
        if (a < 0.0 && v - limit < a * a / (2.0 * rp->j_max) + coast) {
            double jj = -a * 7.0;
            if (jj > j_cmd) j_cmd = jj;
        }
        j_cmd = sat_c2_d(j_cmd, j_cmd < 0.0 ? rp->j_brk : rp->j_max);
    } else {
        double j1 = -a / h;
        j_cmd = v <= 0.0 ? (rp->j_max < j1 ? rp->j_max : j1) : -rp->j_brk;
    }
    j_cmd = clamp_d(j_cmd, (rp->a_min - a) / h, (3.0 - a) / h);

    double dt_a = h + tau + 0.12;
    double j_pos = j_cmd > 0.0 ? j_cmd : 0.0;
    double vf_c = v + dt_a * a + 0.5 * j_pos * dt_a * dt_a;
    double vf = v > vf_c ? v : vf_c;
    double vf2 = vf * vf; if (vf2 < 0.1) vf2 = 0.1;
    double b1 = rp->k_lim - 1e-4, b2 = 0.935 * rp->ay_max / vf2;
    double bound = b1 < b2 ? b1 : b2;
    if (bound < 0.0) bound = 0.0;
    double dt_s = h + tau + 0.035;
    double stop = G * dt_s;
    double dt_s_m = dt_s > 0.06 ? dt_s : 0.06;

    double d_hi = bound - k;
    double r_hi = d_hi > 0.0 ? (sqrt(stop * stop + 2.0 * G * d_hi) - stop) : (d_hi / dt_s_m);
    if (r_hi > eps) r_hi = eps;
    if (r_hi < -eps) r_hi = -eps;
    double hi = r_hi < eps ? r_hi : eps;

    double d_lo = bound + k;
    double r_lo = d_lo > 0.0 ? (sqrt(stop * stop + 2.0 * G * d_lo) - stop) : (d_lo / dt_s_m);
    if (r_lo > eps) r_lo = eps;
    if (r_lo < -eps) r_lo = -eps;
    double lo = -(r_lo < eps ? r_lo : eps);

    goal = clamp_d(goal, lo, hi);
    double dw = sat_c2_d(goal - w, G * h);
    u_out[0] = j_cmd;
    u_out[1] = w + dw;
    *lf_next_out = lf_next;
    *limit_out = limit;
}

typedef struct {
    int valid;
    int reason_code; /* 0=none, 1=STATE, 2=KAPPA, 3=AY, 4=OBB, 5=CURB, 6=TURN_LANE, 7=SOLID, 8=LANE, 9=STALL, 10=HORIZON */
    int n_steps;
    double mg, mc, peak, tv, lat_travel, elapsed, interaction_loss, hard_loss;
    double x_end[6];
    double w_end, b_end[2], lf_end;
    double first_limit;
    int has_first;
    /* Terms matching rollout() */
    double t_response, t_order, t_acceleration, t_deviation;
    double t_obstacle, t_edge, t_follow_drop;
    double t_l2_clear, t_ay_int, t_rturn_int, t_v_loss_int;
    /* Diag events */
    double fail_s, fail_t, fail_l, fail_v, fail_e, fail_k, fail_mg, fail_mc, fail_ay, fail_obs_l, fail_obs_s;
    int fail_has_obs, fail_curb_side, has_fail;
    double mg_s, mg_t, mg_l, mg_v, mg_obs_l, mg_obs_s;
    int mg_has_obs;
    double mc_s, mc_t, mc_l, mc_v;
    int mc_side;
    double ay_s, ay_t, ay_l, ay_v, ay_k;
    /* Optional Route-2 terminal outputs */
    double term_cost, term_j_tail, term_v_res, term_b_brake;
    int term_brake_safe;
    double term_brake_mg, term_tail_mg;
    double lyap_y1, lyap_y2, lyap_y3, lyap_vlat, lyap_vlon;
    int n_tail, n_brake;
} RolloutOutC;

static void eval_lyap_c(const double xe[6], double l_nom, double v_road, double k_road, const RolloutParamsC *rp, RolloutOutC *out) {
    double l = xe[1], v = xe[2], a = xe[3], epsi = xe[4], kap = xe[5];
    double denom = 1.0 - k_road * l; if (denom < 0.35) denom = 0.35;
    double dl = l - l_nom;
    double de = epsi;
    double dk = kap - k_road / denom;

    /* Exact closed-form solution of A_lat(v)^T P_lat + P_lat A_lat(v) = -Q_lat(v) */
    double v_eff = v > 1.5 ? v : 1.5;
    double vc2 = rp->v_cruise > 2.0 ? rp->v_cruise : 2.0;
    double v_ratio = clamp_d(v_eff / vc2, 0.15, 1.0);
    double alpha_lam = NOMINAL_C[3];
    double r = (0.20 + 0.08 * (1.0 - v_ratio)) * (rp->lam / 1.65) * alpha_lam;
    double lam = (4.2 + 0.8 * (1.0 - v_ratio)) * (0.85 + 0.15 * alpha_lam);
    double a0 = lam * r * r, a1 = 1.73 * lam * r, a2 = lam;
    double ay2 = rp->ay_max * rp->ay_max; if (ay2 < 1.0) ay2 = 1.0;
    double q0 = 0.24;
    double q2 = 0.35 * (v_eff * v_eff * v_eff * v_eff) / ay2;
    double p02 = q0 / (2.0 * a0);
    double delta = a1 * a2 - a0 * v_eff; if (delta < 1e-6) delta = 1e-6;
    double rhs1 = a2 * p02, rhs2 = 0.5 * q2;
    double p12 = (a2 * rhs1 + a0 * rhs2) / delta;
    double p22 = (v_eff * rhs1 + a1 * rhs2) / delta;
    double p01 = (a0 * p22 + a2 * p02) / v_eff;
    double p00 = (a0 * p12 + a1 * p02) / v_eff;
    double p11 = (a1 * p22 + a2 * p12 - v_eff * p02) / v_eff;
    double q_lat = p00 * dl * dl + p11 * de * de + p22 * dk * dk + 2.0 * (p01 * dl * de + p02 * dl * dk + p12 * de * dk);
    if (q_lat < 0.0) q_lat = 0.0;

    /* Exact closed-form solution of A_lon(v)^T P_lon + P_lon A_lon(v) = -Q_lon */
    double v_pos = v > 0.0 ? v : 0.0;
    double vr_lon = clamp_d(v_pos / vc2, 0.15, 1.0);
    double g_v = 2.1 + 1.6 * (1.0 - vr_lon);
    double b0 = 4.6 * g_v, b1 = 4.6;
    double vr2 = v_road * v_road; if (vr2 < 9.0) vr2 = 9.0;
    double qv = 2.4 / vr2, qa = 0.08;
    double pva = qv / (2.0 * b0);
    double paa = (qa + 2.0 * pva) / (2.0 * b1);
    double pvv = b0 * paa + b1 * pva;
    double dv = v - v_road;
    double q_lon = pvv * dv * dv + 2.0 * pva * dv * a + paa * a * a;
    if (q_lon < 0.0) q_lon = 0.0;

    /* Single-parameter bounded log-quadratic envelope (c_sat = 1.0) */
    double c_sat = 1.0;
    out->term_v_res = c_sat * log1p((q_lat + q_lon) / c_sat);
    out->lyap_vlat = c_sat * log1p(q_lat / c_sat);
    out->lyap_vlon = c_sat * log1p(q_lon / c_sat);
    double x1 = r * r * dl, x2 = (1.73 / 3.0) * r * de, x3 = dk / 3.0;
    out->lyap_y1 = x1 + 2.0 * x2 + x3;
    out->lyap_y2 = x2 + x3;
    out->lyap_y3 = x3;
}

static double nominal_l_target_c(const double x_n[6], const PeerC *peer) {
    if (peer->peer_mode != 0 && peer->straight) return 0.0;
    return (x_n[1] >= 1.25) ? 2.5 : 0.0;
}

static void eval_terminal_c(
    const double x_n[6], double w_n, const double b_n[2], double lf_n, double elapsed_n,
    double end_clear, const RolloutParamsC *rp, const RoadC *rd,
    const ObsC *obs, const ObsC *obs_assert, int n_obs, int coupled_live,
    const PeerC *peer, const PolicyC *pol,
    double *out_tail_X, double *out_tail_t, int max_tail,
    double *out_brake_X, int max_brake,
    RolloutOutC *out
) {
    int mode = rp->term_mode;
    int fast_m = rp->fast_mode;
    double l_nom = nominal_l_target_c(x_n, peer);
    out->n_tail = 0;
    out->n_brake = 0;
    if (mode == 0) {
        out->term_cost = 0.58 * end_clear * x_n[1] * x_n[1];
        out->term_j_tail = 0.0; out->term_v_res = 0.0; out->term_b_brake = 0.0;
        out->term_brake_safe = 1;
        out->term_brake_mg = out->mg; out->term_tail_mg = out->mg;
        return;
    }
    if (mode == 1) {
        double v_road = eval_road_v_c(pol, x_n[0]);
        double kr = road_k_c(rd, x_n[0]);
        double den = 1.0 - kr * x_n[1]; if (den < 0.35) den = 0.35;
        double dl = x_n[1] - l_nom;
        double dk = x_n[5] - kr / den;
        double v_def = v_road - x_n[2]; if (v_def < 0.0) v_def = 0.0;
        double vr_d = v_road > 3.0 ? v_road : 3.0;
        double w_cl = end_clear > 0.05 ? end_clear : 0.05;
        out->term_cost = (
            w_cl * 0.85 * dl * dl + 6.0 * x_n[4] * x_n[4] + 120.0 * dk * dk
            + 1.20 * (v_def / vr_d) * (v_def / vr_d) + 0.08 * x_n[3] * x_n[3]
        );
        out->term_j_tail = 0.0; out->term_v_res = 0.0; out->term_b_brake = 0.0;
        out->term_brake_safe = 1;
        out->term_brake_mg = out->mg; out->term_tail_mg = out->mg;
        return;
    }

    /* Layer 1 (Mode 3 only): Braking-invariant safety gate */
    double b_brake = 0.0;
    int brake_safe = 1;
    double brake_mg = 99.0;
    if (mode == 3) {
        double vn = x_n[2], an = x_n[3];
        double kr0 = road_k_c(rd, x_n[0]);
        double a_eff = fabs(rp->a_min) > 2.5 ? fabs(rp->a_min) : 2.5;
        double t_ramp = an > rp->a_min ? (an - rp->a_min) / (rp->j_brk > 1.0 ? rp->j_brk : 1.0) : 0.0;
        double d_min = vn * t_ramp + 0.5 * vn * vn / a_eff + 1.5;
        int need_sim = 1;
        if (vn <= 0.15) {
            need_sim = 0;
        } else if (fast_m && peer->peer_mode == 0 && !coupled_live && fabs(x_n[4]) < 0.12 && fabs(kr0) < 0.015) {
            double c_left = AD_ROAD_L_MAX - (x_n[1] + H_WID);
            double c_right = (x_n[1] - H_WID) - AD_ROAD_L_MIN;
            double c_min = c_left < c_right ? c_left : c_right;
            if (c_min > rp->hard + 0.55) {
                int near_obs = 0;
                for (int i = 0; i < n_obs; i++) {
                    if (obs[i].s + obs[i].len * 0.5 >= x_n[0] - 2.0 && obs[i].s - obs[i].len * 0.5 <= x_n[0] + d_min + 6.0) {
                        near_obs = 1; break;
                    }
                }
                if (!near_obs) need_sim = 0;
            }
        }
        if (need_sim) {
            double xb[6] = { x_n[0], x_n[1], x_n[2], x_n[3], x_n[4], x_n[5] };
            double wb = w_n, bb[2] = { b_n[0], b_n[1] };
            double dt_b = fast_m ? 0.05 : 0.02;
            double t_loc = 0.0;
            int max_b_it = fast_m ? 140 : 350;
            RespStateC bank_b[6];
            if (peer->peer_mode == 2) {
                init_resp_bank_c(peer, bank_b);
                int n_st = (int)ceil((elapsed_n + rp->act_delay) / 0.05);
                for (int j = 1; j < n_st; j++) step_resp_bank_c(bank_b, peer, xb, 0.05 * j, rp->k_veh);
                step_resp_bank_c(bank_b, peer, xb, elapsed_n + rp->act_delay, rp->k_veh);
            }
            ObsC brk_y[32], brk_a[32];
            if (coupled_live && obs_assert != NULL) {
                for (int oi = 0; oi < n_obs; oi++) { brk_y[oi] = obs[oi]; brk_a[oi] = obs_assert[oi]; }
            }
            const ObsC *brk_obs_y = (coupled_live && obs_assert != NULL) ? brk_y : obs;
            const ObsC *brk_obs_a = (coupled_live && obs_assert != NULL) ? brk_a : NULL;
            double b_mc = 99.0, b_ay = 0.0;
            double hard_chk = rp->hard + (fast_m ? 0.015 : 0.0);
            double ay_lim = rp->ay_max * (fast_m ? 1.05 : 1.03);
            int finite_ok = 1;
            for (int it = 0; it < max_b_it; it++) {
                if (!isfinite(xb[0] + xb[1] + xb[2] + xb[3] + xb[4] + xb[5])) { finite_ok = 0; break; }
                if (!fast_m && out_brake_X && out->n_brake < max_brake) {
                    out_brake_X[out->n_brake * 3] = xb[0];
                    out_brake_X[out->n_brake * 3 + 1] = xb[1];
                    out_brake_X[out->n_brake * 3 + 2] = xb[2];
                    out->n_brake++;
                }
                GeoC gb;
                clearance_c(xb, rd, brk_obs_y, brk_obs_a, n_obs, rp->hard, rp->obs_span, rp->curb_span, rp->delay, rp->act_delay, peer, bank_b, elapsed_n + t_loc, rp->k_veh, fast_m, coupled_live, &gb);
                if (gb.mg < brake_mg) brake_mg = gb.mg;
                if (gb.mc < b_mc) b_mc = gb.mc;
                double ay = xb[2] * xb[2] * fabs(xb[5]);
                if (ay > b_ay) b_ay = ay;
                if (xb[2] <= 1e-3) break;
                if (peer->peer_mode == 2) step_resp_bank_c(bank_b, peer, xb, elapsed_n + t_loc + dt_b + rp->act_delay, rp->k_veh);
                if (coupled_live && obs_assert != NULL) {
                    double sr_tmp[32];
                    step_coupled_branch_c(brk_y, n_obs, 0.85, xb, rd, dt_b, sr_tmp);
                    step_coupled_branch_c(brk_a, n_obs, 0.05, xb, rd, dt_b, sr_tmp);
                }
                double kr_b = road_k_c(rd, xb[0]);
                double d_b = 1.0 - kr_b * xb[1]; if (d_b < 0.35) d_b = 0.35;
                double k_eq = clamp_d(kr_b / d_b, -rp->k_lim, rp->k_lim);
                double w_des = sat_c2_d(3.2 * (k_eq - xb[5]) - 0.6 * xb[4] + 0.002 * gb.force, rp->eps * 0.8);
                double dw = sat_c2_d(w_des - wb, rp->c5_slew * dt_b);
                double j_b = clamp_d(-rp->j_brk, (rp->a_min - xb[3]) / dt_b, (3.0 - xb[3]) / dt_b);
                double u_b[2] = { j_b, wb + dw };
                double bn[2], mean[2];
                shaped_act_step_c(u_b, wb, bb, rp->tau, dt_b, bn, mean);
                double ur[2] = { mean[0] * rp->gain_sc, mean[1] * rp->gain_sc + rp->act_bias };
                if (fast_m) step_plant_fast_c(xb, ur, rd, rp->a_min, rp->k_lim, rp->ay_drift, dt_b);
                else step_plant_rk4_c(xb, ur, rd, rp->a_min, rp->k_lim, rp->ay_drift, dt_b);
                bb[0] = bn[0]; bb[1] = bn[1]; wb = u_b[1];
                t_loc += dt_b;
            }
            int stopped_ok = finite_ok && (xb[2] <= 0.10);
            int kappa_ok = finite_ok && (fabs(xb[5]) <= rp->k_lim + 1e-5);
            brake_safe = (finite_ok && stopped_ok && kappa_ok && brake_mg > hard_chk && b_mc > hard_chk && b_ay <= ay_lim) ? 1 : 0;
            /* Pure lexicographic violation stored in term_b_brake (NEVER added to term_cost!) */
            if (!finite_ok) {
                b_brake = 100.0;
            } else if (brake_safe) {
                b_brake = 0.0;
            } else {
                double g_v = hard_chk - brake_mg; if (g_v < 0.0) g_v = 0.0;
                double c_v = hard_chk - b_mc; if (c_v < 0.0) c_v = 0.0;
                double a_v = (b_ay > ay_lim ? (b_ay - ay_lim) : 0.0) / (rp->ay_max > 1.0 ? rp->ay_max : 1.0);
                double v_v = (!stopped_ok && xb[2] > 0.10) ? ((xb[2] - 0.10) / (rp->v_cruise > 1.0 ? rp->v_cruise : 1.0)) : 0.0;
                double k_v = (!kappa_ok && fabs(xb[5]) > rp->k_lim) ? ((fabs(xb[5]) - rp->k_lim) / (rp->k_lim > 0.05 ? rp->k_lim : 0.05)) : 0.0;
                b_brake = g_v + c_v + a_v + v_v + k_v;
            }
        }
    }

    /* Layer 2: Frozen nominal rollout (NOMINAL_C) */
    double t_tail = clamp_d(rp->term_tail_sec, 0.5, 4.0);
    double beta = rp->term_beta > 0.0 ? rp->term_beta : 0.0;
    double dt_t = fast_m ? 0.10 : 0.05;
    double s_tail_end = x_n[0] + fmax(35.0, (rp->v_cruise + 4.0) * t_tail + 20.0);
    double g_ds = 2.0;
    int rg_n = (int)ceil((s_tail_end - x_n[0] + 16.0) / g_ds) + 1;
    if (rg_n < 4) rg_n = 4;
    if (rg_n > 128) rg_n = 128;
    double rg_vcap[128], k_arr[128];
    for (int i = 0; i < rg_n; i++) k_arr[i] = road_k_c(rd, x_n[0] + i * g_ds);
    for (int i = 0; i < rg_n; i++) {
        double ka = fabs(k_arr[i]);
        int im = i > 0 ? i - 1 : 0;
        int ip = i + 1 < rg_n ? i + 1 : rg_n - 1;
        double dk = fabs(k_arr[ip] - k_arr[im]) / (2.0 * g_ds);
        double v_ay = ka > 0.002 ? sqrt(0.80 * rp->ay_max / ka) : rp->v_cruise;
        double v_rt = dk > 0.005 ? (0.75 * rp->eps) / dk : rp->v_cruise;
        double vc = rp->v_cruise;
        if (v_ay < vc) vc = v_ay;
        if (v_rt < vc) vc = v_rt;
        rg_vcap[i] = vc;
    }
    for (int i = rg_n - 2; i >= 0; i--) {
        double vb = sqrt(rg_vcap[i + 1] * rg_vcap[i + 1] + 2.0 * 2.35 * g_ds);
        if (vb < rg_vcap[i]) rg_vcap[i] = vb;
    }
    int k0_t = (int)floor(x_n[0] / KNOT_DS);
    int k1_t = (int)ceil((s_tail_end + 4.0) / KNOT_DS);
    int m_t = k1_t - k0_t + 1;
    if (m_t < 4) m_t = 4;
    if (m_t > 32) m_t = 32;
    double l_nom_arr[32], v_nom_arr[32];
    PolicyC pol_nom;
    pol_nom.k0 = k0_t; pol_nom.M = m_t;
    pol_nom.l_arr = l_nom_arr; pol_nom.v_knot = v_nom_arr;
    pol_nom.rg_s0 = x_n[0]; pol_nom.rg_gds = g_ds; pol_nom.rg_n = rg_n; pol_nom.rg_vcap = rg_vcap;
    for (int d = 0; d < 9; d++) pol_nom.c[d] = NOMINAL_C[d];
    for (int i = 0; i < m_t; i++) {
        l_nom_arr[i] = l_nom;
        double vr = eval_road_v_c(&pol_nom, (double)(k0_t + i) * KNOT_DS);
        v_nom_arr[i] = vr < rp->v_cruise ? vr : rp->v_cruise;
    }
    for (int i = m_t - 2; i >= 0; i--) {
        double vb = sqrt(v_nom_arr[i + 1] * v_nom_arr[i + 1] + 2.0 * 2.8 * KNOT_DS);
        if (vb < v_nom_arr[i]) v_nom_arr[i] = vb;
    }

    RolloutParamsC rp_tail = *rp;
    rp_tail.end_s = s_tail_end;
    double xt[6] = { x_n[0], x_n[1], x_n[2], x_n[3], x_n[4], x_n[5] };
    double wt = w_n, bt[2] = { b_n[0], b_n[1] }, lft = lf_n;
    RespStateC bank_t[6];
    if (peer->peer_mode == 2) {
        init_resp_bank_c(peer, bank_t);
        int n_st = (int)ceil((elapsed_n + rp->act_delay) / 0.05);
        for (int j = 1; j < n_st; j++) step_resp_bank_c(bank_t, peer, xt, 0.05 * j, rp->k_veh);
        step_resp_bank_c(bank_t, peer, xt, elapsed_n + rp->act_delay, rp->k_veh);
    }
    ObsC tail_y[32], tail_a[32];
    if (coupled_live && obs_assert != NULL) {
        for (int oi = 0; oi < n_obs; oi++) { tail_y[oi] = obs[oi]; tail_a[oi] = obs_assert[oi]; }
    }
    const ObsC *tail_obs_y = (coupled_live && obs_assert != NULL) ? tail_y : obs;
    const ObsC *tail_obs_a = (coupled_live && obs_assert != NULL) ? tail_a : NULL;

    double obs_pref = rp->hard + (rp->obs_span < 0.48 ? rp->obs_span : 0.48);
    double curb_pref = rp->hard + 0.28;
    double ay_m = rp->ay_max > 1.0 ? rp->ay_max : 1.0;
    double tau_loc = 0.0, j_tail = 0.0, tail_mg = 99.0;
    int use_held = rp->tc_ms >= 20.0;
    int max_t_it = (int)ceil(t_tail / dt_t) + 2;

    for (int it = 0; it < max_t_it; it++) {
        if (tau_loc >= t_tail - 1e-9) break;
        double h = t_tail - tau_loc; if (h > dt_t) h = dt_t;
        double t_cur = elapsed_n + tau_loc;
        double disc = exp(-beta * tau_loc);
        GeoC gt;
        clearance_c(xt, rd, tail_obs_y, tail_obs_a, n_obs, rp->hard, rp->obs_span, rp->curb_span, rp->delay, rp->act_delay, peer, bank_t, t_cur, rp->k_veh, fast_m, coupled_live, &gt);
        if (gt.mg < tail_mg) tail_mg = gt.mg;
        if (!fast_m && out_tail_X && out_tail_t && out->n_tail < max_tail) {
            for (int j = 0; j < 6; j++) out_tail_X[out->n_tail * 6 + j] = xt[j];
            out_tail_t[out->n_tail] = t_cur;
            out->n_tail++;
        }
        double ay = xt[2] * xt[2] * fabs(xt[5]);
        double dO = obs_pref - gt.mg; if (dO < 0.0) dO = 0.0;
        double dC = curb_pref - gt.mc; if (dC < 0.0) dC = 0.0;
        double hO = gt.mg <= rp->hard ? 900.0 * (rp->hard - gt.mg + 0.08) * (rp->hard - gt.mg + 0.08) : 0.0;
        double hC = gt.mc <= rp->hard ? 1000.0 * (rp->hard - gt.mc + 0.08) * (rp->hard - gt.mc + 0.08) : 0.0;
        double v_des = eval_road_v_c(&pol_nom, xt[0]);
        double v_def = v_des - xt[2]; if (v_def < 0.0) v_def = 0.0;
        double vd2 = v_des * v_des; if (vd2 < 9.0) vd2 = 9.0;
        double dl = xt[1] - l_nom;
        double rt_pen = (AD_RIGHT_TURN_DIV_L + 0.35) - xt[1]; if (rt_pen < 0.0) rt_pen = 0.0;
        double wh = disc * h;
        j_tail += wh * (
            26.0 * dO * dO + 34.0 * dC * dC + hO + hC
            + 0.35 * (ay / ay_m) * (ay / ay_m)
            + 2.4 * (v_def * v_def) / vd2
            + 0.24 * dl * dl + 2.4 * rt_pen * rt_pen
        );
        if (peer->peer_mode == 2) step_resp_bank_c(bank_t, peer, xt, t_cur + h + rp->act_delay, rp->k_veh);
        if (coupled_live && obs_assert != NULL) {
            double sr_y[32], sr_a[32];
            step_coupled_branch_c(tail_y, n_obs, 0.85, xt, rd, h, sr_y);
            step_coupled_branch_c(tail_a, n_obs, 0.05, xt, rd, h, sr_a);
            double soc_sum = gt.cvar_rate;
            for (int oi = 0; oi < n_obs; oi++) {
                soc_sum += tail_y[oi].w_yield * sr_y[oi] + tail_y[oi].w_assert * sr_a[oi];
            }
            j_tail += wh * soc_sum / (1.0 + 0.20 * t_cur * t_cur);
        }
        double ut[2], lfn, limt;
        forward_c(xt, bt, wt, lft, h, &rp_tail, &pol_nom, rd, peer, &gt, 0.0, t_cur, ut, &lfn, &limt);
        j_tail += disc * 1.8 * fabs(ut[1] - wt);
        double bn[2], mean[2];
        if (use_held) held_input_c(ut, wt, bt, rp->tau, h, bn, mean);
        else shaped_act_step_c(ut, wt, bt, rp->tau, h, bn, mean);
        double ur[2] = { mean[0] * rp->gain_sc, mean[1] * rp->gain_sc + rp->act_bias };
        if (fast_m) step_plant_fast_c(xt, ur, rd, rp->a_min, rp->k_lim, rp->ay_drift, h);
        else step_plant_rk4_c(xt, ur, rd, rp->a_min, rp->k_lim, rp->ay_drift, h);
        bt[0] = bn[0]; bt[1] = bn[1]; wt = ut[1]; lft = lfn;
        tau_loc += h;
    }
    if (!fast_m && out_tail_X && out_tail_t && out->n_tail < max_tail) {
        for (int j = 0; j < 6; j++) out_tail_X[out->n_tail * 6 + j] = xt[j];
        out_tail_t[out->n_tail] = elapsed_n + tau_loc;
        out->n_tail++;
    }

    double v_road_end = eval_road_v_c(&pol_nom, xt[0]);
    double k_road_end = road_k_c(rd, xt[0]);
    eval_lyap_c(xt, l_nom, v_road_end, k_road_end, rp, out);
    out->term_j_tail = j_tail;
    out->term_b_brake = b_brake; /* stores physical brake_violation for lexicographic ranking */
    out->term_brake_safe = brake_safe;
    out->term_brake_mg = brake_mg;
    out->term_tail_mg = tail_mg;
    out->term_cost = j_tail + out->term_v_res;
}

/* Main exported entry point supporting both fast_mode=1 (RK2) and fast_mode=0 (exact RK4) */
void rollout_c(
    const double x0[6], double w0, const double b0[2], double lf0,
    const RolloutParamsC *rp, const RoadC *rd, const ObsC *obs, int n_obs,
    const PeerC *peer, const PolicyC *pol,
    double *out_X, int max_pts,
    double *out_U,
    double *out_tgrid,
    double *out_tail_X, double *out_tail_t, int max_tail,
    double *out_brake_X, int max_brake,
    RolloutOutC *out
) {
    int fast_m = rp->fast_mode;
    int max_it = fast_m ? 320 : 1200;
    if (max_it > max_pts) max_it = max_pts;

    double x[6] = { x0[0], x0[1], x0[2], x0[3], x0[4], x0[5] };
    double w = w0, b[2] = { b0[0], b0[1] }, lf = lf0;
    double elapsed = 0.0, pre_rem = rp->t_pre_use;
    double mg = 99.0, mc = 99.0, peak = 0.0, tv = 0.0;
    int reason = 0, has_fail = 0, waiting = 0, has_first = 0;
    double first_limit = 0.0;
    double interaction_loss = 0.0, hard_loss = 0.0;
    double t_resp = 0.0, t_order = 0.0, t_acc = 0.0, t_dev = 0.0;
    double t_obs = 0.0, t_edge = 0.0;
    double l2_clear = 0.0, lat_travel = 0.0, ay_int = 0.0, rturn_int = 0.0, v_loss_int = 0.0;

    double obs_pref = rp->hard + (rp->obs_span < 0.48 ? rp->obs_span : 0.48);
    double curb_pref = rp->hard + 0.28;
    double hard_chk = fast_m ? (rp->hard + 0.02) : rp->hard;
    double ay_chk = fast_m ? (rp->ay_max * 0.975) : (rp->ay_max + 1e-6);
    double ay_m = rp->ay_max > 1.0 ? rp->ay_max : 1.0;
    int use_held = rp->tc_ms >= 20.0;

    RespStateC bank[6];
    if (peer->peer_mode == 2) init_resp_bank_c(peer, bank);

    int coupled_on = (rp->game_mode == 1 && n_obs > 0 && n_obs <= 32);
    ObsC loc_obs_y[32], loc_obs_a[32];
    if (coupled_on) {
        for (int oi = 0; oi < n_obs; oi++) {
            loc_obs_y[oi] = obs[oi];
            loc_obs_a[oi] = obs[oi];
        }
    }
    const ObsC *obs_use = coupled_on ? loc_obs_y : obs;
    const ObsC *obs_assert_use = coupled_on ? loc_obs_a : NULL;

    out->has_fail = 0;
    out->mg_s = x[0]; out->mg_t = 0.0; out->mg_l = x[1]; out->mg_v = x[2]; out->mg_has_obs = 0;
    out->mc_s = x[0]; out->mc_t = 0.0; out->mc_l = x[1]; out->mc_v = x[2]; out->mc_side = 0;
    out->ay_s = x[0]; out->ay_t = 0.0; out->ay_l = x[1]; out->ay_v = x[2]; out->ay_k = x[5];

    int n_pts = 0;
    for (int i = 0; i < max_it; i++) {
        double s = x[0], l = x[1], v = x[2], a = x[3], e = x[4], k = x[5];
        GeoC geo;
        clearance_c(x, rd, obs_use, obs_assert_use, n_obs, rp->hard, rp->obs_span, rp->curb_span, rp->delay, rp->act_delay, peer, bank, elapsed, rp->k_veh, fast_m, coupled_on, &geo);
        if (geo.mg < mg) {
            mg = geo.mg;
            out->mg_s = s; out->mg_t = elapsed; out->mg_l = l; out->mg_v = v;
            out->mg_obs_l = geo.obs_l; out->mg_obs_s = geo.obs_s; out->mg_has_obs = geo.has_obs;
        }
        if (geo.mc < mc) {
            mc = geo.mc;
            out->mc_s = s; out->mc_t = elapsed; out->mc_l = l; out->mc_v = v;
            out->mc_side = geo.mr <= geo.ml ? 1 : -1;
        }
        double ay = v * v * fabs(k);
        if (ay > peak) {
            peak = ay;
            out->ay_s = s; out->ay_t = elapsed; out->ay_l = l; out->ay_v = v; out->ay_k = k;
        }
        if (out_X) {
            for (int j = 0; j < 6; j++) out_X[n_pts * 6 + j] = x[j];
        }
        if (out_tgrid) out_tgrid[n_pts] = elapsed;
        n_pts++;

        if (!isfinite(s + l + v + a + e + k)) {
            reason = 1;
            if (!has_fail) {
                has_fail = 1;
                out->fail_s = (out_X && n_pts > 1) ? out_X[(n_pts - 2) * 6] : x0[0];
                out->fail_t = elapsed; out->fail_l = x0[1]; out->fail_v = x0[2]; out->fail_e = x0[4]; out->fail_k = x0[5];
                out->fail_mg = geo.mg; out->fail_mc = geo.mc; out->fail_ay = 0.0;
                out->fail_obs_l = geo.obs_l; out->fail_obs_s = geo.obs_s; out->fail_has_obs = geo.has_obs; out->fail_curb_side = 0;
            }
            break;
        }
        if (fabs(k) > rp->k_lim + 1e-7 && !reason) reason = 2;
        if (peak > ay_chk && !reason) reason = 3;
        if ((geo.mg <= hard_chk || geo.mc <= hard_chk) && !reason) reason = (geo.mg <= hard_chk) ? 4 : 5;
        if (peer->peer_mode == 2 && !reason) {
            double half = H_WID * fabs(cos(e));
            double sn_e = sin(e);
            double r1 = R_REAR * sn_e, p1 = -P_FRONT * sn_e;
            double lo_b = l - half - (r1 > p1 ? r1 : p1);
            double r2 = -R_REAR * sn_e, p2 = P_FRONT * sn_e;
            double hi_b = l + half + (r2 > p2 ? r2 : p2);
            if (lo_b < AD_RIGHT_TURN_DIV_L) reason = 6;
            double nose = s + P_FRONT + H_WID * fabs(sn_e);
            double tail = s - R_REAR - H_WID * fabs(sn_e);
            if (!reason && rp->nav_s != 0.0) {
                int on_sol = (nose >= rp->nav_s - SOLID_LENGTH && tail <= rp->nav_s)
                          || (nose >= rp->nav_s + rp->nav_gap - SOLID_LENGTH && tail <= rp->nav_s + rp->nav_gap);
                if (on_sol && lo_b < 1.25 && hi_b > 1.25) reason = 7;
            }
            if (!reason && peer->straight && hi_b > 1.25) reason = 8;
        }
        if (!has_fail && reason) {
            has_fail = 1;
            out->fail_s = s; out->fail_t = elapsed; out->fail_l = l; out->fail_v = v; out->fail_e = e; out->fail_k = k;
            out->fail_mg = geo.mg; out->fail_mc = geo.mc; out->fail_ay = ay;
            out->fail_obs_l = geo.obs_l; out->fail_obs_s = geo.obs_s; out->fail_has_obs = geo.has_obs;
            out->fail_curb_side = geo.mr <= geo.ml ? 1 : -1;
        }
        if (s >= rp->end_s || (!fast_m && reason)) break;
        if (rp->horizon_mode == 1 && rp->fixed_t_plan > 0.5 && elapsed >= rp->fixed_t_plan) break;

        int queue = 0;
        if (peer->peer_mode == 2 && peer->straight) {
            if ((peer->has_stop_demo && stop_fraction_d(0.005 * (double)peer->peer_step + elapsed, peer->stop_demo) < 0.03)
                || (!peer->first && geo.has_peer_box && geo.peer_s > s && geo.peer_v < 0.65)) {
                queue = 1;
            }
        }
        int stopped = queue && v < 0.13 && fabs(a) < 0.50;
        int following = (peer->peer_mode == 2 && peer->straight && !peer->first);
        int creep = following && peer->move < 0.5 && elapsed >= 5.0 && v < 2.5
                    && geo.has_peer_box && (geo.peer_s - s > VEH_LEN + 1.3 + 0.55 * v + v * v / 5.6)
                    && geo.mg > rp->hard + 0.3 && fabs(a) < 1.0;
        if (elapsed >= 1.55 && (stopped || creep)) { waiting = 1; break; }
        if (!queue && elapsed > rp->t_pre_use + 1.2 && i >= 20 && v < 0.10 && fabs(w) < 0.03
            && (out_X && (s - out_X[(i - 20) * 6] < 0.18)) && (rp->end_s - s > 1.0)) {
            reason = 9;
            if (!has_fail) {
                has_fail = 1;
                out->fail_s = s; out->fail_t = elapsed; out->fail_l = l; out->fail_v = v; out->fail_e = e; out->fail_k = k;
                out->fail_mg = geo.mg; out->fail_mc = geo.mc; out->fail_ay = ay;
                out->fail_obs_l = geo.obs_l; out->fail_obs_s = geo.obs_s; out->fail_has_obs = geo.has_obs;
                out->fail_curb_side = geo.mr <= geo.ml ? 1 : -1;
            }
            break;
        }

        double mesh;
        if (pre_rem > 0.01) mesh = 0.06;
        else if (fast_m) {
            double v15 = v > 1.5 ? v : 1.5;
            mesh = ((geo.mg < 1.5 || geo.mc < 0.4) ? 0.55 : 1.05) / v15;
            if (mesh > 0.12) mesh = 0.12;
        } else {
            double v12 = v > 1.2 ? v : 1.2;
            mesh = 0.55 / v12;
            if (mesh > 0.075) mesh = 0.075;
        }
        double h = use_held ? (rp->tc_ms * 0.001) : mesh;

        if (geo.has_peer_box && peer->peer_mode != 0) {
            t_resp += h * geo.mode_loss;
            if (elapsed < 5.0) {
                double dh = (5.0 - elapsed) < h ? (5.0 - elapsed) : h;
                interaction_loss += dh * geo.mode_loss;
            }
            double og = (s - geo.peer_s) * (peer->first ? 1.0 : -1.0);
            double od = 5.0 - og; if (od < 0.0) od = 0.0;
            t_order += h * 0.20 * peer->move * od * od;
            t_acc += h * 0.08 * a * a;
            t_dev += h * 0.40 * l * l;
        }
        double dO = obs_pref - geo.mg; if (dO < 0.0) dO = 0.0;
        double dC = curb_pref - geo.mc; if (dC < 0.0) dC = 0.0;
        double hO = geo.mg <= rp->hard ? 900.0 * (rp->hard - geo.mg + 0.08) * (rp->hard - geo.mg + 0.08) : 0.0;
        double hC = geo.mc <= rp->hard ? 1000.0 * (rp->hard - geo.mc + 0.08) * (rp->hard - geo.mc + 0.08) : 0.0;
        t_obs += h * 26.0 * dO * dO;
        t_edge += h * 34.0 * dC * dC;
        hard_loss += h * (hO + hC);
        l2_clear += h * (s < rp->last_vis_s ? 0.04 : 1.0) * l * l;
        lat_travel += h * fabs(v * sin(e));
        ay_int += h * (ay / ay_m) * (ay / ay_m);
        double rt_pen = (AD_RIGHT_TURN_DIV_L + 0.35) - l; if (rt_pen < 0.0) rt_pen = 0.0;
        rturn_int += h * rt_pen * rt_pen;
        double v_des = eval_road_v_c(pol, s);
        double v_def = v_des - v; if (v_def < 0.0) v_def = 0.0;
        double vd2 = v_des * v_des; if (vd2 < 9.0) vd2 = 9.0;
        v_loss_int += h * (v_def * v_def) / vd2;

        if (peer->peer_mode == 2) step_resp_bank_c(bank, peer, x, elapsed + h + rp->act_delay, rp->k_veh);
        if (coupled_on) {
            double sr_y[32], sr_a[32];
            step_coupled_branch_c(loc_obs_y, n_obs, 0.85, x, rd, h, sr_y);
            step_coupled_branch_c(loc_obs_a, n_obs, 0.05, x, rd, h, sr_a);
            double soc_sum = geo.cvar_rate;
            for (int oi = 0; oi < n_obs; oi++) {
                soc_sum += loc_obs_y[oi].w_yield * sr_y[oi] + loc_obs_y[oi].w_assert * sr_a[oi];
            }
            double soc = h * soc_sum / (1.0 + 0.20 * elapsed * elapsed);
            t_resp += soc;
            if (elapsed < 5.0) interaction_loss += soc;
        }

        double u[2], lf_next, lim_val;
        forward_c(x, b, w, lf, h, rp, pol, rd, peer, &geo, pre_rem, elapsed, u, &lf_next, &lim_val);
        if (!has_first) { has_first = 1; first_limit = lim_val; }
        if (out_U) {
            out_U[(n_pts - 1) * 2] = u[0];
            out_U[(n_pts - 1) * 2 + 1] = u[1];
        }
        tv += fabs(u[1] - w);

        double bn[2], mean[2];
        if (use_held) held_input_c(u, w, b, rp->tau, h, bn, mean);
        else shaped_act_step_c(u, w, b, rp->tau, h, bn, mean);
        double u_real[2] = { mean[0] * rp->gain_sc, mean[1] * rp->gain_sc + rp->act_bias };
        if (fast_m) step_plant_fast_c(x, u_real, rd, rp->a_min, rp->k_lim, rp->ay_drift, h);
        else step_plant_rk4_c(x, u_real, rd, rp->a_min, rp->k_lim, rp->ay_drift, h);
        b[0] = bn[0]; b[1] = bn[1]; w = u[1]; lf = lf_next;
        pre_rem = pre_rem - h; if (pre_rem < 0.0) pre_rem = 0.0;
        elapsed += h;
    }

    double xe_arr[6];
    if (out_X) {
        for (int j = 0; j < 6; j++) xe_arr[j] = out_X[(n_pts - 1) * 6 + j];
    } else {
        for (int j = 0; j < 6; j++) xe_arr[j] = x[j];
    }
    const double *xe = xe_arr;
    int reached_time = (rp->horizon_mode == 1 && rp->fixed_t_plan > 0.5 && elapsed >= rp->fixed_t_plan);
    if (!waiting && !reached_time && xe[0] < rp->end_s && !reason) reason = 10;
    if (!has_fail && reason) {
        has_fail = 1;
        out->fail_s = xe[0]; out->fail_t = elapsed; out->fail_l = xe[1]; out->fail_v = xe[2];
        out->fail_e = xe[4]; out->fail_k = xe[5];
        out->fail_mg = mg; out->fail_mc = mc; out->fail_ay = xe[2] * xe[2] * fabs(xe[5]);
        out->fail_obs_l = out->mg_obs_l; out->fail_obs_s = out->mg_obs_s;
        out->fail_has_obs = out->mg_has_obs; out->fail_curb_side = out->mc_side;
    }

    double end_clear = xe[0] >= rp->last_vis_s ? 1.0 : 0.05;
    double follow_drop = 0.0;
    if (peer->peer_mode != 0 && peer->has_prev_limit && has_first) {
        double drop = peer->prev_limit - first_limit - 0.08;
        if (drop > 0.0) follow_drop = 40.0 * drop * drop;
    }

    out->valid = (reason == 0) ? 1 : 0;
    out->reason_code = reason;
    out->n_steps = n_pts;
    out->mg = mg; out->mc = mc; out->peak = peak; out->tv = tv;
    out->lat_travel = lat_travel; out->elapsed = elapsed;
    out->interaction_loss = interaction_loss; out->hard_loss = hard_loss;
    for (int j = 0; j < 6; j++) out->x_end[j] = xe[j];
    out->w_end = w; out->b_end[0] = b[0]; out->b_end[1] = b[1]; out->lf_end = lf;
    out->has_first = has_first; out->first_limit = first_limit;
    out->has_fail = has_fail;
    out->t_response = t_resp; out->t_order = t_order; out->t_acceleration = t_acc; out->t_deviation = t_dev;
    out->t_obstacle = t_obs; out->t_edge = t_edge; out->t_follow_drop = follow_drop;
    out->t_l2_clear = l2_clear; out->t_ay_int = ay_int; out->t_rturn_int = rturn_int; out->t_v_loss_int = v_loss_int;

    eval_terminal_c(xe, w, b, lf, elapsed, end_clear, rp, rd, obs_use, obs_assert_use, n_obs, coupled_on, peer, pol, out_tail_X, out_tail_t, max_tail, out_brake_X, max_brake, out);
}

/* Multi-core GCD parallel batch rollout (evaluates N policies in 1 C call across all CPU cores!) */
typedef struct {
    const double *x0;
    double w0;
    const double *b0;
    double lf0;
    const RolloutParamsC *rp;
    const RoadC *rd;
    const ObsC *obs;
    int n_obs;
    const PeerC *peer;
    int k0;
    int M;
    double rg_s0;
    double rg_gds;
    int rg_n;
    const double *rg_vcap;
    const double *batch_l;  /* [n_batch * M] */
    const double *batch_vk; /* [n_batch * M] */
    const double *batch_c;  /* [n_batch * 9] */
    int stride_pts;         /* 321 */
    double *batch_X;        /* [n_batch * stride_pts * 6] */
    double *batch_U;        /* [n_batch * stride_pts * 2] */
    double *batch_tgrid;    /* [n_batch * stride_pts] */
    RolloutOutC *batch_out; /* [n_batch] */
} BatchCtxC;

static void batch_worker_c(void *ctx_ptr, size_t idx) {
    const BatchCtxC *ctx = (const BatchCtxC *)ctx_ptr;
    PolicyC pol;
    pol.k0 = ctx->k0;
    pol.M = ctx->M;
    pol.l_arr = ctx->batch_l + idx * (size_t)ctx->M;
    pol.v_knot = ctx->batch_vk + idx * (size_t)ctx->M;
    pol.rg_s0 = ctx->rg_s0;
    pol.rg_gds = ctx->rg_gds;
    pol.rg_n = ctx->rg_n;
    pol.rg_vcap = ctx->rg_vcap;
    const double *csrc = ctx->batch_c + idx * 9;
    for (int d = 0; d < 9; d++) pol.c[d] = csrc[d];

    RolloutParamsC rp_loc = *(ctx->rp);
    if (rp_loc.t_pre_use < 0.0) {
        /* Negative sentinel means compute from pol.c[7] (tPreSteer) */
        rp_loc.t_pre_use = pol.c[7];
    }
    size_t p_off = idx * (size_t)ctx->stride_pts;
    rollout_c(
        ctx->x0, ctx->w0, ctx->b0, ctx->lf0,
        &rp_loc, ctx->rd, ctx->obs, ctx->n_obs, ctx->peer, &pol,
        ctx->batch_X + p_off * 6, ctx->stride_pts,
        ctx->batch_U + p_off * 2,
        ctx->batch_tgrid + p_off,
        NULL, NULL, 0, NULL, 0,
        ctx->batch_out + idx
    );
}

void batch_rollout_c(
    int n_batch,
    const double x0[6], double w0, const double b0[2], double lf0,
    const RolloutParamsC *rp, const RoadC *rd, const ObsC *obs, int n_obs,
    const PeerC *peer,
    int k0, int M, double rg_s0, double rg_gds, int rg_n, const double *rg_vcap,
    const double *batch_l, const double *batch_vk, const double *batch_c,
    int stride_pts,
    double *batch_X, double *batch_U, double *batch_tgrid,
    RolloutOutC *batch_out
) {
    if (n_batch <= 0) return;
    BatchCtxC ctx = {
        x0, w0, b0, lf0, rp, rd, obs, n_obs, peer,
        k0, M, rg_s0, rg_gds, rg_n, rg_vcap,
        batch_l, batch_vk, batch_c, stride_pts,
        batch_X, batch_U, batch_tgrid, batch_out
    };
#ifdef __APPLE__
    if (n_batch >= 8) {
        dispatch_apply_f((size_t)n_batch, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &ctx, batch_worker_c);
        return;
    }
#endif
    for (int i = 0; i < n_batch; i++) batch_worker_c(&ctx, (size_t)i);
}
