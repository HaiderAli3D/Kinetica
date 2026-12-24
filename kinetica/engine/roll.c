/* The strike rollouts of engine/strike.py, four arms at a time (AVX2).

   Compiled by engine/kernel.py with gcc the first time it is needed. Planner._roll_numpy is the same
   calculation in numpy: the two are held equal by a test, so change them together.
   Every result is simulated. */
#include <immintrin.h>
#include <math.h>

typedef __m256d V;
#define W 4
#define SET(x) _mm256_set1_pd(x)
#define MAX(a, b) _mm256_max_pd(a, b)
#define MIN(a, b) _mm256_min_pd(a, b)
#define SQRT(a) _mm256_sqrt_pd(a)
#define ABS(a) _mm256_andnot_pd(SET(-0.0), a)
#define GT(a, b) _mm256_cmp_pd(a, b, _CMP_GT_OQ)
#define LT(a, b) _mm256_cmp_pd(a, b, _CMP_LT_OQ)
#define AND(a, b) _mm256_and_pd(a, b)
#define OR(a, b) _mm256_or_pd(a, b)
#define NOT(a) _mm256_andnot_pd(a, _mm256_castsi256_pd(_mm256_set1_epi64x(-1)))
#define SEL(m, a, b) _mm256_blendv_pd(b, a, m)          /* m ? a : b */
#define SIGNED(a, b) _mm256_or_pd(a, _mm256_and_pd(b, SET(-0.0)))   /* a >= 0, with the sign of b */
#define LOAD(p) _mm256_loadu_pd(p)
#define STORE(p, v) _mm256_storeu_pd(p, v)

typedef struct {
    double l1, l2, g, rotor[4], body[4][10];
    double lim[4], qmin[4], qmax[4], smin[4], smax[4], eta[4], back[4], fc[4], fv[4], ws[4], kcu[4], sat[4], rated[4];
    double kt[4], ohm[4], holds[4];             /* torque per A rms, winding resistance, phase V rms the bus can hold off */
    double soft, damp, share, zone, tc, tp, lead, kdg[4], late[4], hold, step, rate, band, wtop, fixed_w, slow, most_u, most_w, cap_w, budget_w;
    double n[3], a1[3], a2[3], aim[3], half, k, nexp, damping, has_pad, thick, mu;
    double fist_r, fore_at[5], fore_r[5], boxes, box[2][6];             /* the last of the five is the elbow, for the pad only */
} Par;

long par_size(void) { return (long)(sizeof(Par) / sizeof(double)); }
int usable(void) { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); }

static inline void sincos4(V x, V *s, V *c) {
    /* reduction by pi/2 in two parts, then the usual minimax polynomials on [-pi/4, pi/4] */
    V k = _mm256_round_pd(x * SET(0.63661977236758134308), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    V r = x - k * SET(1.57079632679489655800) - k * SET(6.12323399573676603587e-17);
    V z = r * r;
    V ps = r + r * z * (SET(-1.66666666666666324348e-1) + z * (SET(8.33333333332248946124e-3) + z * (SET(-1.98412698298579493134e-4)
           + z * (SET(2.75573137070700676789e-6) + z * (SET(-2.50507602534068634195e-8) + z * SET(1.58969099521155010221e-10))))));
    V pc = SET(1.0) - SET(0.5) * z + z * z * (SET(4.16666666666666019037e-2) + z * (SET(-1.38888888888741095749e-3) + z * (SET(2.48015872894767294178e-5)
           + z * (SET(-2.75573143513906633035e-7) + z * (SET(2.08757232129817482790e-9) + z * SET(-1.13596475577881948265e-11))))));
    __m256i q = _mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k));
    V swap = _mm256_castsi256_pd(_mm256_slli_epi64(q, 63));                                 /* odd quarter */
    V sg = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_srli_epi64(q, 1), 63));
    V cg = _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_srli_epi64(_mm256_add_epi64(q, _mm256_set1_epi64x(1)), 1), 63));
    *s = _mm256_xor_pd(SEL(swap, pc, ps), sg);
    *c = _mm256_xor_pd(SEL(swap, ps, pc), cg);
}

static inline V tanh4(V x) {
    /* (1 - e) / (1 + e) with e = exp(-2 |x|) */
    V a = MIN(ABS(x), SET(20.0)) * SET(-2.0);
    V k = _mm256_round_pd(a * SET(1.44269504088896340736), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    V r = a - k * SET(6.93147180559945286227e-1);
    V p = SET(1.0) + r * (SET(1.0) + r * (SET(0.5) + r * (SET(1.0 / 6) + r * (SET(1.0 / 24) + r * (SET(1.0 / 120) + r * (SET(1.0 / 720)
          + r * (SET(1.0 / 5040) + r * SET(1.0 / 40320))))))));
    __m256i e = _mm256_slli_epi64(_mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k)), _mm256_set1_epi64x(1023)), 52);
    V ex = p * _mm256_castsi256_pd(e);
    V t = (SET(1.0) - ex) / (SET(1.0) + ex);
    return OR(t, AND(x, SET(-0.0)));
}

typedef struct { V M[10], h[4], x[3], J[4][3], elbow[3], sp, cp, sa, ca, sr, cr, se, ce; } Dyn;

/* a body's tensor times a vector; b: mass, first moment (3), tensor about the joint xx yy zz xy xz yz */
static inline void times(const double *b, V v0, V v1, V v2, V *o) {
    o[0] = SET(b[4]) * v0 + SET(b[7]) * v1 + SET(b[8]) * v2;
    o[1] = SET(b[7]) * v0 + SET(b[5]) * v1 + SET(b[9]) * v2;
    o[2] = SET(b[8]) * v0 + SET(b[9]) * v1 + SET(b[6]) * v2;
}

/* moment about the joint: angular speed o, angular acceleration l, the joint's own acceleration a with gravity in it */
static inline void moment(const double *b, const V *o, const V *l, const V *a, V *n) {
    V L[3], s0 = SET(b[1]), s1 = SET(b[2]), s2 = SET(b[3]);
    times(b, o[0], o[1], o[2], L);
    times(b, l[0], l[1], l[2], n);
    n[0] += o[1] * L[2] - o[2] * L[1] + s1 * a[2] - s2 * a[1];
    n[1] += o[2] * L[0] - o[0] * L[2] + s2 * a[0] - s0 * a[2];
    n[2] += o[0] * L[1] - o[1] * L[0] + s0 * a[1] - s1 * a[0];
}

/* BatchArm.dynamics of engine/batch.py, line for line */
static inline void dynamics(const Par *Z, const V *q, const V *w, Dyn *D) {
    V sp, cp, sa, ca, sr, cr, se, ce;
    sincos4(q[0], &sp, &cp); sincos4(q[1], &sa, &ca); sincos4(q[2], &sr, &cr); sincos4(q[3], &se, &ce);
    const double *A = Z->body[0], *B = Z->body[1], *U = Z->body[2], *F = Z->body[3];
    V wp = w[0], wa = w[1], wr = w[2], we = w[3];
    V l1 = SET(Z->l1), l2 = SET(Z->l2), g = SET(Z->g), zero = SET(0.0), two = SET(2.0);
    V pu0 = ca * cr, pu1 = -ca * sr, pu2 = -sa, au0 = -sr, au1 = -cr;
    V pf1 = ce * pu1 + se * pu2, pf2 = -se * pu1 + ce * pu2, af1 = ce * au1, af2 = -se * au1;
    V ob[3] = {wp * ca, -wa, -wp * sa}, ou[3] = {wp * pu0 + wa * au0, wp * pu1 + wa * au1, wp * pu2 + wr};
    V of[3] = {ou[0] + we, ce * ou[1] + se * ou[2], -se * ou[1] + ce * ou[2]};
    V ab[3] = {ob[2] * wa, zero, -ob[0] * wa}, al[3] = {cr * ab[0] + ou[1] * wr, -sr * ab[0] - ou[0] * wr, ab[2]};
    V aF[3] = {al[0], ce * al[1] + se * al[2] + of[2] * we, -se * al[1] + ce * al[2] - of[1] * we};
    V ub[3] = {g * sa * cp, g * sp, g * ca * cp}, uu[3] = {cr * ub[0] + sr * ub[1], -sr * ub[0] + cr * ub[1], ub[2]};
    V nB[3], nU[3], nF[3], P[3], Q[3], R[3];
    /* the two brackets */
    moment(B, ob, ab, ub, nB);
    V m00 = SET(A[4]) + SET(B[4]) * ca * ca + SET(B[6]) * sa * sa - SET(2.0 * B[8]) * ca * sa;
    V m10 = SET(B[9]) * sa - SET(B[7]) * ca;
    V h0 = g * (SET(A[2]) * cp - SET(A[3]) * sp) + ca * nB[0] - sa * nB[2];
    /* the upper arm */
    times(U, pu0, pu1, pu2, P); times(U, au0, au1, zero, Q);
    moment(U, ou, al, uu, nU);
    m00 += pu0 * P[0] + pu1 * P[1] + pu2 * P[2];
    m10 += au0 * P[0] + au1 * P[1];
    V m11 = SET(B[5]) + au0 * Q[0] + au1 * Q[1];
    h0 += pu0 * nU[0] + pu1 * nU[1] + pu2 * nU[2];
    V h1 = -nB[1] + au0 * nU[0] + au1 * nU[1], m20 = P[2], m21 = Q[2], m22 = SET(U[6]), h2 = nU[2];
    /* the forearm, about the elbow, and the elbow's own motion */
    V m = SET(F[0]), s0 = SET(F[1]), s1 = SET(F[2]), s2 = SET(F[3]);
    V vP0 = -l1 * pu1, vP1 = ce * l1 * pu0, vP2 = -se * l1 * pu0, vA0 = -l1 * au1, vA1 = ce * l1 * au0, vA2 = -se * l1 * au0;
    times(F, pu0, pf1, pf2, P); times(F, au0, af1, af2, Q); times(F, zero, se, ce, R);
    V xP0 = pf1 * s2 - pf2 * s1, xP1 = pf2 * s0 - pu0 * s2, xP2 = pu0 * s1 - pf1 * s0;                 /* joint axis x first moment */
    V xA0 = af1 * s2 - af2 * s1, xA1 = af2 * s0 - au0 * s2, xA2 = au0 * s1 - af1 * s0;
    V xR0 = se * s2 - ce * s1, xR1 = ce * s0, xR2 = -se * s0;
    D->M[0] = m00 + pu0 * P[0] + pf1 * P[1] + pf2 * P[2] + m * (vP0 * vP0 + vP1 * vP1 + vP2 * vP2) + two * (xP0 * vP0 + xP1 * vP1 + xP2 * vP2) + SET(Z->rotor[0]);
    D->M[1] = m10 + au0 * P[0] + af1 * P[1] + af2 * P[2] + m * (vA0 * vP0 + vA1 * vP1 + vA2 * vP2)
              + xA0 * vP0 + xA1 * vP1 + xA2 * vP2 + vA0 * xP0 + vA1 * xP1 + vA2 * xP2;
    D->M[2] = m11 + au0 * Q[0] + af1 * Q[1] + af2 * Q[2] + m * (vA0 * vA0 + vA1 * vA1 + vA2 * vA2) + two * (xA0 * vA0 + xA1 * vA1 + xA2 * vA2) + SET(Z->rotor[1]);
    D->M[3] = m20 + se * P[1] + ce * P[2] + xR0 * vP0 + xR1 * vP1 + xR2 * vP2;
    D->M[4] = m21 + se * Q[1] + ce * Q[2] + xR0 * vA0 + xR1 * vA1 + xR2 * vA2;
    D->M[5] = m22 + se * R[1] + ce * R[2] + SET(Z->rotor[2]);
    D->M[6] = P[0] - s2 * vP1 + s1 * vP2;
    D->M[7] = Q[0] - s2 * vA1 + s1 * vA2;
    D->M[8] = R[0];
    D->M[9] = SET(F[4] + Z->rotor[3]);
    V e0 = uu[0] - l1 * (al[1] + ou[0] * ou[2]), e1 = uu[1] + l1 * (al[0] - ou[1] * ou[2]), e2 = uu[2] + l1 * (ou[0] * ou[0] + ou[1] * ou[1]);
    V f[3] = {e0, ce * e1 + se * e2, -se * e1 + ce * e2};
    moment(F, of, aF, f, nF);
    V t0 = of[1] * s2 - of[2] * s1, t1 = of[2] * s0 - of[0] * s2, t2 = of[0] * s1 - of[1] * s0;
    V g0 = m * f[0] + aF[1] * s2 - aF[2] * s1 + of[1] * t2 - of[2] * t1;
    V g1 = m * f[1] + aF[2] * s0 - aF[0] * s2 + of[2] * t0 - of[0] * t2;
    V g2 = m * f[2] + aF[0] * s1 - aF[1] * s0 + of[0] * t1 - of[1] * t0;
    D->h[0] = h0 + pu0 * nF[0] + pf1 * nF[1] + pf2 * nF[2] + vP0 * g0 + vP1 * g1 + vP2 * g2;
    D->h[1] = h1 + au0 * nF[0] + af1 * nF[1] + af2 * nF[2] + vA0 * g0 + vA1 * g1 + vA2 * g2;
    D->h[2] = h2 + se * nF[1] + ce * nF[2];
    D->h[3] = nF[0];
    V ry = l2 * se, rz = -l1 - l2 * ce;
    D->sp = sp; D->cp = cp; D->sa = sa; D->ca = ca; D->sr = sr; D->cr = cr; D->se = se; D->ce = ce;
#define WORLD(out, a, b, c_) do { V b0 = cr * (a) - sr * (b), b1 = sr * (a) + cr * (b), b2 = (c_), c0 = ca * b0 - sa * b2, c2 = sa * b0 + ca * b2; \
        (out)[0] = c0; (out)[1] = cp * b1 - sp * c2; (out)[2] = sp * b1 + cp * c2; } while (0)
    WORLD(D->x, zero, ry, rz);
    WORLD(D->elbow, zero, zero, -l1);
    WORLD(D->J[0], pu1 * rz - pu2 * ry, -pu0 * rz, pu0 * ry);
    WORLD(D->J[1], au1 * rz, -au0 * rz, au0 * ry);
    WORLD(D->J[2], -ry, zero, zero);
    WORLD(D->J[3], zero, l2 * ce, l2 * se);
}

typedef struct { V a, b, c, d, e, f, i0, i1, i2, i3; } Fac;

static inline void factor(const V *M, Fac *F) {
    V one = SET(1.0);
    F->i0 = one / M[0];
    F->a = M[1] * F->i0; F->b = M[3] * F->i0; F->c = M[6] * F->i0;
    F->i1 = one / (M[2] - F->a * M[1]);
    V s = M[4] - F->b * M[1], t = M[7] - F->c * M[1];
    F->d = s * F->i1; F->e = t * F->i1;
    F->i2 = one / (M[5] - F->b * M[3] - F->d * s);
    V u = M[8] - F->c * M[3] - F->e * s;
    F->f = u * F->i2;
    F->i3 = one / (M[9] - F->c * M[6] - F->e * t - F->f * u);
}

static inline void solve(const Fac *F, const V *y, V *x) {
    V y0 = y[0], y1 = y[1] - F->a * y0, y2 = y[2] - F->b * y0 - F->d * y1;
    x[3] = (y[3] - F->c * y0 - F->e * y1 - F->f * y2) * F->i3;
    x[2] = y2 * F->i2 - F->f * x[3];
    x[1] = y1 * F->i1 - F->d * x[2] - F->e * x[3];
    x[0] = y0 * F->i0 - F->a * x[1] - F->b * x[2] - F->c * x[3];
}

static inline V box_gap(const double *b, V x, V y, V z, V r) {
    V dx = ABS(x - SET(b[0])) - SET(b[3]), dy = ABS(y - SET(b[1])) - SET(b[4]), dz = ABS(z - SET(b[2])) - SET(b[5]), o = SET(0.0);
    V ox = MAX(dx, o), oy = MAX(dy, o), oz = MAX(dz, o);
    return SQRT(ox * ox + oy * oy + oz * oz) + MIN(MAX(dx, MAX(dy, dz)), o) - r;
}

/* a vector of the upper arm's frame in the world's */
static inline void outward(const Dyn *D, V a, V b, V c, V *o) {
    V b0 = D->cr * a - D->sr * b, b1 = D->sr * a + D->cr * b, c2 = D->sa * b0 + D->ca * c;
    o[0] = D->ca * b0 - D->sa * c; o[1] = D->cp * b1 - D->sp * c2; o[2] = D->sp * b1 + D->cp * c2;
}

/* x^p for x > 0 in the lanes of on, 0 in the others */
static inline V power(V x, double p, V on) {
    if (p == 1.5) return AND(on, x * SQRT(MAX(x, SET(0.0))));
    double a[W];
    STORE(a, AND(on, MAX(x, SET(0.0))));
    for (int l = 0; l < W; l++) a[l] = a[l] > 0.0 ? pow(a[l], p) : 0.0;
    return LOAD(a);
}

/* how much of a ball r wide is over a side whose edge it is p inside of (p = half + r - |x|) */
static inline V over_side(V p, V r) { return MAX(MIN(p / (SET(2.0) * r), SET(1.0)), SET(0.0)); }

/* What the pad does to the forearm and elbow, five balls on the line from elbow to fist: as PadContact._forearm of physics/contact.py.
   Adds the joint torques. e, x: elbow and fist in the pad's frame (along a1, a2, n from the middle of the face). */
static inline void forearm(const Par *P, const Dyn *D, const V *w, const V *e, const V *x, V *tau) {
    V Je[2][3], zero = SET(0.0), one = SET(1.0), half = SET(P->half), thick = SET(P->thick), l1 = SET(P->l1);
    outward(D, l1 * D->ca * D->sr, l1 * D->ca * D->cr, zero, Je[0]);    /* the elbow's motion with pitch and abduction, as in dynamics() */
    outward(D, l1 * D->cr, -l1 * D->sr, zero, Je[1]);
    for (int f = 0; f < 5; f++) {
        V q = SET(P->fore_at[f]), r = SET(P->fore_r[f]);
        V a = e[0] + q * (x[0] - e[0]), b = e[1] + q * (x[1] - e[1]), s = e[2] + q * (x[2] - e[2]);
        V d = r - s, pa = half + r - ABS(a), pb = half + r - ABS(b), back = s + thick + r;
        V on = AND(AND(GT(d, zero), GT(back, zero)), AND(GT(pa, zero), GT(pb, zero)));
        if (!_mm256_movemask_pd(on)) continue;
        V over = _mm256_cmp_pd(MAX(ABS(a), ABS(b)), half, _CMP_LE_OQ), sa = over_side(pa, r), sb = over_side(pb, r);
        V face = OR(GT(s, zero), AND(over, GT(s, SET(-0.5) * thick))), first = LT(pa, pb), deep = over_side(d, r) * over_side(back, r);
        V pen = SEL(face, d, SEL(over, back, SEL(first, pa, pb))), share = SEL(OR(face, over), sa * sb, deep * SEL(first, sb, sa));
        V ga = SEL(OR(OR(face, over), NOT(first)), zero, SIGNED(one, a)), gb = SEL(OR(OR(face, over), first), zero, SIGNED(one, b));
        V gn = SEL(face, one, SEL(over, -one, zero)), g[3], j[4], rate = zero;
        for (int i = 0; i < 3; i++) g[i] = ga * SET(P->a1[i]) + gb * SET(P->a2[i]) + gn * SET(P->n[i]);
        for (int k = 0; k < 4; k++) {
            j[k] = zero;
            for (int i = 0; i < 3; i++) { V o = k < 2 ? Je[k][i] : zero; j[k] += g[i] * (o + q * (D->J[k][i] - o)); }
            rate -= j[k] * w[k];
        }
        V N = MAX(SET(P->k) * power(pen, P->nexp, on) * (one + SET(P->damping) * rate) * share, zero);
        for (int k = 0; k < 4; k++) tau[k] += N * j[k];
    }
}

/* The fist's rubbing on the face, for a push N at depth pen: as PadContact._rub. Adds the joint torques. */
static inline void rub(const Par *P, const Dyn *D, const Fac *F, const V *w, V N, V pen, double dt, V *tau) {
    V ax[4][3], zero = SET(0.0), one = SET(1.0), v[3] = {zero, zero, zero}, Jp[4][3], away = SET(-P->fist_r) + SET(0.5) * pen;
    V o[3] = {away * SET(P->n[0]), away * SET(P->n[1]), away * SET(P->n[2])};
    ax[0][0] = one; ax[0][1] = zero; ax[0][2] = zero;
    ax[1][0] = zero; ax[1][1] = -D->cp; ax[1][2] = -D->sp;
    outward(D, zero, zero, one, ax[2]);
    outward(D, one, zero, zero, ax[3]);
    for (int k = 0; k < 4; k++) {
        Jp[k][0] = D->J[k][0] + ax[k][1] * o[2] - ax[k][2] * o[1];
        Jp[k][1] = D->J[k][1] + ax[k][2] * o[0] - ax[k][0] * o[2];
        Jp[k][2] = D->J[k][2] + ax[k][0] * o[1] - ax[k][1] * o[0];
        for (int i = 0; i < 3; i++) v[i] += Jp[k][i] * w[k];
    }
    V along = v[0] * SET(P->n[0]) + v[1] * SET(P->n[1]) + v[2] * SET(P->n[2]);
    for (int i = 0; i < 3; i++) v[i] -= along * SET(P->n[i]);
    V s2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2], s = SQRT(s2) + SET(1e-12), j[4], y[4];
    for (int k = 0; k < 4; k++) j[k] = (Jp[k][0] * v[0] + Jp[k][1] * v[1] + Jp[k][2] * v[2]) / s;
    solve(F, j, y);
    V T = s * MIN(SET(P->mu) * N / SQRT(s2 + SET(P->slow * P->slow)), SET(0.7 / dt) / (j[0] * y[0] + j[1] * y[1] + j[2] * y[2] + j[3] * y[3] + SET(1e-12)));
    T = AND(T, GT(N, zero));
    for (int k = 0; k < 4; k++) tau[k] -= T * j[k];
}

/* What is left of each torque when the four motors may draw no more than `most` W, fixed loads out: the joints that drive are cut and
   those that brake spared, as in Drive.step. forced: those whose current comes from the motion, not from the supply. */
static inline void share_out(const Par *P, const V *u, const V *w, const V *forced, double most, V *left) {
    V zero = SET(0.0), one = SET(1.0), shaft = zero, drive = zero, other = zero, brake[4];
    for (int k = 0; k < 4; k++) {
        V a = ABS(u[k]), cur = a * (one + SET(P->sat[k]) * MAX(a - SET(P->rated[k]), zero)), cu = AND(SET(P->kcu[k]) * cur * cur, NOT(forced[k]));
        V pw = u[k] * w[k];
        brake[k] = MIN(MAX(-pw / SET(P->band), zero), one);         /* 0 drives, 1 brakes */
        shaft += MAX(pw, zero);
        drive += (one - brake[k]) * cu;
        other += brake[k] * cu;
    }
    V net = MAX(SET(most - P->fixed_w), zero), room = MAX(net - other, zero), hold = MIN(SQRT(net / MAX(other, SET(1e-9))), one);
    V sc = SEL(GT(shaft + drive, room), SET(2.0) * room / (shaft + SQRT(shaft * shaft + SET(4.0) * drive * room) + SET(1e-9)), one);
    for (int k = 0; k < 4; k++) left[k] = SEL(forced[k], one, sc + brake[k] * (hold - sc));
}

/* What motor k makes of a torque: its curve (tab), and past what the bus voltage can hold off its own braking, as Motor.forced. */
static inline V curve(const Par *P, const double *tab, long ntab, int k, V u, V w, V lim) {
    double f[W];
    STORE(f, MIN(ABS(w) * SET((ntab - 1) / P->wtop), SET(ntab - 1.0)));
    const double *row = tab + k * ntab;
    V av = MIN(_mm256_setr_pd(row[(long)f[0]], row[(long)f[1]], row[(long)f[2]], row[(long)f[3]]), lim);
    V top = SEL(GT(u * w, SET(0.0)), av, lim);
    return top;
}

static inline V own_brake(const Par *P, int k, V u, V w, V *forced) {
    V zero = SET(0.0), one = SET(1.0), emf = ABS(w) * SET(P->kt[k] / 3.0) - SET(P->holds[k]);
    *forced = zero;
    if (!_mm256_movemask_pd(GT(emf, zero))) return u;
    V b = MAX(emf, zero) * SET(P->kt[k] / P->ohm[k]), sg = SEL(GT(w, zero), one, -one);
    if (P->sat[k] > 0.0) {
        double c1 = 1.0 - P->sat[k] * P->rated[k];
        b = SEL(GT(b, SET(P->rated[k])), (SQRT(SET(c1 * c1) + SET(4.0 * P->sat[k]) * b) - SET(c1)) * SET(0.5 / P->sat[k]), b);
    }
    *forced = AND(GT(emf, zero), GT(u * sg, -b));
    return SEL(*forced, -sg * b, u);
}

/* Arms i0 to i1 of n. Arrays are laid out component by component, n long. tab: 4 rows of ntab torques.
   u0: the motors' torque at the start, NaN for what holds the arm still there. */
void roll(long n, long i0_, long i1_, const double *par, const double *tab, long ntab, const double *q0, const double *w0, const double *u0,
          const double *mu, const double *T, double t0, double t_max, double dt, double window, double *tc_, double *land, double *speed, double *side,
          double *force, double *over_, double *gap_, double *slip_, double *near_, double *meet_, double *qe, double *we, double *ue) {
    const Par *P = (const Par *)par;
    long steps = lround(t_max / dt), hold = lround(P->hold / dt);
    if (hold < 1) hold = 1;                                 /* the law is worked out once per control cycle and held */
    double inmost = P->fist_r;                              /* the widest ball: with fist and elbow further off the face, none touches */
    for (int f = 0; f < 5; f++) inmost = fmax(inmost, P->fore_r[f]);
    V DT = SET(dt), HALF = SET(0.5 * dt * (dt + P->step)), RAMP = SET(P->rate * dt), zero = SET(0.0), one = SET(1.0), inf = SET(INFINITY);
    for (long i = i0_; i < i1_; i += W) {
        long idx[W];
        double tmp[W], buf[13][W];
        for (int l = 0; l < W; l++) idx[l] = i + l < i1_ ? i + l : i1_ - 1;
#define GATHER(p) (tmp[0] = (p)[idx[0]], tmp[1] = (p)[idx[1]], tmp[2] = (p)[idx[2]], tmp[3] = (p)[idx[3]], LOAD(tmp))
        V q[4], w[4], was[4], m1 = GATHER(mu), m2 = GATHER(mu + n), TT = GATHER(T);
        for (int k = 0; k < 4; k++) { q[k] = GATHER(q0 + k * n); w[k] = GATHER(w0 + k * n); was[k] = GATHER(u0 + k * n); }
        V tc = inf, la0 = SET(9.0), la1 = SET(9.0), vn = zero, vs = zero, pk = zero, over = zero, off = zero, gap = SET(9.0), slip = zero, near = SET(9.0), meet = SET(-9.0);
        V ff[4], kd[4], wd[4], ff0[4], kd0[4], wd0[4];      /* the command in force, and the one before it */
        V nx = SET(P->n[0]), ny = SET(P->n[1]), nz = SET(P->n[2]);
        for (long s = 0; s < steps; s++) {
            double t = s * dt;
            Dyn D;
            Fac F;
            dynamics(P, q, w, &D);
            factor(D.M, &F);
            V jn[4];
            for (int k = 0; k < 4; k++) jn[k] = D.J[k][0] * nx + D.J[k][1] * ny + D.J[k][2] * nz;
            V rate = -(jn[0] * w[0] + jn[1] * w[1] + jn[2] * w[2] + jn[3] * w[3]);
            V r0 = D.x[0] - SET(P->aim[0]), r1 = D.x[1] - SET(P->aim[1]), r2 = D.x[2] - SET(P->aim[2]);
            V depth = -(r0 * nx + r1 * ny + r2 * nz);
            V open = _mm256_cmp_pd(tc, inf, _CMP_EQ_OQ), isnew = AND(GT(depth, zero), open);
            V s1 = r0 * SET(P->a1[0]) + r1 * SET(P->a1[1]) + r2 * SET(P->a1[2]), s2 = r0 * SET(P->a2[0]) + r1 * SET(P->a2[1]) + r2 * SET(P->a2[2]);
            if (_mm256_movemask_pd(isnew)) {
                V back = SEL(GT(rate, SET(0.1)), depth / MAX(rate, SET(0.1)), zero), v[3];
                for (int k = 0; k < 3; k++) v[k] = D.J[0][k] * w[0] + D.J[1][k] * w[1] + D.J[2][k] * w[2] + D.J[3][k] * w[3];
                V v1 = v[0] * SET(P->a1[0]) + v[1] * SET(P->a1[1]) + v[2] * SET(P->a1[2]), v2 = v[0] * SET(P->a2[0]) + v[1] * SET(P->a2[1]) + v[2] * SET(P->a2[2]);
                tc = SEL(isnew, SET(t) - back, tc);
                vn = SEL(isnew, rate, vn);
                vs = SEL(isnew, SQRT(v1 * v1 + v2 * v2), vs);
                la0 = SEL(isnew, s1 - back * v1, la0);
                la1 = SEL(isnew, s2 - back * v2, la1);
                open = _mm256_cmp_pd(tc, inf, _CMP_EQ_OQ);
            }
            if (_mm256_movemask_pd(_mm256_cmp_pd(tc + SET(window), SET(t), _CMP_LE_OQ)) == 15) break;
            V out = SET(-9.0);
            for (int k = 0; k < 4; k++) {
                out = MAX(out, MAX(q[k] - SET(P->qmax[k]), SET(P->qmin[k]) - q[k]));
                meet = MAX(meet, MAX(q[k] - SET(P->smax[k]), SET(P->smin[k]) - q[k]));       /* the blow counts too, not only the way there */
            }
            over = MAX(over, AND(out, open));
            for (int b = 0; b < (int)P->boxes && s % 4 == 0; b++) {
                V least = box_gap(P->box[b], D.x[0], D.x[1], D.x[2], SET(P->fist_r));
                for (int f = 0; f < 4; f++) {
                    V a = SET(P->fore_at[f]);
                    least = MIN(least, box_gap(P->box[b], D.elbow[0] + a * (D.x[0] - D.elbow[0]), D.elbow[1] + a * (D.x[1] - D.elbow[1]),
                                             D.elbow[2] + a * (D.x[2] - D.elbow[2]), SET(P->fore_r[f])));
                }
                gap = SEL(open, MIN(gap, least), gap);
            }
            static const int diag[4] = {0, 2, 5, 9};
            V u[4], forced[4];
            if (s == 0) for (int k = 0; k < 4; k++) {
                was[k] = SEL(_mm256_cmp_pd(was[k], was[k], _CMP_UNORD_Q), MAX(MIN(D.h[k], SET(P->lim[k])), SET(-P->lim[k])), was[k]);
                ff[k] = was[k]; kd[k] = wd[k] = zero;
            }
            if (s % hold == 0) {
                for (int k = 0; k < 4; k++) { ff0[k] = ff[k]; kd0[k] = kd[k]; wd0[k] = wd[k]; }
                V go = MAX(one - SET(t + t0 + 0.5 * P->hold) / TT, zero), g1 = m1 * go, g2 = m2 * go, y[4], c[4], big = zero;
                V d0 = g1 * SET(P->a1[0]) + g2 * SET(P->a2[0]) - nx, d1 = g1 * SET(P->a1[1]) + g2 * SET(P->a2[1]) - ny,
                  d2 = g1 * SET(P->a1[2]) + g2 * SET(P->a2[2]) - nz;
                for (int k = 0; k < 4; k++) y[k] = D.J[k][0] * d0 + D.J[k][1] * d1 + D.J[k][2] * d2;
                solve(&F, y, c);
                for (int k = 0; k < 4; k++) big = MAX(big, ABS(c[k]));
                V cm = SET(P->soft) * (big + SET(1e-9));
                for (int k = 0; k < 4; k++) {
                    V lim = SET(P->lim[k]), Md = D.M[diag[k]], sg = MAX(MIN(c[k] / cm, one), SET(-1.0));
                    ff[k] = lim * sg + (one - ABS(sg)) * (D.h[k] - SET(P->damp) * Md * w[k]);
                    /* near a joint limit: no faster than the joint can still stop from, in a band tc wide. Past it: back at that speed.
                       Board.brake: the damping that does it is closed in the motor, as far as kdg goes */
                    V at = q[k] + SET(P->lead) * w[k], hi = SET(P->qmax[k]) - at, lo = at - SET(P->qmin[k]), a2_ = SET(2.0 * P->share) * lim / Md, by = Md / SET(P->tc);
                    V fast_hi = SIGNED(MIN(SQRT(a2_ * ABS(hi)), ABS(hi) / SET(P->tp)), hi), fast_lo = SIGNED(MIN(SQRT(a2_ * ABS(lo)), ABS(lo) / SET(P->tp)), lo);
                    V to_hi = D.h[k] + by * (fast_hi - w[k]), to_lo = D.h[k] - by * (fast_lo + w[k]);
                    V at_hi = AND(LT(hi, SET(P->zone)), GT(ff[k], to_hi));
                    ff[k] = SEL(at_hi, MAX(to_hi, -lim), ff[k]);
                    V at_lo = AND(LT(lo, SET(P->zone)), LT(ff[k], to_lo));
                    ff[k] = SEL(at_lo, MIN(to_lo, lim), ff[k]);
                    ff[k] = MAX(MIN(ff[k], lim), -lim);
                    kd[k] = AND(MIN(by, SET(P->kdg[k])), OR(at_hi, at_lo));
                    wd[k] = SEL(at_lo, -fast_lo, fast_hi);
                }
                if (P->budget_w > 0.0) {
                    V can[4], left[4];
                    for (int k = 0; k < 4; k++) {
                        V top = curve(P, tab, ntab, k, ff[k], w[k], SET(P->lim[k]));
                        can[k] = own_brake(P, k, MAX(MIN(ff[k], top), -top), w[k], &forced[k]);
                    }
                    share_out(P, can, w, forced, P->budget_w, left);
                    for (int k = 0; k < 4; k++) ff[k] = SEL(forced[k], ff[k], can[k] * left[k]);
                }
                /* as Board._damped: the command that gives this torque now, inside the fields of a CAN frame */
                V fu = SET(P->most_u), fw = SET(P->most_w);
                for (int k = 0; k < 4; k++) {
                    V u_ = ff[k], on = GT(kd[k], zero), f = u_ - kd[k] * (wd[k] - w[k]), cut = AND(on, GT(ABS(f), fu));
                    f = MAX(MIN(f, fu), -fu);
                    wd[k] = SEL(cut, w[k] + (u_ - f) / MAX(kd[k], SET(1e-9)), wd[k]);
                    V far = AND(on, GT(ABS(wd[k]), fw));
                    wd[k] = SEL(far, SIGNED(fw, wd[k]), wd[k]);
                    ff[k] = SEL(far, MAX(MIN(u_ - kd[k] * (wd[k] - w[k]), fu), -fu), f);
                }
            }
            for (int k = 0; k < 4; k++) {
                V lim = SET(P->lim[k]);
                u[k] = MAX(MIN(ff[k] + kd[k] * (wd[k] - w[k]), lim), -lim);
                /* the bus speaks to one motor after another: until its turn comes, a motor goes on with the command before */
                double old = (P->late[k] - (s % hold) * dt) / dt;
                if (old > 0.0) {
                    V part = SET(fmin(old, 1.0));
                    u[k] = part * MAX(MIN(ff0[k] + kd0[k] * (wd0[k] - w[k]), lim), -lim) + (one - part) * u[k];
                }
                /* the motor gets there at torque_rate: the mean over the step acts, the end is where the next one starts */
                V go_ = MAX(MIN(u[k] - was[k], RAMP), -RAMP), end = was[k] + go_;
                u[k] = was[k] + go_ * (one - SET(0.5) * ABS(go_) / RAMP);
                V top = curve(P, tab, ntab, k, u[k], w[k], lim);
                u[k] = MAX(MIN(u[k], top), -top);
                was[k] = MAX(MIN(end, top), -top);
                u[k] = own_brake(P, k, u[k], w[k], &forced[k]);
            }
            if (P->cap_w > 0.0) {
                V left[4];
                share_out(P, u, w, forced, P->cap_w, left);
                for (int k = 0; k < 4; k++) u[k] = u[k] * left[k];
            }
            V tau[4], acc[4];
            for (int k = 0; k < 4; k++) {
                V th = tanh4(w[k] / SET(P->ws[k])), dr = SEL(GT(u[k], zero), th, SEL(LT(u[k], zero), -th, zero));
                V gn = SEL(LT(dr, zero), one - SET(P->back[k] - 1.0) * dr, one + SET(P->eta[k] - 1.0) * dr);
                tau[k] = gn * u[k] - SET(P->fc[k]) * th - SET(P->fv[k]) * w[k] - D.h[k];
            }
            if (P->has_pad > 0.0) {
                V hit = NOT(open), wide = SET(P->half + P->fist_r), fr = SET(P->fist_r);
                V share = over_side(wide - ABS(s1), fr) * over_side(wide - ABS(s2), fr);
                off = OR(off, AND(hit, NOT(GT(share, zero))));               /* slid off the edge: that contact is over */
                V use = AND(AND(hit, NOT(off)), GT(depth, zero)), e1 = s1 - la0, e2 = s2 - la1;
                slip = SEL(AND(use, LT(SET(t), tc + SET(window))), SQRT(e1 * e1 + e2 * e2), slip);
                if (_mm256_movemask_pd(use)) {
                    V N = MAX(SET(P->k) * power(depth, P->nexp, use) * (one + SET(P->damping) * rate) * share, zero);
                    pk = MAX(pk, AND(N, LT(SET(t), tc + SET(window))));
                    for (int k = 0; k < 4; k++) tau[k] += N * jn[k];
                    if (P->mu > 0.0) rub(P, &D, &F, w, N, depth, dt, tau);
                }
                V rx = D.elbow[0] - SET(P->aim[0]), ry = D.elbow[1] - SET(P->aim[1]), rz = D.elbow[2] - SET(P->aim[2]);
                V eb[3] = {rx * SET(P->a1[0]) + ry * SET(P->a1[1]) + rz * SET(P->a1[2]), rx * SET(P->a2[0]) + ry * SET(P->a2[1]) + rz * SET(P->a2[2]),
                           rx * nx + ry * ny + rz * nz + fr}, xb[3] = {s1, s2, fr - depth};
                V low = LT(MIN(eb[2], xb[2]), SET(inmost + 0.02));
                if (_mm256_movemask_pd(low)) {
                    const double box[6] = {0.0, 0.0, -0.5 * P->thick, P->half, P->half, 0.5 * P->thick};
                    for (int f = 0; f < 5 && _mm256_movemask_pd(open); f++) {
                        V a = SET(P->fore_at[f]);
                        near = SEL(AND(open, low), MIN(near, box_gap(box, eb[0] + a * (xb[0] - eb[0]), eb[1] + a * (xb[1] - eb[1]), eb[2] + a * (xb[2] - eb[2]), SET(P->fore_r[f]))), near);
                    }
                    forearm(P, &D, w, eb, xb, tau);
                }
            }
            solve(&F, tau, acc);
            /* the engine moves an angle by the speed at the end of its step: half a step's change of speed ahead of the exact way */
            for (int k = 0; k < 4; k++) {
                q[k] = q[k] + DT * w[k] + HALF * acc[k];
                w[k] = w[k] + DT * acc[k];
            }
        }
        STORE(buf[0], tc); STORE(buf[1], la0); STORE(buf[2], la1); STORE(buf[3], vn); STORE(buf[4], vs);
        STORE(buf[5], pk); STORE(buf[6], over); STORE(buf[7], gap); STORE(buf[10], slip); STORE(buf[11], near); STORE(buf[12], meet);
        for (int l = 0; l < W && i + l < i1_; l++) {
            long j = i + l;
            tc_[j] = buf[0][l]; land[j] = buf[1][l]; land[n + j] = buf[2][l]; speed[j] = buf[3][l]; side[j] = buf[4][l];
            force[j] = buf[5][l]; over_[j] = buf[6][l]; gap_[j] = buf[7][l]; slip_[j] = buf[10][l]; near_[j] = buf[11][l]; meet_[j] = buf[12][l];
        }
        for (int k = 0; k < 4; k++) {
            STORE(buf[8], q[k]); STORE(buf[9], w[k]); STORE(tmp, was[k]);
            for (int l = 0; l < W && i + l < i1_; l++) { qe[k * n + i + l] = buf[8][l]; we[k * n + i + l] = buf[9][l]; ue[k * n + i + l] = tmp[l]; }
        }
    }
}
