
struct AtmItem {
    int c[3], flags;
    double tB[3], tC[3];
};

struct AtmArgs {
    const double* x;
    const int *sp, *slot;
    const double *gw0, *v0, *vd0, *r4r2;
    int ns;
    Damp D;
    const AtmItem* items;
    unsigned long long *grad, *dedcn, *esig;
    unsigned long long* ntri;
    double c3;
    const double *r0t, *tlog, *fb;
    const int* code;
};

constexpr double FX = 1152921504606846976.0, FXE = CUDAD4_FXE;
__device__ __forceinline__ unsigned long long fx(double v) { return (unsigned long long)__double2ll_rn(v * FX); }
__device__ __forceinline__ unsigned long long fxe(double v) { return (unsigned long long)__double2ll_rn(v * FXE); }

constexpr int ATM_SMEM = (3 * 96 + 2 * 3 * CS * CS + 2 * 2 * CS * CS + 4 * 96) * 8 + (96 + 96 + 64) * 4;

struct AtmSh {
    double *px, *py, *pz, *ra, *rm, *rx, *aW, *aG;
    unsigned long long* gacc;
    int *at, *ts, *queue;
};

__device__ __forceinline__ AtmSh atm_sh(char* base)
{
    AtmSh s;
    double* d = (double*)base;
    s.px = d, s.py = d + 96, s.pz = d + 192;
    s.ra = d + 288, s.rm = s.ra + 2 * CS * CS, s.rx = s.rm + 2 * CS * CS;
    s.aW = s.rx + 2 * CS * CS, s.aG = s.aW + 2 * CS * CS;
    s.gacc = (unsigned long long*)(s.aG + 2 * CS * CS);
    int* ip = (int*)(s.gacc + 4 * 96);
    s.at = ip, s.ts = ip + 96, s.queue = ip + 192;
    return s;
}

struct TileD4 {
    __device__ __forceinline__ static double r0(const AtmArgs& P, int tp, int to) { return P.D.a1 * sqrt(3 * P.r4r2[tp] * P.r4r2[to]) + P.D.a2; }
    __device__ __forceinline__ static void fix(const AtmArgs&, int, int, double&, double&, double&) {}
};

template <class M = TileD4>
__device__ __forceinline__ bool atm_pair(const AtmArgs& P, const AtmSh& s, int p, int o, double& dx, double& dy, double& dz, double& a,
                                         double& c6, double& r0)
{
    const int ap = s.at[p], ao = s.at[o];
    if (ap < 0 || ao < 0) return false;
    dx = s.px[o] - s.px[p], dy = s.py[o] - s.py[p], dz = s.pz[o] - s.pz[p];
    a = dx * dx + dy * dy + dz * dz;
    if (a > P.c3 || a < DEPS) return false;
    c6 = dot7(P.v0 + ((size_t)ap * P.ns + s.ts[o]) * NR, P.gw0 + (size_t)ao * NR);
    double d0, d1;
    M::fix(P, ap, ao, c6, d0, d1);
    r0 = M::r0(P, s.ts[p], s.ts[o]);
    return true;
}

template <class M = TileD4>
__device__ bool atm_edge(const AtmArgs& P, const AtmSh& s, int p, int o, double& a, double& m, double& xd)
{
    double dx, dy, dz, c6, r0;
    if (!atm_pair<M>(P, s, p, o, dx, dy, dz, a, c6, r0)) return false;
    m = sqrt(c6) / (a * sqrt(a));
    xd = pow(r0 * r0 / a, 8.0 / 3.0);
    return true;
}

struct Rec32 {
    float a, al, m, x, q;
};
template <int PREC>
__device__ __forceinline__ void atm_rec(double dx, double dy, double dz, double a, double c6, double r0, Rec32& r)
{
    const double sc = sqrt(c6), R0sq = r0 * r0;
    if (PREC == 1) {
        r.a = atmp::a32_of((float)dx, (float)dy, (float)dz), r.al = 0.f;
        atmp::rec32(r.a, (float)sc, (float)R0sq, r.m, r.x, r.q);
    } else {
        r.a = (float)a, r.al = (float)(a - (double)r.a);
        const float sh = (float)sc, Rh = (float)R0sq;
        atmp::rec32c(r.a, r.al, sh, (float)(sc - (double)sh), Rh, (float)(R0sq - (double)Rh), r.m, r.x, r.q);
    }
}

template <class M = TileD4>
__device__ void atm_flush(const AtmArgs& P, const AtmSh& s, int p, int o, double a, double W, double G, double* sig, bool addE = true)
{
    const int ap = s.at[p], ao = s.at[o];
    const double dx = s.px[o] - s.px[p], dy = s.py[o] - s.py[p], dz = s.pz[o] - s.pz[p];
    const double f = 2.0 * G / a;
    atomicAdd(&s.gacc[o], fx(f * dx)), atomicAdd(&s.gacc[96 + o], fx(f * dy)), atomicAdd(&s.gacc[192 + o], fx(f * dz));
    atomicAdd(&s.gacc[p], fx(-f * dx)), atomicAdd(&s.gacc[96 + p], fx(-f * dy)), atomicAdd(&s.gacc[192 + p], fx(-f * dz));
    if (addE) sig[0] += W / 3.0;
    sig[1] += f * dx * dx, sig[2] += f * dy * dy, sig[3] += f * dz * dz;
    sig[4] += f * dy * dz, sig[5] += f * dx * dz, sig[6] += f * dx * dy;
    const double* wp_ = P.gw0 + (size_t)ap * NR;
    const double* wo = P.gw0 + (size_t)ao * NR;
    double c6 = dot7(P.v0 + ((size_t)ap * P.ns + s.ts[o]) * NR, wo);
    double dcp = dot7(P.vd0 + ((size_t)ap * P.ns + s.ts[o]) * NR, wo);
    double dco = dot7(P.vd0 + ((size_t)ao * P.ns + s.ts[p]) * NR, wp_);
    M::fix(P, ap, ao, c6, dcp, dco);
    atomicAdd(&s.gacc[288 + p], fx(0.5 * W * dcp / c6));
    atomicAdd(&s.gacc[288 + o], fx(0.5 * W * dco / c6));
}

template <int PREC, class M = TileD4>
__global__ void __launch_bounds__(32) k_atm(AtmArgs P)
{
    extern __shared__ __align__(16) char smem[];
    const AtmSh s = atm_sh(smem);
    float* const fa = (float*)s.ra;
    float* const fal = fa + 2 * CS * CS;
    float* const fm = fal + 2 * CS * CS;
    float* const fxr = fm + 2 * CS * CS;
    float* const fq = fxr + 2 * CS * CS;
    float* const fW = (float*)s.aW;
    float* const fH = fW + 2 * CS * CS;
    const AtmItem it = P.items[blockIdx.x];
    const int lane = threadIdx.x;
    const unsigned FULL = 0xffffffffu;
    for (int r = 0; r < 3; ++r) {
        const int a = P.slot[it.c[r] * CS + lane], o = r * CS + lane;
        s.at[o] = a;
        const double* t = r == 0 ? nullptr : (r == 1 ? it.tB : it.tC);
        if (a >= 0) {
            s.ts[o] = P.sp[a];
            s.px[o] = P.x[3 * a] + (t ? t[0] : 0.0);
            s.py[o] = P.x[3 * a + 1] + (t ? t[1] : 0.0);
            s.pz[o] = P.x[3 * a + 2] + (t ? t[2] : 0.0);
        }
    }
    for (int k = lane; k < 4 * 96; k += 32) s.gacc[k] = 0ull;
    __syncwarp();
    for (int idx = lane; idx < 2 * CS * CS; idx += 32) {
        const int tile = idx / (CS * CS), e = idx - tile * CS * CS, xs = e / CS, os = e - xs * CS;
        const bool same = tile == 0 ? (it.flags & 1) : (it.flags & 4);
        if (PREC == 0) {
            double a, m, xd;
            const bool ok = (!same || xs < os) && atm_edge<M>(P, s, xs, (tile + 1) * CS + os, a, m, xd);
            s.ra[idx] = ok ? a : -1.0;
            s.rm[idx] = ok ? m : 0.0;
            s.rx[idx] = ok ? xd : 0.0;
            s.aW[idx] = 0.0;
            s.aG[idx] = 0.0;
        } else {
            double dx, dy, dz, a, c6, r0;
            Rec32 r{-1.f, 0.f, 0.f, 0.f, 0.f};
            if ((!same || xs < os) && atm_pair<M>(P, s, xs, (tile + 1) * CS + os, dx, dy, dz, a, c6, r0)) atm_rec<PREC>(dx, dy, dz, a, c6, r0, r);
            fa[idx] = r.a, fal[idx] = r.al, fm[idx] = r.m, fxr[idx] = r.x, fq[idx] = r.q;
            fW[idx] = 0.f, fH[idx] = 0.f;
        }
    }
    __syncwarp();
    double sig[7] = {0, 0, 0, 0, 0, 0, 0};
    unsigned long long ntri = 0;
    int qn = 0;
    const double s9 = P.D.s9;
    auto pass = [&](int cnt) {
        const bool act = lane < cnt;
        const int yz = act ? s.queue[lane] : 0, y = yz >> 8, z = yz & 255;
        if (PREC == 0) {
            double a1 = 1, m1 = 0, x1 = 0;
            if (act) atm_edge<M>(P, s, CS + y, 2 * CS + z, a1, m1, x1);
            double W1 = 0, G1 = 0;
            for (int t = 0; t < CS; ++t) {
                const int xs = (y + z + t) & (CS - 1);
                const int i2 = xs * CS + y, i3 = CS * CS + xs * CS + z;
                const bool ok = act && s.ra[i2] > 0.0 && s.ra[i3] > 0.0;
                if (__any_sync(FULL, ok) && ok) {
                    double E, g1, g2, g3;
                    atmp::atm_tri(s9, a1, m1, x1, s.ra[i2], s.rm[i2], s.rx[i2], s.ra[i3], s.rm[i3], s.rx[i3], E, g1, g2, g3);
                    W1 += E, G1 += g1;
                    s.aW[i2] += E, s.aG[i2] += g2;
                    s.aW[i3] += E, s.aG[i3] += g3;
                    ++ntri;
                }
                __syncwarp();
            }
            if (act) atm_flush<M>(P, s, CS + y, 2 * CS + z, a1, W1, G1, sig);
        } else {
            double dx, dy, dz, a1 = 1, c6, r0;
            Rec32 e1{1.f, 0.f, 0.f, 0.f, 0.f};
            if (act && atm_pair<M>(P, s, CS + y, 2 * CS + z, dx, dy, dz, a1, c6, r0)) atm_rec<PREC>(dx, dy, dz, a1, c6, r0, e1);
            float W1 = 0.f, H1 = 0.f, Eh = 0.f, El = 0.f;
            for (int t = 0; t < CS; ++t) {
                const int xs = (y + z + t) & (CS - 1);
                const int i2 = xs * CS + y, i3 = CS * CS + xs * CS + z;
                const bool ok = act && fa[i2] > 0.f && fa[i3] > 0.f;
                if (__any_sync(FULL, ok) && ok) {
                    const atmp::Tri r = PREC == 1 ? atmp::tri32(e1.a, e1.m, e1.x, e1.q, fa[i2], fm[i2], fxr[i2], fq[i2], fa[i3], fm[i3], fxr[i3], fq[i3])
                                                  : atmp::tri32c(e1.a, e1.al, e1.m, e1.x, e1.q, fa[i2], fal[i2], fm[i2], fxr[i2], fq[i2], fa[i3],
                                                                 fal[i3], fm[i3], fxr[i3], fq[i3]);
                    W1 += r.E, H1 += r.v1;
                    fW[i2] += r.E, fH[i2] += r.v2;
                    fW[i3] += r.E, fH[i3] += r.v3;
                    if (PREC == 2) {
                        float sh, se;
                        atmp::two_sum(Eh, r.E, sh, se);
                        Eh = sh, El = __fadd_rn(El, se);
                    }
                    ++ntri;
                }
                __syncwarp();
            }
            if (PREC == 2) sig[0] += s9 * ((double)Eh + (double)El);
            if (act) atm_flush<M>(P, s, CS + y, 2 * CS + z, a1, s9 * W1, s9 * (-1.5 * (double)W1 + (8.0 / 3.0) * (double)H1), sig, PREC == 1);
        }
        __syncwarp();
    };
    for (int base = 0; base < CS * CS; base += 32) {
        const int e = base + lane, y = e / CS, z = e - y * CS;
        double a, c6, r0, dx, dy, dz;
        const bool ok = (!(it.flags & 2) || y < z) && atm_pair<M>(P, s, CS + y, 2 * CS + z, dx, dy, dz, a, c6, r0);
        const unsigned b = __ballot_sync(FULL, ok);
        if (ok) s.queue[qn + __popc(b & ((1u << lane) - 1))] = y << 8 | z;
        qn += __popc(b);
        __syncwarp();
        if (qn >= 32) {
            pass(32);
            const int rest = qn - 32;
            const int moved = lane < rest ? s.queue[32 + lane] : 0;
            __syncwarp();
            if (lane < rest) s.queue[lane] = moved;
            qn = rest;
            __syncwarp();
        }
    }
    if (qn > 0) pass(qn);
    for (int idx = lane; idx < 2 * CS * CS; idx += 32) {
        const int tile = idx / (CS * CS), e = idx - tile * CS * CS, xs = e / CS, os = e - xs * CS, o = (tile + 1) * CS + os;
        if (PREC == 0) {
            if (!(s.ra[idx] > 0.0)) continue;
            const double W = s.aW[idx], G = s.aG[idx];
            if (W == 0.0 && G == 0.0) continue;
            atm_flush<M>(P, s, xs, o, s.ra[idx], W, G, sig);
        } else {
            if (!(fa[idx] > 0.f)) continue;
            const double W = fW[idx], H = fH[idx];
            if (W == 0.0 && H == 0.0) continue;
            const double dx = s.px[o] - s.px[xs], dy = s.py[o] - s.py[xs], dz = s.pz[o] - s.pz[xs];
            atm_flush<M>(P, s, xs, o, dx * dx + dy * dy + dz * dz, s9 * W, s9 * (-1.5 * W + (8.0 / 3.0) * H), sig, PREC == 1);
        }
    }
    __syncwarp();
    for (int k = 0; k < 7; ++k)
        for (int o = 16; o > 0; o >>= 1) sig[k] += __shfl_down_sync(FULL, sig[k], o);
    for (int o = 16; o > 0; o >>= 1) ntri += __shfl_down_sync(FULL, ntri, o);
    if (lane == 0) {
        atomicAdd(P.esig, fxe(sig[0]));
        const int map[9] = {1, 6, 5, 6, 2, 4, 5, 4, 3};
        for (int k = 0; k < 9; ++k) atomicAdd(P.esig + 1 + k, fxe(sig[map[k]]));
        atomicAdd(P.ntri, ntri);
    }
    for (int o = lane; o < 96; o += 32) {
        const int a = s.at[o];
        if (a < 0) continue;
        atomicAdd(P.grad + 3 * a, s.gacc[o]);
        atomicAdd(P.grad + 3 * a + 1, s.gacc[96 + o]);
        atomicAdd(P.grad + 3 * a + 2, s.gacc[192 + o]);
        atomicAdd(P.dedcn + a, s.gacc[288 + o]);
    }
}
