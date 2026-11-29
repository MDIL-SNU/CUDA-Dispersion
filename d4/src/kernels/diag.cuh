
#ifdef CUDAD4_PAIR_DIAG
__device__ __forceinline__ double gam_n(int tot)
{
    const double n = (tot + BT - 1) / BT;
    return n * pairp::U / (1.0 - n * pairp::U);
}
__global__ void k_two_diag(int b, const double* __restrict__ x, const int* __restrict__ sp, Spec S, Damp D, Grid G,
                           const double* __restrict__ gw, const double* __restrict__ v, const double* __restrict__ vd,
                           const double* __restrict__ vq, double* __restrict__ out)
{
    extern __shared__ int pre[];
    const int i = b + blockIdx.x, si = sp[i], ns = S.ns;
    const int tot = pairs_prefix(G, i, pre);
    const double g = gam_n(tot), U = pairp::U;
    double acc[13];
    for (int k = 0; k < 13; ++k) acc[k] = 0.0;
    for (int c = threadIdx.x; c < tot; c += BT) {
        double d[3];
        const int j = pair_at(G, i, x, pre, c, d);
        const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if (r2 > CUT_2 * CUT_2 || r2 < DEPS) continue;
        if (r2 < pairp::RNEAR * pairp::RNEAR * (1 - 1e-5)) {
            acc[12] += 1;
            continue;
        }
        const int sj = sp[j];
        const double rrij = 3 * S.r4r2[si] * S.r4r2[sj];
        const double r0 = D.a1 * sqrt(rrij) + D.a2, r02 = r0 * r0, r04 = r02 * r02;
        const double r4 = r2 * r2, r6 = r4 * r2, r8 = r4 * r4;
        const double t6 = 1.0 / (r6 + r04 * r02), t8 = 1.0 / (r8 + r04 * r04);
        const double e = D.s6 * t6 + D.s8 * rrij * t8, gd = D.s6 * -6 * r4 * t6 * t6 + D.s8 * rrij * -8 * r6 * t8 * t8;
        const double* wj = gw + (size_t)j * NR;
        const size_t o = ((size_t)i * ns + sj) * NR;
        double c6 = 0, ac = 0, aq = 0;
        for (int k = 0; k < NR; ++k) c6 += v[o + k] * wj[k], ac += fabs(vd[o + k] * wj[k]), aq += fabs(vq[o + k] * wj[k]);
        const double E = 0.5 * c6 * e, f = fabs(c6 * gd);
        acc[0] += (pairp::E_TE * U + 2 * g * U) * E;
        for (int k = 0; k < 3; ++k) acc[1 + k] += (pairp::E_TG * U + g) * f * fabs(d[k]);
        acc[4] += (pairp::E_TA * U + g) * ac * e;
        acc[5] += (pairp::E_TA * U + g) * aq * e;
        const int kk[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
        for (int k = 0; k < 6; ++k) acc[6 + k] += (pairp::E_TS * U + g) * 0.5 * f * fabs(d[kk[k][0]] * d[kk[k][1]]);
        acc[12] += 1e-6;
    }
    block_store<13>(acc, out + 13 * i);
}
__global__ void k_cn_diag(int b, const double* __restrict__ x, const int* __restrict__ sp, Grid G, Spec S, double* __restrict__ out)
{
    extern __shared__ int pre[];
    const int i = b + blockIdx.x, si = sp[i];
    const int tot = pairs_prefix(G, i, pre);
    const double g = gam_n(tot);
    double acc[3] = {0, 0, 0};
    for (int c = threadIdx.x; c < tot; c += BT) {
        double d[3];
        const int j = pair_at(G, i, x, pre, c, d);
        const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if (r2 > CUT_CN * CUT_CN || r2 < 1e-12) continue;
        const int sj = sp[j];
        const double r = sqrt(r2), rc = S.rcov[si] + S.rcov[sj], y = KCN * (r - rc) / rc;
        if (y < pairp::Y0 * (1 - 1e-5) - 1e-4) {
            acc[2] += 1;
            continue;
        }
        const double f = 0.5 * erfc(y), eps = y > 9.1 ? 1.0 : pairp::eps_cnf(y);
        acc[0] += en_factor(S, si, sj) * f * (eps + 2 * pairp::U + g);
        if (r2 <= CUT_CNQ * CUT_CNQ) acc[1] += f * (eps + g);
        acc[2] += 1e-6;
    }
    block_store<3>(acc, out + 3 * i);
}
__global__ void k_cng_diag(int b, const double* __restrict__ x, const int* __restrict__ sp, Spec S, Grid G, const double* __restrict__ dedcn,
                           const double* __restrict__ cq, const double* __restrict__ bd, double* __restrict__ out)
{
    extern __shared__ int pre[];
    const int i = b + blockIdx.x, si = sp[i];
    const int tot = pairs_prefix(G, i, pre);
    const double g = gam_n(tot);
    double acc[9];
    for (int k = 0; k < 9; ++k) acc[k] = 0.0;
    for (int c = threadIdx.x; c < tot; c += BT) {
        double d[3];
        const int j = pair_at(G, i, x, pre, c, d);
        const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if (r2 > CUT_CN * CUT_CN || r2 < 1e-12) continue;
        const int sj = sp[j];
        const double r = sqrt(r2), rc = S.rcov[si] + S.rcov[sj], y = KCN * (r - rc) / rc;
        const double dc = (KCN * exp(-y * y)) / (SQRTPI * rc), en = en_factor(S, si, sj);
        double m = en * dc * (bd[i] + bd[j]);
        if (y >= pairp::Y0 * (1 - 1e-5) - 1e-4) {
            const double a = dc * (en * (fabs(dedcn[i]) + fabs(dedcn[j])) + (r2 <= CUT_CNQ * CUT_CNQ ? fabs(cq[i]) + fabs(cq[j]) : 0.0));
            m += a * ((y > 9.3 ? 1.0 : pairp::eps_cng(y)) + 3 * pairp::U + g);
        }
        const int kk[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
        for (int k = 0; k < 3; ++k) acc[k] += m * fabs(d[k]) / r;
        for (int k = 0; k < 6; ++k) acc[3 + k] += 0.5 * m * fabs(d[kk[k][0]] * d[kk[k][1]]) / r;
    }
    block_store<9>(acc, out + 9 * i);
}
#endif

#ifdef CUDAD4_ATM_DIAG
namespace dg {
constexpr int NV = 10, HB = 141, NRHO = 10;
__device__ constexpr int HV[4] = {0, 6, 8, 9};
constexpr int O_V = 5, O_VMAX = 35, O_MODE = 45, O_HZ = 61, O_H = 65, O_RHO = O_H + 4 * 2 * HB, O_SPLIT = O_RHO + 10 * NRHO, NSCAL = O_SPLIT + 2;
constexpr double G31 = 31 * atmp::U / (1 - 31 * atmp::U);
}
struct DiagG {
    unsigned long long n, viol[2][2], hz[4], h[4][2][dg::HB], rn[dg::NRHO], vmax[dg::NV], bEmax[2], eGmax[2], rmax[4][dg::NRHO];
    double sS, sA, sE, ve[dg::NV][3], bE[2], virb[2], accE[2], rS[dg::NRHO], re[4][dg::NRHO], bsp[2];
};

struct EdgeD {
    double d[3], a, c6, r0, kp, ko;
    int p, o;
};

__device__ bool diag_edge(const AtmArgs& P, const AtmSh& s, int p, int o, EdgeD& e)
{
    if (!atm_pair(P, s, p, o, e.d[0], e.d[1], e.d[2], e.a, e.c6, e.r0)) return false;
    const int ap = s.at[p], ao = s.at[o];
    const double* wp_ = P.gw0 + (size_t)ap * NR;
    const double* wo = P.gw0 + (size_t)ao * NR;
    e.kp = 0.5 * dot7(P.vd0 + ((size_t)ap * P.ns + s.ts[o]) * NR, wo) / e.c6;
    e.ko = 0.5 * dot7(P.vd0 + ((size_t)ao * P.ns + s.ts[p]) * NR, wp_) / e.c6;
    e.p = p, e.o = o;
    return true;
}

__device__ __forceinline__ void amax(unsigned long long* p, double v) { atomicMax(p, (unsigned long long)__double_as_longlong(fabs(v))); }

__global__ void __launch_bounds__(128) k_atm_diag(AtmArgs P, DiagG* G, double* fb, double* cb, int N)
{
    __shared__ double px[96], py[96], pz[96], sfb[2][96], scb[2][96];
    __shared__ int sat[96], sts[96];
    __shared__ unsigned hist[4][2][dg::HB], hz[4], rn[dg::NRHO];
    __shared__ double rS[dg::NRHO], re[4][dg::NRHO];
    __shared__ unsigned long long rmax[4][dg::NRHO];
    AtmSh s;
    s.px = px, s.py = py, s.pz = pz, s.at = sat, s.ts = sts;
    const AtmItem it = P.items[blockIdx.x];
    const int tid = threadIdx.x;
    if (tid < 96) {
        const int r = tid / CS, l = tid - r * CS, a = P.slot[it.c[r] * CS + l];
        const double* t = r == 0 ? nullptr : (r == 1 ? it.tB : it.tC);
        sat[tid] = a;
        if (a >= 0) {
            sts[tid] = P.sp[a];
            px[tid] = P.x[3 * a] + (t ? t[0] : 0.0);
            py[tid] = P.x[3 * a + 1] + (t ? t[1] : 0.0);
            pz[tid] = P.x[3 * a + 2] + (t ? t[2] : 0.0);
        }
        sfb[0][tid] = sfb[1][tid] = scb[0][tid] = scb[1][tid] = 0.0;
    }
    for (int k = tid; k < 4 * 2 * dg::HB; k += 128) (&hist[0][0][0])[k] = 0u;
    if (tid < 4) hz[tid] = 0u;
    if (tid < dg::NRHO) rn[tid] = 0u, rS[tid] = 0.0;
    if (tid < 4 * dg::NRHO) (&re[0][0])[tid] = 0.0, (&rmax[0][0])[tid] = 0ull;
    __syncthreads();
    const double s9 = P.D.s9, cb6 = cbrt(6.0), cq = cbrt(0.375);
    double ve[dg::NV][3], vmax[dg::NV], bE[2] = {0, 0}, bEm[2] = {0, 0}, eGm[2] = {0, 0}, virb[2] = {0, 0}, accE[2] = {0, 0};
    double sS = 0, sA = 0, sE = 0, bsp[2] = {0, 0};
    unsigned long long n = 0, viol[2][2] = {{0, 0}, {0, 0}};
    for (int v = 0; v < dg::NV; ++v) ve[v][0] = ve[v][1] = ve[v][2] = vmax[v] = 0;
    for (int pid = tid; pid < CS * CS; pid += 128) {
        const int x = pid / CS, y = pid - x * CS;
        EdgeD E2;
        if (!((!(it.flags & 1) || x < y) && diag_edge(P, s, x, CS + y, E2))) continue;
        for (int z = 0; z < CS; ++z) {
            EdgeD E3, E1;
            if (!((!(it.flags & 4) || x < z) && diag_edge(P, s, x, 2 * CS + z, E3))) continue;
            if (!((!(it.flags & 2) || y < z) && diag_edge(P, s, CS + y, 2 * CS + z, E1))) continue;
            const EdgeD* ed[3] = {&E1, &E2, &E3};
            double a[3], m64[3], x64[3];
            atmp::EdgeX X[3];
            float r32[3][4], ra[3][5], rx[3][4], rc[3][5];
            for (int k = 0; k < 3; ++k) {
                const EdgeD& e = *ed[k];
                a[k] = e.a;
                m64[k] = sqrt(e.c6) / (e.a * sqrt(e.a));
                x64[k] = pow(e.r0 * e.r0 / e.a, 8.0 / 3.0);
                X[k] = {e.a, m64[k], cb6 * x64[k], cq / e.a};
                const double sc = sqrt(e.c6), R0sq = e.r0 * e.r0;
                r32[k][0] = atmp::a32_of((float)e.d[0], (float)e.d[1], (float)e.d[2]);
                atmp::rec32(r32[k][0], (float)sc, (float)R0sq, r32[k][1], r32[k][2], r32[k][3]);
                ra[k][0] = (float)e.a, ra[k][1] = (float)(e.a - (double)ra[k][0]);
                atmp::rec32(ra[k][0], (float)sc, (float)R0sq, ra[k][2], ra[k][3], ra[k][4]);
                rx[k][0] = (float)e.a, rx[k][1] = (float)X[k].m, rx[k][2] = (float)X[k].x, rx[k][3] = (float)X[k].q;
                rc[k][0] = ra[k][0], rc[k][1] = ra[k][1];
                const float sh = (float)sc, Rh = (float)R0sq;
                atmp::rec32c(rc[k][0], rc[k][1], sh, (float)(sc - (double)sh), Rh, (float)(R0sq - (double)Rh), rc[k][2], rc[k][3], rc[k][4]);
            }
            double E64, g64[3];
            atmp::atm_tri(s9, a[0], m64[0], x64[0], a[1], m64[1], x64[1], a[2], m64[2], x64[2], E64, g64[0], g64[1], g64[2]);
            const double u = x64[0] * x64[1] * x64[2], f = 1 / (1 + 6 * u), M = s9 * m64[0] * m64[1] * m64[2], Q = 0.375 / (a[0] * a[1] * a[2]);
            const double Sa = a[0] + a[1] + a[2], F[3] = {Sa - 2 * a[0], Sa - 2 * a[1], Sa - 2 * a[2]};
            const double S = fabs(M * f) * (1 + fabs(Q * F[0] * F[1] * F[2]));
            atmp::Tri T[dg::NV];
#define R4(r, k) r[k][0], r[k][1], r[k][2], r[k][3]
            T[0] = atmp::tri32(R4(r32, 0), R4(r32, 1), R4(r32, 2));
            T[1] = atmp::tri32(ra[0][0], ra[0][2], ra[0][3], ra[0][4], ra[1][0], ra[1][2], ra[1][3], ra[1][4], ra[2][0], ra[2][2], ra[2][3], ra[2][4]);
            T[2] = atmp::tri32(r32[0][0], r32[0][1], r32[0][2], rx[0][3], r32[1][0], r32[1][1], r32[1][2], rx[1][3], r32[2][0], r32[2][1], r32[2][2], rx[2][3]);
            T[3] = atmp::tri32(r32[0][0], rx[0][1], r32[0][2], r32[0][3], r32[1][0], rx[1][1], r32[1][2], r32[1][3], r32[2][0], rx[2][1], r32[2][2], r32[2][3]);
            T[4] = atmp::tri32(r32[0][0], r32[0][1], rx[0][2], r32[0][3], r32[1][0], r32[1][1], rx[1][2], r32[1][3], r32[2][0], r32[2][1], rx[2][2], r32[2][3]);
            T[5] = atmp::tri32<true>(R4(r32, 0), R4(r32, 1), R4(r32, 2));
            T[6] = atmp::tri32<true>(R4(rx, 0), R4(rx, 1), R4(rx, 2));
            T[7] = atmp::tri32c(ra[0][0], 0.f, ra[0][2], ra[0][3], ra[0][4], ra[1][0], 0.f, ra[1][2], ra[1][3], ra[1][4], ra[2][0], 0.f, ra[2][2], ra[2][3], ra[2][4]);
            T[8] = atmp::tri32c(ra[0][0], ra[0][1], ra[0][2], ra[0][3], ra[0][4], ra[1][0], ra[1][1], ra[1][2], ra[1][3], ra[1][4], ra[2][0], ra[2][1], ra[2][2],
                                ra[2][3], ra[2][4]);
            T[9] = atmp::tri32c(rc[0][0], rc[0][1], rc[0][2], rc[0][3], rc[0][4], rc[1][0], rc[1][1], rc[1][2], rc[1][3], rc[1][4], rc[2][0], rc[2][1], rc[2][2],
                                rc[2][3], rc[2][4]);
#undef R4
            ++n, sS += S, sA += fabs(E64), sE += E64;
            double rho = fmin(fabs(F[0]), fmin(fabs(F[1]), fabs(F[2]))) / Sa;
            const int rb = rho > 0 ? min(dg::NRHO - 1, (int)floor(-log10(rho))) : dg::NRHO - 1;
            atomicAdd(&rn[rb], 1u);
            atomicAdd(&rS[rb], S);
            double ev[dg::NV];
            for (int v = 0; v < dg::NV; ++v) {
                const double e = s9 * T[v].E - E64;
                ev[v] = e;
                ve[v][0] += e, ve[v][1] += fabs(e), ve[v][2] += e * e;
                vmax[v] = fmax(vmax[v], fabs(e) / S);
            }
            for (int h = 0; h < 4; ++h) {
                const double r = ev[dg::HV[h]] / S;
                if (r == 0) atomicAdd(&hz[h], 1u);
                else atomicAdd(&hist[h][r < 0][min(dg::HB - 1, max(0, (int)floor(10 * log10(fabs(r))) + 160))], 1u);
                atomicAdd(&re[h][rb], fabs(r));
                amax(&rmax[h][rb], r);
            }
            atmp::TriB B[2];
            {
                atmp::EB ea[3], em[3], ex[3], eq[3];
                for (int k = 0; k < 3; ++k) atmp::eb_rec32(ed[k]->d, X[k], ea[k], em[k], ex[k], eq[k]);
                B[0] = atmp::eb_tri32(ea[0], em[0], ex[0], eq[0], ea[1], em[1], ex[1], eq[1], ea[2], em[2], ex[2], eq[2]);
                B[1] = atmp::eb_tri32c(a, X);
                bsp[0] += s9 * atmp::eb_tri32c(a, X, 1, 0).E.e, bsp[1] += s9 * atmp::eb_tri32c(a, X, 0, 1).E.e;
            }
            for (int md = 0; md < 2; ++md) {
                const atmp::Tri& t = T[md ? 9 : 0];
                const double be = s9 * B[md].E.e * (1 + 1e-4), Eh = fabs(E64) + be;
                if (fabs(ev[md ? 9 : 0]) > be) ++viol[md][0];
                bE[md] += be, bEm[md] = fmax(bEm[md], be / S), accE[md] += Eh;
                const float vv[3] = {t.v1, t.v2, t.v3};
                for (int k = 0; k < 3; ++k) {
                    const double eG = s9 * (-1.5 * t.E + (8.0 / 3.0) * vv[k]) - g64[k];
                    const double bG = s9 * (1.5 * B[md].E.e + (8.0 / 3.0) * B[md].v[k].e) * (1 + 1e-4);
                    if (fabs(eG) > bG) ++viol[md][1];
                    eGm[md] = fmax(eGm[md], fabs(eG) / S);
                    const double vh = s9 * (fabs(B[md].v[k].v) + B[md].v[k].e);
                    const double gb = bG + dg::G31 * (1.5 * Eh + (8.0 / 3.0) * vh);
                    const double fr = 2 * gb / sqrt(a[k]) + 2 * 8.673617379884035e-19;
                    virb[md] += 2 * gb;
                    atomicAdd(&sfb[md][ed[k]->p], fr);
                    atomicAdd(&sfb[md][ed[k]->o], fr);
                    const double wb = be + dg::G31 * Eh;
                    atomicAdd(&scb[md][ed[k]->p], fabs(ed[k]->kp) * wb + 8.673617379884035e-19);
                    atomicAdd(&scb[md][ed[k]->o], fabs(ed[k]->ko) * wb + 8.673617379884035e-19);
                }
            }
        }
    }
    atomicAdd(&G->n, n);
    atomicAdd(&G->sS, sS), atomicAdd(&G->sA, sA), atomicAdd(&G->sE, sE), atomicAdd(&G->bsp[0], bsp[0]), atomicAdd(&G->bsp[1], bsp[1]);
    for (int v = 0; v < dg::NV; ++v) {
        for (int k = 0; k < 3; ++k) atomicAdd(&G->ve[v][k], ve[v][k]);
        amax(&G->vmax[v], vmax[v]);
    }
    for (int md = 0; md < 2; ++md) {
        atomicAdd(&G->viol[md][0], viol[md][0]), atomicAdd(&G->viol[md][1], viol[md][1]);
        atomicAdd(&G->bE[md], bE[md]), atomicAdd(&G->virb[md], virb[md]), atomicAdd(&G->accE[md], accE[md]);
        amax(&G->bEmax[md], bEm[md]), amax(&G->eGmax[md], eGm[md]);
    }
    __syncthreads();
    for (int k = tid; k < 4 * 2 * dg::HB; k += 128)
        if ((&hist[0][0][0])[k]) atomicAdd(&(&G->h[0][0][0])[k], (unsigned long long)(&hist[0][0][0])[k]);
    if (tid < 4) atomicAdd(&G->hz[tid], (unsigned long long)hz[tid]);
    if (tid < dg::NRHO) atomicAdd(&G->rn[tid], (unsigned long long)rn[tid]), atomicAdd(&G->rS[tid], rS[tid]);
    if (tid < 4 * dg::NRHO) atomicAdd(&(&G->re[0][0])[tid], (&re[0][0])[tid]), atomicMax(&(&G->rmax[0][0])[tid], (&rmax[0][0])[tid]);
    if (tid < 96 && sat[tid] >= 0)
        for (int md = 0; md < 2; ++md) atomicAdd(&fb[md * N + sat[tid]], sfb[md][tid]), atomicAdd(&cb[md * N + sat[tid]], scb[md][tid]);
}

__global__ void k_cngrad_abs(int b, const double* __restrict__ x, const int* __restrict__ sp, Spec S, Grid G, const double* __restrict__ bnd,
                             double* __restrict__ out)
{
    extern __shared__ int pre[];
    const int i = b + blockIdx.x, si = sp[i];
    double acc[2] = {0, 0};
    for_pairs(G, i, x, pre, [&](int j, double dx, double dy, double dz) {
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > CUT_CN * CUT_CN || r2 < 1e-12) return;
        const int sj = sp[j];
        const double r = sqrt(r2), rc = S.rcov[si] + S.rcov[sj], y = KCN * (r - rc) / rc;
        const double dc = (KCN * exp(-y * y)) / (SQRTPI * rc);
        const double c = en_factor(S, si, sj) * dc * (bnd[i] + bnd[j]);
        acc[0] += c, acc[1] += 0.5 * c * r;
    });
    block_store<2>(acc, out + 2 * i);
}
#endif
