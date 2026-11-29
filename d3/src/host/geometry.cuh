
int set_lattice(CudaD3* h, int N, const double* cell, double (&L)[9],
                double (&b)[9]) {
    for (int k = 0; k < 9; ++k) L[k] = cell[k] / AU_TO_ANG;
    double det = L[0] * (L[4] * L[8] - L[5] * L[7]) -
                 L[1] * (L[3] * L[8] - L[5] * L[6]) +
                 L[2] * (L[3] * L[7] - L[4] * L[6]);
    if (std::fabs(det) < 1e-12) return fail(h, "cuda-d3: singular cell");
    const double bi[9] = {
        (L[4] * L[8] - L[5] * L[7]) / det, (L[5] * L[6] - L[3] * L[8]) / det,
        (L[3] * L[7] - L[4] * L[6]) / det, (L[7] * L[2] - L[8] * L[1]) / det,
        (L[8] * L[0] - L[6] * L[2]) / det, (L[6] * L[1] - L[7] * L[0]) / det,
        (L[1] * L[5] - L[2] * L[4]) / det, (L[2] * L[3] - L[0] * L[5]) / det,
        (L[0] * L[4] - L[1] * L[3]) / det};
    memcpy(b, bi, sizeof bi);
    memcpy(h->h_cell, L, sizeof L);
    memcpy(h->h_binv, b, sizeof b);
    double rho = (double)N / std::fabs(det);
    double edge = std::cbrt((double)TPB / std::max(rho, 1e-9));
    double rc = std::sqrt(h->rthr_au2);
    h->cell_edge = std::min(std::max(edge, rc / 6.0), rc);
    return 0;
}

void make_geom(const double* L, const int* pbc, double r, double edge, Geom& g,
               int& noff) {
    double a[3][3];
    for (int d = 0; d < 3; ++d)
        for (int k = 0; k < 3; ++k) a[d][k] = L[3 * d + k];
    auto cross = [](const double* u, const double* v, double* w) {
        w[0] = u[1] * v[2] - u[2] * v[1];
        w[1] = u[2] * v[0] - u[0] * v[2];
        w[2] = u[0] * v[1] - u[1] * v[0];
    };
    double c12[3], c20[3], c01[3];
    cross(a[1], a[2], c12);
    cross(a[2], a[0], c20);
    cross(a[0], a[1], c01);
    double V = a[0][0] * c12[0] + a[0][1] * c12[1] + a[0][2] * c12[2];
    double h[3] = {
        std::fabs(V) /
            std::sqrt(c12[0] * c12[0] + c12[1] * c12[1] + c12[2] * c12[2]),
        std::fabs(V) /
            std::sqrt(c20[0] * c20[0] + c20[1] * c20[1] + c20[2] * c20[2]),
        std::fabs(V) /
            std::sqrt(c01[0] * c01[0] + c01[1] * c01[1] + c01[2] * c01[2])};
    int n[3], m[3];
    for (int d = 0; d < 3; ++d) {
        int n0 = (int)std::floor(h[d] / edge + 0.5);
        if (n0 < 1) n0 = 1;
        double best = 1e300;
        int nbest = n0;
        for (int nn = std::max(1, n0 - 1); nn <= n0 + 1; ++nn) {
            double cell = h[d] / nn;
            int mm = (int)std::ceil(r * nn / h[d]);
            double cube =
                (2.0 * mm + 1.0) * cell * (1.0 + 0.05 * std::max(0, nn - n0));
            if (cube < best - 1e-9) {
                best = cube;
                nbest = nn;
            }
        }
        n[d] = std::min(nbest, 512);
        m[d] = (int)std::ceil(r * n[d] / h[d]);
#if CUDAD3_BRUTE
        n[d] = 1;
        m[d] = (int)std::ceil(r / h[d]);
#endif
        if (!pbc[d] && m[d] > n[d] - 1) m[d] = n[d] - 1;
        if (m[d] < 0) m[d] = 0;
    }
    g.a0 = make_float3((float)a[0][0], (float)a[0][1], (float)a[0][2]);
    g.a1 = make_float3((float)a[1][0], (float)a[1][1], (float)a[1][2]);
    g.a2 = make_float3((float)a[2][0], (float)a[2][1], (float)a[2][2]);
    for (int k = 0; k < 3; ++k) {
        g.a0d[k] = a[0][k];
        g.a1d[k] = a[1][k];
        g.a2d[k] = a[2][k];
    }
    g.l0 = make_float3((float)(a[0][0] - g.a0.x), (float)(a[0][1] - g.a0.y),
                       (float)(a[0][2] - g.a0.z));
    g.l1 = make_float3((float)(a[1][0] - g.a1.x), (float)(a[1][1] - g.a1.y),
                       (float)(a[1][2] - g.a1.z));
    g.l2 = make_float3((float)(a[2][0] - g.a2.x), (float)(a[2][1] - g.a2.y),
                       (float)(a[2][2] - g.a2.z));
    g.b0 =
        make_float3((float)(c12[0] / V), (float)(c12[1] / V), (float)(c12[2] / V));
    g.b1 =
        make_float3((float)(c20[0] / V), (float)(c20[1] / V), (float)(c20[2] / V));
    g.b2 =
        make_float3((float)(c01[0] / V), (float)(c01[1] / V), (float)(c01[2] / V));
    g.n0 = n[0];
    g.n1 = n[1];
    g.n2 = n[2];
    g.m0 = m[0];
    g.m1 = m[1];
    g.m2 = m[2];
    g.p0 = pbc[0] ? 1 : 0;
    g.p1 = pbc[1] ? 1 : 0;
    g.p2 = pbc[2] ? 1 : 0;
    noff = (2 * m[0] + 1) * (2 * m[1] + 1) * (2 * m[2] + 1);
}

#if CUDAD3_MIRROR
static void make_groups(const double* L, const Geom& g, double r,
                        std::vector<int>& offs, std::vector<int>& gstart) {
    offs.clear();
    gstart.clear();
    gstart.push_back(0);
    double a[3][3];
    for (int d = 0; d < 3; ++d)
        for (int k = 0; k < 3; ++k) a[d][k] = L[3 * d + k];
    auto dot = [&](int i, int j) {
        return a[i][0] * a[j][0] + a[i][1] * a[j][1] + a[i][2] * a[j][2];
    };
    bool ortho = std::fabs(dot(0, 1)) < 1e-9 * std::sqrt(dot(0, 0) * dot(1, 1)) &&
                 std::fabs(dot(1, 2)) < 1e-9 * std::sqrt(dot(1, 1) * dot(2, 2)) &&
                 std::fabs(dot(0, 2)) < 1e-9 * std::sqrt(dot(0, 0) * dot(2, 2));
    auto cross = [](const double* u, const double* v, double* w) {
        w[0] = u[1] * v[2] - u[2] * v[1];
        w[1] = u[2] * v[0] - u[0] * v[2];
        w[2] = u[0] * v[1] - u[1] * v[0];
    };
    double c12[3], c20[3], c01[3];
    cross(a[1], a[2], c12);
    cross(a[2], a[0], c20);
    cross(a[0], a[1], c01);
    double V = a[0][0] * c12[0] + a[0][1] * c12[1] + a[0][2] * c12[2];
    double h[3] = {
        std::fabs(V) /
            std::sqrt(c12[0] * c12[0] + c12[1] * c12[1] + c12[2] * c12[2]),
        std::fabs(V) /
            std::sqrt(c20[0] * c20[0] + c20[1] * c20[1] + c20[2] * c20[2]),
        std::fabs(V) /
            std::sqrt(c01[0] * c01[0] + c01[1] * c01[1] + c01[2] * c01[2])};
    int n[3] = {g.n0, g.n1, g.n2}, m[3] = {g.m0, g.m1, g.m2};
    for (int a2 = 0; a2 <= m[2]; ++a2)
        for (int a1 = 0; a1 <= m[1]; ++a1)
            for (int a0 = 0; a0 <= m[0]; ++a0) {
                int aa[3] = {a0, a1, a2};
#if CUDAD3_MIRROR >= 2
                double gap[3], dist2 = 0, dmax = 0;
                for (int d = 0; d < 3; ++d) {
                    gap[d] = std::max(aa[d] - 1, 0) * h[d] / n[d];
                    dist2 += gap[d] * gap[d];
                    dmax = std::max(dmax, gap[d]);
                }
                double dmin = ortho ? std::sqrt(dist2) : dmax;
                if (dmin > r) continue;
#else
                (void)ortho;
                (void)h;
                (void)n;
#endif
                for (int s2 = 0; s2 < (a2 ? 2 : 1); ++s2)
                    for (int s1 = 0; s1 < (a1 ? 2 : 1); ++s1)
                        for (int s0 = 0; s0 < (a0 ? 2 : 1); ++s0) {
                            int d0 = s0 ? -a0 : a0, d1 = s1 ? -a1 : a1,
                                d2 = s2 ? -a2 : a2;
                            offs.push_back((d0 + 128) | ((d1 + 128) << 8) |
                                           ((d2 + 128) << 16));
                        }
                gstart.push_back((int)offs.size());
            }
}
#endif

#if CUDAD3_MIRROR
static int mirror_groups(CudaD3* h, const double* L) {
    make_groups(L, h->gv, std::sqrt(h->rthr_au2), h->h_offs_v, h->h_gstart_v);
    if (!h->n3)
        make_groups(L, h->gc, std::sqrt(h->cnthr_au2), h->h_offs_c, h->h_gstart_c);
    else {
        h->h_offs_c.clear();
        h->h_gstart_c.assign(1, 0);
    }
    h->noff_v = (int)h->h_gstart_v.size() - 1;
    h->noff_c = (int)h->h_gstart_c.size() - 1;
    if (h->noff_v > NGMAX * NCHUNK_TARGET || h->noff_c > NGMAX * 32 ||
        h->gv.m0 > 127 || h->gv.m1 > 127 || h->gv.m2 > 127)
        return fail(h, "cuda-d3: too many candidate cells for CUDAD3_MIRROR");
    {
        int* ov = (int*)h->d_offs_v.get(h->h_offs_v.size() * 4);
        int* gv_ = (int*)h->d_gstart_v.get(h->h_gstart_v.size() * 4);
        int* oc = (int*)h->d_offs_c.get(h->h_offs_c.size() * 4);
        int* gc_ = (int*)h->d_gstart_c.get(h->h_gstart_c.size() * 4);
        const bool same = h->n3 && h->mir_up && ov == h->mir_ov &&
                          h->h_offs_v == h->m_offs_v &&
                          h->h_gstart_v == h->m_gstart_v;
        if (!same) {
            CK(cudaMemcpyAsync(ov, h->h_offs_v.data(), h->h_offs_v.size() * 4,
                               cudaMemcpyHostToDevice, h->st));
            CK(cudaMemcpyAsync(gv_, h->h_gstart_v.data(), h->h_gstart_v.size() * 4,
                               cudaMemcpyHostToDevice, h->st));
            if (h->n3) {
                h->m_offs_v = h->h_offs_v;
                h->m_gstart_v = h->h_gstart_v;
                h->mir_ov = ov;
                h->mir_up = 1;
            } else
                h->mir_up = 0;
        }
        if (!h->n3) {
            CK(cudaMemcpyAsync(oc, h->h_offs_c.data(), h->h_offs_c.size() * 4,
                               cudaMemcpyHostToDevice, h->st));
            CK(cudaMemcpyAsync(gc_, h->h_gstart_c.data(), h->h_gstart_c.size() * 4,
                               cudaMemcpyHostToDevice, h->st));
        }
        h->gv.offs = ov;
        h->gv.gstart = gv_;
        h->gv.ngroup = h->noff_v;
        h->gc.offs = oc;
        h->gc.gstart = gc_;
        h->gc.ngroup = h->noff_c;
    }
    return 0;
}
#endif
