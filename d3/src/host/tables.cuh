
int build_tables(CudaD3* h, const int* Z, int ntypes) {
    int nt = ntypes, nt1 = nt + 1;
    h->nt = nt;
    h->nt1 = nt1;
    h->h_rcov.assign(nt1, 0.f);
    h->h_r2r4.assign(nt1, 0.f);
    h->h_mxc.assign(nt1, 0);
    h->h_cnref.assign((size_t)nt1 * MAXC, 0.f);
    h->h_c6ref.assign((size_t)nt1 * nt1 * MAXC * MAXC, 0.f);
    h->h_c6line.assign((size_t)nt1 * nt1 * C6ROW, 0.f);
    h->hd_c6ref.assign((size_t)nt1 * nt1 * MAXC * MAXC, 0.0);
    h->hd_c6line.assign((size_t)nt1 * nt1 * C6ROW, 0.0);
    std::vector<signed char> have((size_t)nt1 * nt1 * MAXC * MAXC, 0);
    std::vector<int> zt(nt1, 0);
    for (int t = 1; t <= nt; ++t) {
        int z = Z[t - 1];
        if (z < 1 || z > 94) return fail(h, "cuda-d3: atomic number out of range");
        zt[t] = z;
        h->h_rcov[t] = (float)rcov_ref[z - 1];
        h->h_r2r4[t] = (float)r2r4_ref[z - 1];
    }
    static const double c6ab_table[32385][5] = C6AB_TABLE;
    std::vector<float> cnref_seen((size_t)nt1 * MAXC, -1.f);
    for (int row = 0; row < 32385; ++row) {
        int ci = (int)c6ab_table[row][1], cj = (int)c6ab_table[row][2];
        int ai = (ci - 1) / 100, aj = (cj - 1) / 100;
        int zi = (ci - 1) % 100 + 1, zj = (cj - 1) % 100 + 1;
        for (int ti = 1; ti <= nt; ++ti) {
            if (zt[ti] != zi) continue;
            for (int tj = 1; tj <= nt; ++tj) {
                if (zt[tj] != zj) continue;
                float c6 = (float)c6ab_table[row][0];
                double c6d = c6ab_table[row][0];
                float cn1 = (float)c6ab_table[row][3],
                      cn2 = (float)c6ab_table[row][4];
                h->h_mxc[ti] = std::max(h->h_mxc[ti], ai + 1);
                h->h_mxc[tj] = std::max(h->h_mxc[tj], aj + 1);
                size_t p = (((size_t)ti * nt1 + tj) * MAXC + ai) * MAXC + aj;
                size_t q = (((size_t)tj * nt1 + ti) * MAXC + aj) * MAXC + ai;
                h->h_c6line[((size_t)ti * nt1 + tj) * C6ROW + ai * MAXC + aj] = c6;
                h->h_c6line[((size_t)tj * nt1 + ti) * C6ROW + aj * MAXC + ai] = c6;
                h->hd_c6line[((size_t)ti * nt1 + tj) * C6ROW + ai * MAXC + aj] = c6d;
                h->hd_c6line[((size_t)tj * nt1 + ti) * C6ROW + aj * MAXC + ai] = c6d;
                h->h_c6ref[p] = c6;
                have[p] = 1;
                h->h_c6ref[q] = c6;
                have[q] = 1;
                h->hd_c6ref[p] = c6d;
                h->hd_c6ref[q] = c6d;
                float& s1 = cnref_seen[(size_t)ti * MAXC + ai];
                float& s2 = cnref_seen[(size_t)tj * MAXC + aj];
                if (s1 < 0)
                    s1 = cn1;
                else if (std::fabs(s1 - cn1) > 1e-6f)
                    return fail(h, "cuda-d3: reference CN not per element");
                if (s2 < 0)
                    s2 = cn2;
                else if (std::fabs(s2 - cn2) > 1e-6f)
                    return fail(h, "cuda-d3: reference CN not per element");
            }
        }
    }
    h->mxc_max = 0;
    for (int t = 1; t <= nt; ++t) h->mxc_max = std::max(h->mxc_max, h->h_mxc[t]);
    for (int t = 1; t <= nt; ++t)
        for (int a = 0; a < h->h_mxc[t]; ++a) {
            float v = cnref_seen[(size_t)t * MAXC + a];
            if (v < 0) return fail(h, "cuda-d3: missing reference CN");
            h->h_cnref[(size_t)t * MAXC + a] = v;
        }
    for (int ti = 1; ti <= nt; ++ti)
        for (int tj = 1; tj <= nt; ++tj)
            for (int a = 0; a < h->h_mxc[ti]; ++a)
                for (int b = 0; b < h->h_mxc[tj]; ++b) {
                    size_t p = (((size_t)ti * nt1 + tj) * MAXC + a) * MAXC + b;
                    if (!have[p] || !(h->h_c6ref[p] > 0.f))
                        return fail(h,
                                    "cuda-d3: C6 reference grid incomplete for a "
                                    "species pair");
                }
    h->h_d2c6.assign((size_t)nt1 * nt1, 0.f);
    h->h_d2r0.assign((size_t)nt1 * nt1, 0.f);
    h->hd_d2c6.assign((size_t)nt1 * nt1, 0.0);
    h->hd_d2r0.assign((size_t)nt1 * nt1, 0.0);
    if (h->P.damping == 4) {
        const double c6conv =
            D2_C6_JNM6MOL_TO_EV_A6 / AU_TO_EV /
            std::pow(AU_TO_ANG, 6);
        for (int t = 1; t <= nt; ++t)
            if (zt[t] > 54)
                return fail(h,
                            "cuda-d3: DFT-D2 has no parameters beyond Z = 54 (Xe)");
        for (int ti = 1; ti <= nt; ++ti)
            for (int tj = 1; tj <= nt; ++tj) {
                double c6 = std::sqrt(d2_c6_jnm6mol[zt[ti] - 1] *
                                      d2_c6_jnm6mol[zt[tj] - 1]) *
                            c6conv;
                double r0 =
                    (d2_r0_ang[zt[ti] - 1] + d2_r0_ang[zt[tj] - 1]) / AU_TO_ANG;
                h->hd_d2c6[(size_t)ti * nt1 + tj] = c6;
                h->hd_d2r0[(size_t)ti * nt1 + tj] = r0;
                h->h_d2c6[(size_t)ti * nt1 + tj] = (float)c6;
                h->h_d2r0[(size_t)ti * nt1 + tj] = (float)r0;
            }
    }
    static const double r0ab_table[94][94] = R0AB_TABLE;
    h->h_r42x3.assign((size_t)nt1 * nt1, 0.f);
    h->h_r06.assign((size_t)nt1 * nt1, 0.f);
    h->h_r08.assign((size_t)nt1 * nt1, 0.f);
    h->h_r42.assign((size_t)nt1 * nt1, 0.f);
    h->h_zu1.assign((size_t)nt1 * nt1, 0.f);
    h->h_zu2.assign((size_t)nt1 * nt1, 0.f);
    h->h_zb.assign((size_t)nt1 * nt1, 0.f);
    h->hd_r42x3.assign((size_t)nt1 * nt1, 0.0);
    h->hd_r06.assign((size_t)nt1 * nt1, 0.0);
    h->hd_r08.assign((size_t)nt1 * nt1, 0.0);
    h->hd_r42.assign((size_t)nt1 * nt1, 0.0);
    h->hd_zu1.assign((size_t)nt1 * nt1, 0.0);
    h->hd_zu2.assign((size_t)nt1 * nt1, 0.0);
    h->hd_zb.assign((size_t)nt1 * nt1, 0.0);
    h->hd_r0ab.assign((size_t)nt1 * nt1, 0.0);
    h->atm_tab = false;
    h->hd_rcov.assign(nt1, 0.0);
    h->hd_cnref.assign((size_t)nt1 * MAXC, 0.0);
    for (int t = 1; t <= nt; ++t) h->hd_rcov[t] = h->h_rcov[t];
    for (size_t k = 0; k < h->h_cnref.size(); ++k)
        h->hd_cnref[k] = h->h_cnref[k];
    for (int row = 0; row < 32385; ++row) {
        int ci = (int)c6ab_table[row][1], cj = (int)c6ab_table[row][2];
        int ai = (ci - 1) / 100, aj = (cj - 1) / 100, zi = (ci - 1) % 100 + 1,
            zj = (cj - 1) % 100 + 1;
        for (int ti = 1; ti <= nt; ++ti)
            if (zt[ti] == zi)
                h->hd_cnref[(size_t)ti * MAXC + ai] = c6ab_table[row][3];
        for (int tj = 1; tj <= nt; ++tj)
            if (zt[tj] == zj)
                h->hd_cnref[(size_t)tj * MAXC + aj] = c6ab_table[row][4];
    }
    for (int ti = 1; ti <= nt; ++ti)
        for (int tj = 1; tj <= nt; ++tj) {
            float r42x3 = h->h_r2r4[ti] * h->h_r2r4[tj] * 3.0f;
            float R0 = fmaf((float)h->P.a1, sqrtf(r42x3), (float)h->P.a2);
            float R0_2 = R0 * R0, R0_6 = R0_2 * R0_2 * R0_2, R0_8 = R0_6 * R0_2;
            h->h_r42x3[(size_t)ti * nt1 + tj] = r42x3;
            h->h_r06[(size_t)ti * nt1 + tj] = R0_6;
            h->h_r08[(size_t)ti * nt1 + tj] = R0_8;
            h->h_c6line[((size_t)ti * nt1 + tj) * C6ROW + 25] = r42x3;
            h->h_c6line[((size_t)ti * nt1 + tj) * C6ROW + 26] = R0_6;
            h->h_c6line[((size_t)ti * nt1 + tj) * C6ROW + 27] = R0_8;
            float r0 = (float)(r0ab_table[zt[ti] - 1][zt[tj] - 1] / AU_TO_ANG);
            h->h_r42[(size_t)ti * nt1 + tj] = h->h_r2r4[ti] * h->h_r2r4[tj];
            h->h_zu1[(size_t)ti * nt1 + tj] = (float)h->P.a1 * r0;
            h->h_zu2[(size_t)ti * nt1 + tj] = (float)h->P.a2 * r0;
            double r42x3d = r2r4_ref[zt[ti] - 1] * r2r4_ref[zt[tj] - 1] * 3.0;
            double R0d = h->P.a1 * std::sqrt(r42x3d) + h->P.a2;
            double R0d2 = R0d * R0d;
            h->hd_r42x3[(size_t)ti * nt1 + tj] = r42x3d;
            h->hd_r06[(size_t)ti * nt1 + tj] = R0d2 * R0d2 * R0d2;
            h->hd_r08[(size_t)ti * nt1 + tj] = R0d2 * R0d2 * R0d2 * R0d2;
            h->hd_c6line[((size_t)ti * nt1 + tj) * C6ROW + 25] = r42x3d;
            h->hd_c6line[((size_t)ti * nt1 + tj) * C6ROW + 26] = R0d2 * R0d2 * R0d2;
            h->hd_c6line[((size_t)ti * nt1 + tj) * C6ROW + 27] =
                R0d2 * R0d2 * R0d2 * R0d2;
            double r0d = r0ab_table[zt[ti] - 1][zt[tj] - 1] / AU_TO_ANG;
            h->hd_r42[(size_t)ti * nt1 + tj] =
                r2r4_ref[zt[ti] - 1] * r2r4_ref[zt[tj] - 1];
            h->hd_zu1[(size_t)ti * nt1 + tj] = h->P.a1 * r0d;
            h->hd_zu2[(size_t)ti * nt1 + tj] = h->P.a2 * r0d;
            h->hd_r0ab[(size_t)ti * nt1 + tj] =
                (double)(float)r0ab_table[zt[ti] - 1][zt[tj] - 1] / AU_TO_ANG;
            if (h->P.damping == 3) {
                const size_t q = (size_t)ti * nt1 + tj;
                h->hd_zu1[q] = 1.0 / (h->P.a1 * h->hd_r0ab[q]);
                h->hd_zu2[q] = 1.0 / (h->P.a2 * h->hd_r0ab[q]);
                h->hd_zb[q] = h->P.bet * h->hd_r0ab[q];
                h->h_zu1[q] = (float)h->hd_zu1[q];
                h->h_zu2[q] = (float)h->hd_zu2[q];
                h->h_zb[q] = (float)h->hd_zb[q];
            }
        }
    return 0;
}

int upload_tables(CudaD3* h) {
    const int nt1 = h->nt1;
    auto up = [&](DevBuf& d, const void* src, size_t bytes) -> int {
        void* p = d.get(bytes);
        CK(cudaMemcpyAsync(p, src, bytes, cudaMemcpyHostToDevice, h->st));
        return 0;
    };
#if CUDAD3_PREC >= 2
    if (up(h->d_rcov, h->hd_rcov.data(), nt1 * 8)) return -1;
#else
    if (up(h->d_rcov, h->h_rcov.data(), nt1 * 4)) return -1;
#endif
    if (up(h->d_mxc, h->h_mxc.data(), nt1 * 4)) return -1;
    if (up(h->d_cnref, h->hd_cnref.data(), (size_t)nt1 * MAXC * 8)) return -1;
#if CUDAD3_PREC >= 2
    if (up(h->d_d2c6, h->hd_d2c6.data(), (size_t)nt1 * nt1 * 8)) return -1;
    if (up(h->d_d2r0, h->hd_d2r0.data(), (size_t)nt1 * nt1 * 8)) return -1;
    if (up(h->d_c6ref, h->hd_c6ref.data(), (size_t)nt1 * nt1 * MAXC * MAXC * 8))
        return -1;
    if (up(h->d_c6line, h->hd_c6line.data(), (size_t)nt1 * nt1 * C6ROW * 8))
        return -1;
    if (up(h->d_r42x3, h->hd_r42x3.data(), (size_t)nt1 * nt1 * 8)) return -1;
    if (up(h->d_r06, h->hd_r06.data(), (size_t)nt1 * nt1 * 8)) return -1;
    if (up(h->d_r08, h->hd_r08.data(), (size_t)nt1 * nt1 * 8)) return -1;
    if (up(h->d_r42, h->hd_r42.data(), (size_t)nt1 * nt1 * 8)) return -1;
    if (up(h->d_zu1, h->hd_zu1.data(), (size_t)nt1 * nt1 * 8)) return -1;
    if (up(h->d_zu2, h->hd_zu2.data(), (size_t)nt1 * nt1 * 8)) return -1;
    if (up(h->d_zb, h->hd_zb.data(), (size_t)nt1 * nt1 * 8)) return -1;
#else
    if (up(h->d_d2c6, h->h_d2c6.data(), (size_t)nt1 * nt1 * 4)) return -1;
    if (up(h->d_d2r0, h->h_d2r0.data(), (size_t)nt1 * nt1 * 4)) return -1;
    if (up(h->d_c6ref, h->h_c6ref.data(), (size_t)nt1 * nt1 * MAXC * MAXC * 4))
        return -1;
    if (up(h->d_c6line, h->h_c6line.data(), (size_t)nt1 * nt1 * C6ROW * 4))
        return -1;
    if (up(h->d_r42x3, h->h_r42x3.data(), (size_t)nt1 * nt1 * 4)) return -1;
    if (up(h->d_r06, h->h_r06.data(), (size_t)nt1 * nt1 * 4)) return -1;
    if (up(h->d_r08, h->h_r08.data(), (size_t)nt1 * nt1 * 4)) return -1;
    if (up(h->d_r42, h->h_r42.data(), (size_t)nt1 * nt1 * 4)) return -1;
    if (up(h->d_zu1, h->h_zu1.data(), (size_t)nt1 * nt1 * 4)) return -1;
    if (up(h->d_zu2, h->h_zu2.data(), (size_t)nt1 * nt1 * 4)) return -1;
    if (up(h->d_zb, h->h_zb.data(), (size_t)nt1 * nt1 * 4)) return -1;
#endif
    if (h->cp_req) {
        std::vector<float>& pc = h->h_pc;
        pc.assign((size_t)nt1 * nt1 * 4, 0.f);
        const CudaD3Params& P = h->P;
        for (int p = 0; p < nt1 * nt1; ++p) {
            float* c = pc.data() + 4 * p;
            if (P.damping == 1) {
                c[0] = h->h_r06[p];
                c[1] = h->h_r08[p];
                c[2] = (float)P.s8 * h->h_r42x3[p];
            } else if (P.damping == 0) {
                c[0] = (float)(P.a1 * h->hd_r0ab[p]);
                c[1] = (float)(P.a2 * h->hd_r0ab[p]);
                c[2] = (float)(P.s8 * h->hd_r42[p]);
            } else if (P.damping == 3) {
                c[0] = (float)h->hd_zu1[p];
                c[1] = (float)h->hd_zb[p];
                c[2] = (float)(P.s8 * h->hd_r42[p]);
            } else if (h->hd_d2r0[p] > 0) {
                c[0] = (float)(P.d2_d / (P.d2_sr * h->hd_d2r0[p]));
                c[1] = (float)h->hd_d2c6[p];
                c[2] = (float)P.d2_d;
            }
        }
        if (up(h->cp_c6d, h->hd_c6ref.data(), (size_t)nt1 * nt1 * MAXC * MAXC * 8))
            return -1;
        if (up(h->cp_pc, pc.data(), pc.size() * 4)) return -1;
        if (up(h->cp_c6fb, h->h_c6ref.data(), (size_t)nt1 * nt1 * MAXC * MAXC * 4))
            return -1;
    }
    return 0;
}
