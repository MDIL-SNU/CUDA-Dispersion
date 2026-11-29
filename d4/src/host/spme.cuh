struct SplitOp {
    std::vector<double> key;
    unsigned long long gen = 0;
    Pme P{};
    size_t nr = 0, nc = 0;
    cufftHandle d2z = 0, z2d = 0, r2c = 0, c2r = 0;
    DBuf<double> infl;
    DBuf<float> infl32;
    DBuf<unsigned long long> acc;
    void drop()
    {
        for (cufftHandle* h : {&d2z, &z2d, &r2c, &c2r})
            if (*h) cufftDestroy(*h), *h = 0;
    }
    ~SplitOp() { drop(); }
    void setup(const double* L, double alpha, double ah, int p, cudaStream_t s)
    {
        std::vector<double> k(L, L + 9);
        k.insert(k.end(), {alpha, ah, (double)p});
        if (k != key) {
            drop();
            key = k;
            P.p = p;
            double I[9];
            inv3(L, I);
            for (int a = 0; a < 3; ++a) {
                const double len = std::sqrt(L[3 * a] * L[3 * a] + L[3 * a + 1] * L[3 * a + 1] + L[3 * a + 2] * L[3 * a + 2]);
                P.K[a] = fft_size(std::max(p, (int)std::ceil(len * alpha / ah)));
            }
            for (int d = 0; d < 3; ++d)
                for (int a = 0; a < 3; ++a) P.KI[3 * d + a] = P.K[a] * I[3 * d + a], P.R[3 * a + d] = 2 * PI * I[3 * d + a];
            const int K2h = P.K[2] / 2 + 1;
            nr = (size_t)P.K[0] * P.K[1] * P.K[2], nc = (size_t)P.K[0] * P.K[1] * K2h;
            std::vector<double> bm[3];
            for (int a = 0; a < 3; ++a) {
                bm[a].resize(P.K[a]);
                for (int m = 0; m < P.K[a]; ++m) {
                    double re = 0, im = 0;
                    for (int j = 0; j <= p - 2; ++j) {
                        const double ph = 2 * PI * m * j / P.K[a], c = bspline(p, j + 1.0);
                        re += c * std::cos(ph), im += c * std::sin(ph);
                    }
                    bm[a][m] = 1.0 / (re * re + im * im);
                }
            }
            const double vol = std::fabs(det3(L));
            std::vector<double> h(nc);
            std::vector<float> h32(nc);
            for (int k0 = 0; k0 < P.K[0]; ++k0)
                for (int k1 = 0; k1 < P.K[1]; ++k1)
                    for (int k3 = 0; k3 < K2h; ++k3) {
                        const int m[3] = {k0 <= P.K[0] / 2 ? k0 : k0 - P.K[0], k1 <= P.K[1] / 2 ? k1 : k1 - P.K[1], k3};
                        double G[3];
                        for (int d = 0; d < 3; ++d) G[d] = m[0] * P.R[d] + m[1] * P.R[3 + d] + m[2] * P.R[6 + d];
                        const double g2 = G[0] * G[0] + G[1] * G[1] + G[2] * G[2];
                        const size_t o = ((size_t)k0 * P.K[1] + k1) * K2h + k3;
                        h[o] = (m[0] || m[1] || m[2]) ? 4 * PI / vol * std::exp(-0.25 * g2 / (alpha * alpha)) / g2 * bm[0][k0] * bm[1][k1] * bm[2][k3] : 0.0;
                        h32[o] = (float)h[o];
                    }
            infl.keep(nc), infl32.keep(nc), acc.keep(nr);
            h2d(infl.p, h.data(), nc * 8, s), h2d(infl32.p, h32.data(), nc * 4, s);
            CKS(cufftPlan3d(&d2z, P.K[0], P.K[1], P.K[2], CUFFT_D2Z));
            CKS(cufftPlan3d(&z2d, P.K[0], P.K[1], P.K[2], CUFFT_Z2D));
            CKS(cufftPlan3d(&r2c, P.K[0], P.K[1], P.K[2], CUFFT_R2C));
            CKS(cufftPlan3d(&c2r, P.K[0], P.K[1], P.K[2], CUFFT_C2R));
            ++gen;
        }
        CK(cudaMemsetAsync(acc.p, 0, nr * 8, s));
        for (cufftHandle hp : {d2z, z2d, r2c, c2r}) CKS(cufftSetStream(hp, s));
    }
};
