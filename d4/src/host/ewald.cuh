
struct EwTab {
    std::vector<double> ws, dt, G, gf;
    double alpha = 0, rcut2 = 0;
};
EwTab ewald_tables(const double* L, double vol, int ewald, bool split, double rmax)
{
    EwTab t;
    std::vector<double>&h_ws = t.ws, &h_dt = t.dt, &h_G = t.G, &h_gf = t.gf;
    double& alpha = t.alpha;
    alpha = search_alpha(L);
    double I[9], R[9];
    inv3(L, I);
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) R[3 * a + b] = 2 * PI * I[3 * b + a];
    const int r1[3] = {1, 1, 1}, r2[3] = {2, 2, 2};
    h_ws = lattice_points(L, r1, true);
    if (ewald == 1) {
        h_dt = lattice_points(L, r2, true);
        h_G = lattice_points(R, r2, false);
    } else if (!split) {
        const double kap = std::min(alpha, 1.0 / std::sqrt(2.0 * rmax * rmax));
        const double rc = 7.5 / kap;
        t.rcut2 = rc * rc;
        double diag = 0;
        for (int k = 0; k < 3; ++k) diag += std::sqrt(L[3 * k] * L[3 * k] + L[3 * k + 1] * L[3 * k + 1] + L[3 * k + 2] * L[3 * k + 2]);
        int rep[3];
        translations(L, rc + diag, rep);
        for (double v : lattice_points(L, rep, true)) h_dt.push_back(v);
        std::vector<double> keep;
        for (size_t k = 0; k < h_dt.size(); k += 3) {
            const double n2 = h_dt[k] * h_dt[k] + h_dt[k + 1] * h_dt[k + 1] + h_dt[k + 2] * h_dt[k + 2];
            if (n2 <= (rc + diag) * (rc + diag)) keep.insert(keep.end(), h_dt.begin() + k, h_dt.begin() + k + 3);
        }
        h_dt.swap(keep);
        const double gc = 2.0 * alpha * std::sqrt(52.0);
        translations(R, gc, rep);
        for (double v : lattice_points(R, rep, false)) h_G.push_back(v);
        keep.clear();
        for (size_t k = 0; k < h_G.size(); k += 3) {
            const double n2 = h_G[k] * h_G[k] + h_G[k + 1] * h_G[k + 1] + h_G[k + 2] * h_G[k + 2];
            if (n2 <= gc * gc) keep.insert(keep.end(), h_G.begin() + k, h_G.begin() + k + 3);
        }
        h_G.swap(keep);
    }
    for (size_t k = 0; k < h_G.size(); k += 3) {
        const double g2 = h_G[k] * h_G[k] + h_G[k + 1] * h_G[k + 1] + h_G[k + 2] * h_G[k + 2];
        h_gf.push_back(4 * PI / vol * std::exp(-0.25 * g2 / (alpha * alpha)) / g2);
    }
    return t;
}

void Call::ewald_setup()
{
    const int emode = per ? h.ewald : 0;
    split = per && h.ewald == 2 && h.solver == 2 && h.eeq_op == 1;
    double rmax = 0;
    for (int s = 0; s < ns; ++s) rmax = std::max(rmax, h_rad[s]);
    std::vector<double> key(L, L + 9);
    key.insert(key.end(), {(double)per, vol, (double)h.ewald, (double)split, rmax});
    auto& T = h.tab;
    if (T.ekey != key) {
        EwTab t;
        if (per) t = ewald_tables(L, vol, h.ewald, split, rmax);
        T.ws.keepa(t.ws, sB), T.dt.keepa(t.dt, sB), T.G.keepa(t.G, sB), T.gf.keepa(t.gf, sB);
        T.nws = (int)t.ws.size() / 3, T.nd = (int)t.dt.size() / 3, T.ng = (int)t.G.size() / 3, T.alpha = t.alpha, T.rcut2 = t.rcut2;
        T.ekey = key;
    }
    d_ws.alias(T.ws), d_dt.alias(T.dt), d_G.alias(T.G), d_gf.alias(T.gf);
    Ewp = Ew{emode, T.nws, T.nd, T.ng, d_ws.p, d_dt.p, d_G.p, d_gf.p, T.alpha, T.rcut2};
}
