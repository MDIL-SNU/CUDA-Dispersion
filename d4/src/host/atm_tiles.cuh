
inline size_t atm_tiles(const std::vector<double>& x, int N, bool per, const double* L, double rc, int rank, int nranks,
                        std::vector<int>& slot, std::vector<AtmItem>& mine)
{
    double I[9], lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    if (per) inv3(L, I);
    for (int i = 0; i < N; ++i)
        for (int d = 0; d < 3; ++d) lo[d] = std::min(lo[d], x[3 * i + d]), hi[d] = std::max(hi[d], x[3 * i + d]);
    std::vector<std::pair<uint64_t, int>> key(N);
    for (int i = 0; i < N; ++i) {
        uint64_t code = 0;
        unsigned q3[3];
        for (int b = 0; b < 3; ++b) {
            double f = per ? x[3 * i] * I[b] + x[3 * i + 1] * I[3 + b] + x[3 * i + 2] * I[6 + b] : (x[3 * i + b] - lo[b]) / (hi[b] - lo[b] + 1e-9);
            f = std::min(std::max(f, 0.0), 0.999999);
            q3[b] = (unsigned)(f * 1024);
        }
        for (int bit = 9; bit >= 0; --bit)
            for (int b = 0; b < 3; ++b) code = code << 1 | ((q3[b] >> bit) & 1u);
        key[i] = {code, i};
    }
    std::sort(key.begin(), key.end());
    const int nc = (N + CS - 1) / CS;
    slot.assign(nc * CS, -1);
    std::vector<double> blo(3 * nc, 1e300), bhi(3 * nc, -1e300), rep_pt(3 * nc);
    for (int k = 0; k < N; ++k) {
        const int a = key[k].second, c = k / CS;
        slot[k] = a;
        if (k % CS == 0)
            for (int d = 0; d < 3; ++d) rep_pt[3 * c + d] = x[3 * a + d];
        for (int d = 0; d < 3; ++d) blo[3 * c + d] = std::min(blo[3 * c + d], x[3 * a + d]), bhi[3 * c + d] = std::max(bhi[3 * c + d], x[3 * a + d]);
    }
    double dmax = 0;
    for (int c = 0; c < nc; ++c) {
        double s = 0;
        for (int d = 0; d < 3; ++d) s += (bhi[3 * c + d] - blo[3 * c + d]) * (bhi[3 * c + d] - blo[3 * c + d]);
        dmax = std::max(dmax, std::sqrt(s));
    }
    const HGrid cg = make_grid(rep_pt.data(), nc, per, L, rc + 2 * dmax + 1e-6);
    struct Img { int c, n[3]; double t[3]; };
    auto gap2 = [&](int c1, const double* t1, int c2, const double* t2) {
        double s = 0;
        for (int d = 0; d < 3; ++d) {
            const double g = std::max({0.0, blo[3 * c2 + d] + t2[d] - bhi[3 * c1 + d] - t1[d], blo[3 * c1 + d] + t1[d] - bhi[3 * c2 + d] - t2[d]});
            s += g * g;
        }
        return s;
    };
    const double lim = (rc + 1e-6) * (rc + 1e-6), zero3[3] = {0, 0, 0};
    std::vector<AtmItem> items;
    std::vector<size_t> first(nc + 1, 0);
    for (int A = 0; A < nc; ++A) {
        first[A] = items.size();
        std::vector<Img> nb;
        for (int k = 0; k < cg.g.noff; ++k) {
            Img im;
            int bn;
            if (!grid_off(cg.g, cg.off.data(), cg.bin[A], k, bn, im.t, im.n)) continue;
            for (int s = cg.start[bn]; s < cg.start[bn + 1]; ++s) {
                im.c = cg.atoms[s];
                if (im.c < A) continue;
                if (im.c == A && !(im.n[0] > 0 || (im.n[0] == 0 && (im.n[1] > 0 || (im.n[1] == 0 && im.n[2] > 0))))) continue;
                if (gap2(A, zero3, im.c, im.t) <= lim) nb.push_back(im);
            }
        }
        std::sort(nb.begin(), nb.end(), [](const Img& u, const Img& v) {
            return std::make_tuple(u.c, u.n[0], u.n[1], u.n[2]) < std::make_tuple(v.c, v.n[0], v.n[1], v.n[2]);
        });
        auto add = [&](const Img* J, const Img* K, int flags) {
            AtmItem it;
            it.c[0] = A, it.c[1] = J ? J->c : A, it.c[2] = K ? K->c : A, it.flags = flags;
            for (int d = 0; d < 3; ++d) it.tB[d] = J ? J->t[d] : 0.0, it.tC[d] = K ? K->t[d] : 0.0;
            items.push_back(it);
        };
        add(nullptr, nullptr, 1 | 2 | 4);
        for (size_t p = 0; p < nb.size(); ++p) {
            add(nullptr, &nb[p], 1);
            add(&nb[p], &nb[p], 2);
            for (size_t r = p + 1; r < nb.size(); ++r)
                if (gap2(nb[p].c, nb[p].t, nb[r].c, nb[r].t) <= lim) add(&nb[p], &nb[r], 0);
        }
    }
    first[nc] = items.size();
    auto rk = [&](int q) { return (int)(std::lower_bound(first.begin(), first.end(), items.size() * (size_t)q / nranks) - first.begin()); };
    const int A0 = rk(rank), A1 = rank + 1 == nranks ? nc : rk(rank + 1);
    mine.assign(items.begin() + first[A0], items.begin() + first[A1]);
    return items.size();
}
