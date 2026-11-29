
struct HGrid {
    GridGeo g;
    std::vector<int> start, atoms, bin, off;
    double cand = 0;
};

HGrid make_grid(const double* p, int n, bool per, const double* L, double rc)
{
    HGrid G;
    G.g.per = per;
    std::copy(L, L + 9, G.g.L);
    double h[3], lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300}, I[9];
    if (per) {
        inv3(L, I);
        const double vol = std::fabs(det3(L));
        for (int k = 0; k < 3; ++k) {
            double c[3];
            cross(L + 3 * ((k + 1) % 3), L + 3 * ((k + 2) % 3), c);
            h[k] = vol / std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]);
        }
    } else {
        for (int i = 0; i < n; ++i)
            for (int d = 0; d < 3; ++d) lo[d] = std::min(lo[d], p[3 * i + d]), hi[d] = std::max(hi[d], p[3 * i + d]);
        for (int d = 0; d < 3; ++d) h[d] = hi[d] - lo[d] + 1e-9;
    }
    int m[3];
    double w[3];
    for (int d = 0; d < 3; ++d) {
        G.g.nb[d] = std::max(1, std::min(64, (int)std::floor(h[d] / (0.25 * rc))));
        const double span = std::ceil(rc * G.g.nb[d] / h[d] * (1 + 1e-12) + 1e-9);
        m[d] = static_cast<int>(per ? span : std::min(span, double(G.g.nb[d] - 1)));
        w[d] = h[d] / G.g.nb[d];
    }
    const bool rect = !per || (L[1] == 0 && L[2] == 0 && L[3] == 0 && L[5] == 0 && L[6] == 0 && L[7] == 0);
    for (int a = -m[0]; a <= m[0]; ++a)
        for (int b = -m[1]; b <= m[1]; ++b)
            for (int c = -m[2]; c <= m[2]; ++c) {
                const int o[3] = {a, b, c};
                double d2 = 0;
                for (int d = 0; d < 3; ++d) d2 += std::pow(std::max(0, std::abs(o[d]) - 1) * w[d], 2);
                if (rect && d2 > rc * rc * (1 + 1e-12)) continue;
                G.off.insert(G.off.end(), o, o + 3);
            }
    G.g.noff = (int)G.off.size() / 3;
    const int nbins = G.g.nb[0] * G.g.nb[1] * G.g.nb[2];
    G.bin.resize(n);
    G.start.assign(nbins + 1, 0);
    for (int i = 0; i < n; ++i) {
        int bb[3];
        for (int d = 0; d < 3; ++d) {
            const double f = per ? p[3 * i] * I[d] + p[3 * i + 1] * I[3 + d] + p[3 * i + 2] * I[6 + d] : (p[3 * i + d] - lo[d]) / h[d];
            bb[d] = std::min(G.g.nb[d] - 1, std::max(0, (int)std::floor(f * G.g.nb[d])));
        }
        G.bin[i] = (bb[0] * G.g.nb[1] + bb[1]) * G.g.nb[2] + bb[2];
        ++G.start[G.bin[i] + 1];
    }
    for (int k = 0; k < nbins; ++k) G.start[k + 1] += G.start[k];
    G.atoms.resize(n);
    std::vector<int> fill(G.start.begin(), G.start.end() - 1);
    for (int i = 0; i < n; ++i) G.atoms[fill[G.bin[i]]++] = i;
    std::vector<long> nbin(nbins, -1);
    for (int i = 0; i < n; ++i) {
        long& c = nbin[G.bin[i]];
        if (c < 0) {
            c = 0;
            for (int k = 0; k < G.g.noff; ++k) {
                int bn, s[3];
                double T[3];
                if (grid_off(G.g, G.off.data(), G.bin[i], k, bn, T, s)) c += G.start[bn + 1] - G.start[bn];
            }
        }
        G.cand += (double)c / n;
    }
    return G;
}

struct DGrid {
    DBuf<int> start, atoms, bin, off;
    Grid dev;
    double cand;
    explicit DGrid(const HGrid& h) : cand(h.cand)
    {
        if (h.g.noff + 1 > 12000) throw std::runtime_error("cell list: too many bin offsets (cell much smaller than the cutoff)");
        start.up(h.start), atoms.up(h.atoms), bin.up(h.bin), off.up(h.off);
        dev = Grid{h.g, start.p, atoms.p, bin.p, off.p};
    }
    size_t smem() const { return (dev.g.noff + 1) * sizeof(int); }
};

template <class... P, class... A>
void launch32(void (*kt)(P...), void (*kf)(P...), const DGrid& G, int smax, int extra, cudaStream_t s, int no, A... a)
{
    static const int optin = [] {
        int dev = 0, v = 0;
        CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
        return v;
    }();
    const int noff = G.dev.g.noff;
    const int nsh = (2 * smax + 1) * (2 * smax + 1) * (2 * smax + 1);
    const size_t st = smem32(noff, nsh, true, extra), sf = smem32(noff, nsh, false, extra);
    const bool tab = st <= (size_t)optin;
    if (!tab && sf > (size_t)optin) throw std::runtime_error("pair_prec fp32: too many bin offsets for shared memory");
    auto k = tab ? kt : kf;
    const size_t sz = tab ? st : sf;
    if (sz > 48 * 1024) CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sz));
    k<<<no, BT, sz, s>>>(a...);
}
