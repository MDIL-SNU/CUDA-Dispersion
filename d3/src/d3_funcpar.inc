static void setfuncpar_zero(CudaD3Params& P, const std::string& functional) {
    P.s6 = 1.0;
    P.alp = 14.0;
    P.rs18 = 1.0;

    std::unordered_map<std::string, int> commandMap = {
    { "slater-dirac-exchange", 1}, { "b-lyp", 2 },    { "b-p", 3 },       { "b97-d", 4 },      { "revpbe", 5 },
    { "pbe", 6 },                  { "pbesol", 7 },   { "rpw86-pbe", 8 }, { "rpbe", 9 },       { "tpss", 10 },
    { "b3-lyp", 11 },              { "pbe0", 12 },    { "hse06", 13 },    { "revpbe38", 14 },  { "pw6b95", 15 },
    { "tpss0", 16 },               { "b2-plyp", 17 }, { "pwpb95", 18 },   { "b2gp-plyp", 19 }, { "ptpss", 20 },
    { "hf", 21 },                  { "mpwlyp", 22 },  { "bpbe", 23 },     { "bh-lyp", 24 },    { "tpssh", 25 },
    { "pwb6k", 26 },               { "b1b95", 27 },   { "bop", 28 },      { "o-lyp", 29 },     { "o-pbe", 30 },
    { "ssb", 31 },                 { "revssb", 32 },  { "otpss", 33 },    { "b3pw91", 34 },    { "revpbe0", 35 },
    { "pbe38", 36 },               { "mpw1b95", 37 }, { "mpwb1k", 38 },   { "bmk", 39 },       { "cam-b3lyp", 40 },
    { "lc-wpbe", 41 },             { "m05", 42 },     { "m052x", 43 },    { "m06l", 44 },      { "m06", 45 },
    { "m062x", 46 },               { "m06hf", 47 },   { "hcth120", 48 }
    };

    int commandCode = commandMap[functional];
    switch (commandCode) {
    case 1: P.rs6 = 0.999; P.s18 = -1.957; P.rs18 = 0.697; break;
    case 2: P.rs6 = 1.094; P.s18 = 1.682; break;
    case 3: P.rs6 = 1.139; P.s18 = 1.683; break;
    case 4: P.rs6 = 0.892; P.s18 = 0.909; break;
    case 5: P.rs6 = 0.923; P.s18 = 1.010; break;
    case 6: P.rs6 = 1.217; P.s18 = 0.722; break;
    case 7: P.rs6 = 1.345; P.s18 = 0.612; break;
    case 8: P.rs6 = 1.224; P.s18 = 0.901; break;
    case 9: P.rs6 = 0.872; P.s18 = 0.514; break;
    case 10: P.rs6 = 1.166; P.s18 = 1.105; break;
    case 11: P.rs6 = 1.261; P.s18 = 1.703; break;
    case 12: P.rs6 = 1.287; P.s18 = 0.928; break;
    case 13: P.rs6 = 1.129; P.s18 = 0.109; break;
    case 14: P.rs6 = 1.021; P.s18 = 0.862; break;
    case 15: P.rs6 = 1.532; P.s18 = 0.862; break;
    case 16: P.rs6 = 1.252; P.s18 = 1.242; break;
    case 17: P.rs6 = 1.427; P.s18 = 1.022; P.s6 = 0.64; break;
    case 18: P.rs6 = 1.557; P.s18 = 0.705; P.s6 = 0.82; break;
    case 19: P.rs6 = 1.586; P.s18 = 0.760; P.s6 = 0.56; break;
    case 20: P.rs6 = 1.541; P.s18 = 0.879; P.s6 = 0.75; break;
    case 21: P.rs6 = 1.158; P.s18 = 1.746; break;
    case 22: P.rs6 = 1.239; P.s18 = 1.098; break;
    case 23: P.rs6 = 1.087; P.s18 = 2.033; break;
    case 24: P.rs6 = 1.370; P.s18 = 1.442; break;
    case 25: P.rs6 = 1.223; P.s18 = 1.219; break;
    case 26: P.rs6 = 1.660; P.s18 = 0.550; break;
    case 27: P.rs6 = 1.613; P.s18 = 1.868; break;
    case 28: P.rs6 = 0.929; P.s18 = 1.975; break;
    case 29: P.rs6 = 0.806; P.s18 = 1.764; break;
    case 30: P.rs6 = 0.837; P.s18 = 2.055; break;
    case 31: P.rs6 = 1.215; P.s18 = 0.663; break;
    case 32: P.rs6 = 1.221; P.s18 = 0.560; break;
    case 33: P.rs6 = 1.128; P.s18 = 1.494; break;
    case 34: P.rs6 = 1.176; P.s18 = 1.775; break;
    case 35: P.rs6 = 0.949; P.s18 = 0.792; break;
    case 36: P.rs6 = 1.333; P.s18 = 0.998; break;
    case 37: P.rs6 = 1.605; P.s18 = 1.118; break;
    case 38: P.rs6 = 1.671; P.s18 = 1.061; break;
    case 39: P.rs6 = 1.931; P.s18 = 2.168; break;
    case 40: P.rs6 = 1.378; P.s18 = 1.217; break;
    case 41: P.rs6 = 1.355; P.s18 = 1.279; break;
    case 42: P.rs6 = 1.373; P.s18 = 0.595; break;
    case 43: P.rs6 = 1.417; P.s18 = 0.000; break;
    case 44: P.rs6 = 1.581; P.s18 = 0.000; break;
    case 45: P.rs6 = 1.325; P.s18 = 0.000; break;
    case 46: P.rs6 = 1.619; P.s18 = 0.000; break;
    case 47: P.rs6 = 1.446; P.s18 = 0.000; break;
    case 48: P.rs6 = 1.221; P.s18 = 1.206; break;
    default:
        throw std::runtime_error("cuda-d3: functional name unknown: " + functional);
        break;
    }
}

static void setfuncpar_bj(CudaD3Params& P, const std::string& functional) {
    P.s6 = 1.0;
    P.alp = 14.0;

    std::unordered_map<std::string, int> commandMap = {
        {"b-p", 1}, {"b-lyp", 2}, {"revpbe", 3}, {"rpbe", 4}, {"b97-d", 5}, {"pbe", 6},
        {"rpw86-pbe", 7}, {"b3-lyp", 8}, {"tpss", 9}, {"hf", 10}, {"tpss0", 11}, {"pbe0", 12},
        {"hse06", 13}, {"revpbe38", 14}, {"pw6b95", 15}, {"b2-plyp", 16}, {"dsd-blyp", 17},
        {"dsd-blyp-fc", 18}, {"bop", 19}, {"mpwlyp", 20}, {"o-lyp", 21}, {"pbesol", 22}, {"bpbe", 23},
        {"opbe", 24}, {"ssb", 25}, {"revssb", 26}, {"otpss", 27}, {"b3pw91", 28}, {"bh-lyp", 29},
        {"revpbe0", 30}, {"tpssh", 31}, {"mpw1b95", 32}, {"pwb6k", 33}, {"b1b95", 34}, {"bmk", 35},
        {"cam-b3lyp", 36}, {"lc-wpbe", 37}, {"b2gp-plyp", 38}, {"ptpss", 39}, {"pwpb95", 40},
        {"hf/mixed", 41}, {"hf/sv", 42}, {"hf/minis", 43}, {"b3-lyp/6-31gd", 44}, {"hcth120", 45},
        {"pw1pw", 46}, {"pwgga", 47}, {"hsesol", 48}, {"hf3c", 49}, {"hf3cv", 50}, {"pbeh3c", 51},
        {"pbeh-3c", 52}, {"wb97m", 53}, {"r2scan", 54}
    };

    int commandCode = commandMap[functional];
    switch (commandCode) {
        case 1: P.rs6 = 0.3946; P.s18 = 3.2822; P.rs18 = 4.8516; break;
        case 2: P.rs6 = 0.4298; P.s18 = 2.6996; P.rs18 = 4.2359; break;
        case 3: P.rs6 = 0.5238; P.s18 = 2.3550; P.rs18 = 3.5016; break;
        case 4: P.rs6 = 0.1820; P.s18 = 0.8318; P.rs18 = 4.0094; break;
        case 5: P.rs6 = 0.5545; P.s18 = 2.2609; P.rs18 = 3.2297; break;
        case 6: P.rs6 = 0.4289; P.s18 = 0.7875; P.rs18 = 4.4407; break;
        case 7: P.rs6 = 0.4613; P.s18 = 1.3845; P.rs18 = 4.5062; break;
        case 8: P.rs6 = 0.3981; P.s18 = 1.9889; P.rs18 = 4.4211; break;
        case 9: P.rs6 = 0.4535; P.s18 = 1.9435; P.rs18 = 4.4752; break;
        case 10: P.rs6 = 0.3385; P.s18 = 0.9171; P.rs18 = 2.8830; break;
        case 11: P.rs6 = 0.3768; P.s18 = 1.2576; P.rs18 = 4.5865; break;
        case 12: P.rs6 = 0.4145; P.s18 = 1.2177; P.rs18 = 4.8593; break;
        case 13: P.rs6 = 0.383; P.s18 = 2.310; P.rs18 = 5.685; break;
        case 14: P.rs6 = 0.4309; P.s18 = 1.4760; P.rs18 = 3.9446; break;
        case 15: P.rs6 = 0.2076; P.s18 = 0.7257; P.rs18 = 6.3750; break;
        case 16: P.rs6 = 0.3065; P.s18 = 0.9147; P.rs18 = 5.0570; P.s6 = 0.64; break;
        case 17: P.rs6 = 0.0000; P.s18 = 0.2130; P.rs18 = 6.0519; P.s6 = 0.50; break;
        case 18: P.rs6 = 0.0009; P.s18 = 0.2112; P.rs18 = 5.9807; P.s6 = 0.50; break;
        case 19: P.rs6 = 0.4870; P.s18 = 3.2950; P.rs18 = 3.5043; break;
        case 20: P.rs6 = 0.4831; P.s18 = 2.0077; P.rs18 = 4.5323; break;
        case 21: P.rs6 = 0.5299; P.s18 = 2.6205; P.rs18 = 2.8065; break;
        case 22: P.rs6 = 0.4466; P.s18 = 2.9491; P.rs18 = 6.1742; break;
        case 23: P.rs6 = 0.4567; P.s18 = 4.0728; P.rs18 = 4.3908; break;
        case 24: P.rs6 = 0.5512; P.s18 = 3.3816; P.rs18 = 2.9444; break;
        case 25: P.rs6 = -0.0952; P.s18 = -0.1744; P.rs18 = 5.2170; break;
        case 26: P.rs6 = 0.4720; P.s18 = 0.4389; P.rs18 = 4.0986; break;
        case 27: P.rs6 = 0.4634; P.s18 = 2.7495; P.rs18 = 4.3153; break;
        case 28: P.rs6 = 0.4312; P.s18 = 2.8524; P.rs18 = 4.4693; break;
        case 29: P.rs6 = 0.2793; P.s18 = 1.0354; P.rs18 = 4.9615; break;
        case 30: P.rs6 = 0.4679; P.s18 = 1.7588; P.rs18 = 3.7619; break;
        case 31: P.rs6 = 0.4529; P.s18 = 2.2382; P.rs18 = 4.6550; break;
        case 32: P.rs6 = 0.1955; P.s18 = 1.0508; P.rs18 = 6.4177; break;
        case 33: P.rs6 = 0.1805; P.s18 = 0.9383; P.rs18 = 7.7627; break;
        case 34: P.rs6 = 0.2092; P.s18 = 1.4507; P.rs18 = 5.5545; break;
        case 35: P.rs6 = 0.1940; P.s18 = 2.0860; P.rs18 = 5.9197; break;
        case 36: P.rs6 = 0.3708; P.s18 = 2.0674; P.rs18 = 5.4743; break;
        case 37: P.rs6 = 0.3919; P.s18 = 1.8541; P.rs18 = 5.0897; break;
        case 38: P.rs6 = 0.0000; P.s18 = 0.2597; P.rs18 = 6.3332; P.s6 = 0.560; break;
        case 39: P.rs6 = 0.0000; P.s18 = 0.2804; P.rs18 = 6.5745; P.s6 = 0.750; break;
        case 40: P.rs6 = 0.0000; P.s18 = 0.2904; P.rs18 = 7.3141; P.s6 = 0.820; break;
        case 41: P.rs6 = 0.5607; P.s18 = 3.9027; P.rs18 = 4.5622; break;
        case 42: P.rs6 = 0.4249; P.s18 = 2.1849; P.rs18 = 4.2783; break;
        case 43: P.rs6 = 0.1702; P.s18 = 0.9841; P.rs18 = 3.8506; break;
        case 44: P.rs6 = 0.5014; P.s18 = 4.0672; P.rs18 = 4.8409; break;
        case 45: P.rs6 = 0.3563; P.s18 = 1.0821; P.rs18 = 4.3359; break;
        case 46: P.rs6 = 0.3807; P.s18 = 2.3363; P.rs18 = 5.8844; break;
        case 47: P.rs6 = 0.2211; P.s18 = 2.6910; P.rs18 = 6.7278; break;
        case 48: P.rs6 = 0.4650; P.s18 = 2.9215; P.rs18 = 6.2003; break;
        case 49: P.rs6 = 0.4171; P.s18 = 0.8777; P.rs18 = 2.9149; break;
        case 50: P.rs6 = 0.3063; P.s18 = 0.5022; P.rs18 = 3.9856; break;
        case 51: P.rs6 = 0.4860; P.s18 = 0.0000; P.rs18 = 4.5000; break;
        case 52: P.rs6 = 0.4860; P.s18 = 0.0000; P.rs18 = 4.5000; break;
        case 53: P.rs6 = 0.5660; P.s18 = 0.3908; P.rs18 = 3.1280; break;
        case 54: P.rs6 = 0.4948; P.s18 = 0.7898; P.rs18 = 5.7308; break;
        default:
            throw std::runtime_error("cuda-d3: functional name unknown: " + functional);
            break;
    }
}

// D3M parameters adapted from simple-dftd3 1.6.0 param.f90 (LGPL-3.0-or-later), 2026-10-30.
// p1 and p2 are rs6 and beta for D3M(0), a1 and a2 for D3M(BJ).
struct D3MPar {
    const char* name;
    double s6, s8, p1, p2;
};
static const D3MPar d3m_zero[] = {
    {"b2plyp", 0.640000, 0.717543, 1.313134, 0.016035},
    {"b3lyp", 1.0, 1.532981, 1.338153, 0.013988},
    {"b3lyp5", 1.0, 1.532981, 1.338153, 0.013988},
    {"b3lypg", 1.0, 1.532981, 1.338153, 0.013988},
    {"b3lyp3", 1.0, 1.532981, 1.338153, 0.013988},
    {"dm21", 1.0, 1.532981, 1.338153, 0.013988},
    {"dm21m", 1.0, 1.532981, 1.338153, 0.013988},
    {"dm21mc", 1.0, 1.532981, 1.338153, 0.013988},
    {"dm21mu", 1.0, 1.532981, 1.338153, 0.013988},
    {"b97d", 1.0, 1.020078, 1.151808, 0.035964},
    {"blyp", 1.0, 1.841686, 1.279637, 0.014370},
    {"bp", 1.0, 1.945174, 1.233460, 0.000000},
    {"bp86", 1.0, 1.945174, 1.233460, 0.000000},
    {"pbe", 1.0, 0.000000, 2.340218, 0.129434},
    {"pbe0", 1.0, 0.000081, 2.077949, 0.116755},
    {"pbeh", 1.0, 0.000081, 2.077949, 0.116755},
    {"lcwpbe", 1.0, 1.280619, 1.366361, 0.003160},
};
static const D3MPar d3m_bj[] = {
    {"b2plyp", 0.640000, 0.672820, 0.486434, 3.656466},
    {"b3lyp", 1.0, 1.466677, 0.278672, 4.606311},
    {"b3lyp5", 1.0, 1.466677, 0.278672, 4.606311},
    {"b3lypg", 1.0, 1.466677, 0.278672, 4.606311},
    {"b3lyp3", 1.0, 1.466677, 0.278672, 4.606311},
    {"dm21", 1.0, 1.466677, 0.278672, 4.606311},
    {"dm21m", 1.0, 1.466677, 0.278672, 4.606311},
    {"dm21mc", 1.0, 1.466677, 0.278672, 4.606311},
    {"dm21mu", 1.0, 1.466677, 0.278672, 4.606311},
    {"b97d", 1.0, 1.206988, 0.240184, 3.864426},
    {"blyp", 1.0, 1.875007, 0.448486, 3.610679},
    {"bp", 1.0, 3.140281, 0.821850, 2.728151},
    {"bp86", 1.0, 3.140281, 0.821850, 2.728151},
    {"pbe", 1.0, 0.358940, 0.012092, 5.938951},
    {"pbe0", 1.0, 0.528823, 0.007912, 6.162326},
    {"pbeh", 1.0, 0.528823, 0.007912, 6.162326},
    {"lcwpbe", 1.0, 0.906564, 0.563761, 3.593680},
};

static void setfuncpar_d3m(CudaD3Params& P, const std::string& functional, bool bj) {
    std::string key;
    for (char c : functional)
        if (c != '-') key += c;
    const D3MPar* t = bj ? d3m_bj : d3m_zero;
    const size_t n = (bj ? sizeof(d3m_bj) : sizeof(d3m_zero)) / sizeof(D3MPar);
    for (size_t k = 0; k < n; ++k)
        if (const D3MPar& e = t[k]; key == e.name) {
            P.s6 = e.s6;
            P.s18 = e.s8;
            P.rs6 = e.p1;
            P.rs18 = bj ? e.p2 : 1.0;
            P.bet = bj ? 0.0 : e.p2;
            P.alp = 14.0;
            return;
        }
    throw std::runtime_error("cuda-d3: functional name unknown: " + functional);
}
