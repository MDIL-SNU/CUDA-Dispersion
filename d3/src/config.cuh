
constexpr double AU_TO_ANG = 0.52917726;
constexpr double AU_TO_EV = 27.21138505;
constexpr float K1 = 16.0f;
constexpr float K3 = -4.0f;
constexpr int MAXC = 5;
constexpr int TPB = 128;
#ifndef CUDAD3_TILE
#define CUDAD3_TILE 128
#endif
constexpr int TILE = CUDAD3_TILE;
#ifndef CUDAD3_MINBLOCKS
#define CUDAD3_MINBLOCKS 1
#endif
#ifndef CUDAD3_COMPACT
#define CUDAD3_COMPACT 1
#endif
#ifndef CUDAD3_CELLFLUSH
#define CUDAD3_CELLFLUSH 1
#endif
#ifndef CUDAD3_VI
#define CUDAD3_VI 1
#endif
#ifndef CUDAD3_FASTDIV
#define CUDAD3_FASTDIV 1
#endif
#ifndef CUDAD3_PACKED
#define CUDAD3_PACKED 1
#endif
#ifndef CUDAD3_C6_DIRECT
#define CUDAD3_C6_DIRECT 0
#endif
#ifndef CUDAD3_ATOMICS
#define CUDAD3_ATOMICS 0
#endif
#ifndef CUDAD3_BRUTE
#define CUDAD3_BRUTE 0
#endif
#ifndef CUDAD3_MALLOC_EACH
#define CUDAD3_MALLOC_EACH 0
#endif
#ifndef CUDAD3_W4
#define CUDAD3_W4 0
#endif
#if CUDAD3_W4
#define CUDAD3_SELF_TAG(i, t) ((i) | ((t) << 24))
#else
#define CUDAD3_SELF_TAG(i, t) (i)
#endif
#if CUDAD3_C6_DIRECT
#undef CUDAD3_VI
#define CUDAD3_VI 0
#endif
#ifndef CUDAD3_PREC
#define CUDAD3_PREC 0
#endif

#if CUDAD3_PREC >= 2
typedef double real;
typedef double4 real4;
typedef double2 real2;
#else
typedef float real;
typedef float4 real4;
typedef float2 real2;
#endif

constexpr int MAXT_VI = 8;
constexpr int BATCH_NMAX_MAX = 4096;
constexpr double FALLBACK_LOG = -227.95592420641051;
constexpr float CN_NEAR2 = 3.24f;


#ifndef CUDAD3_FLUSH_TILES
#define CUDAD3_FLUSH_TILES 8
#endif

#ifndef CUDAD3_NCHUNK
#define CUDAD3_NCHUNK 32
#endif

#ifndef CUDAD3_PROF
#define CUDAD3_PROF 0
#endif
#ifndef CUDAD3_CLASSIC
#define CUDAD3_CLASSIC 0
#endif
#ifndef CUDAD3_NOFALLBACK
#define CUDAD3_NOFALLBACK 0
#endif
#ifndef CUDAD3_FASTRCP
#define CUDAD3_FASTRCP 0
#endif
#ifndef CUDAD3_FASTRSQ
#define CUDAD3_FASTRSQ 0
#endif
#ifndef CUDAD3_TABSM
#define CUDAD3_TABSM 0
#endif
#ifndef CUDAD3_NOVIR
#define CUDAD3_NOVIR 0
#endif
#ifndef CUDAD3_UNROLL2
#define CUDAD3_UNROLL2 0
#endif
#ifndef CUDAD3_VREG
#define CUDAD3_VREG 0
#endif
#if CUDAD3_W4 && (CUDAD3_PREC != 0 || CUDAD3_UNROLL2 || CUDAD3_PROF == 4 || \
                  CUDAD3_PROF == 5 || CUDAD3_C6_DIRECT)
#error \
    "CUDAD3_W4 needs PREC 0 and is incompatible with UNROLL2, PROF 4/5 and C6_DIRECT"
#endif
#ifndef CUDAD3_MIRROR
#define CUDAD3_MIRROR 0
#endif
#if CUDAD3_MIRROR && !CUDAD3_PACKED
#error "CUDAD3_MIRROR needs CUDAD3_PACKED=1"
#endif


#ifndef CUDAD3_N3_PROF
#define CUDAD3_N3_PROF 0
#endif

#ifndef CUDAD3_N3_EXP
#define CUDAD3_N3_EXP 1
#endif
#ifndef CUDAD3_N3_X
#define CUDAD3_N3_X 0
#endif
#ifndef CUDAD3_N3_MINB_CN
#define CUDAD3_N3_MINB_CN 5
#endif
#ifndef CUDAD3_N3_MINB_GR
#define CUDAD3_N3_MINB_GR 5
#endif
constexpr int N3_ITEM_WARPS = 960;


#ifndef CPN3_MINB
#define CPN3_MINB 4
#endif
constexpr int CP_ITEM_BLOCKS = 192;
#ifndef CPN3_PROF
#define CPN3_PROF 0
#endif
#ifndef CPN3_VIR
#define CPN3_VIR 0
#endif
#ifndef CPN3_ABL
#define CPN3_ABL 0
#endif
#ifndef CPN3_JH
#define CPN3_JH 1
#endif

#ifndef CPN3_ASM
#define CPN3_ASM 1
#endif
#ifndef CPN3_UBR
#define CPN3_UBR 0
#endif
#ifndef CPN3_RS
#define CPN3_RS 0
#endif
#ifndef CPN3_JPT
#define CPN3_JPT 2
#endif
#if CPN3_JPT == 2
#undef CPN3_JH
#define CPN3_JH 0
#endif
#ifndef CPN3_HM
#define CPN3_HM 0
#endif

#ifndef CUDAD3_TEST_LIMITS
#define CUDAD3_TEST_LIMITS 0
#endif
#ifndef CP_VSHIFT_TEST
#define CP_VSHIFT_TEST 58
#endif

#ifndef CPN3_SKIP
#define CPN3_SKIP 0
#endif
