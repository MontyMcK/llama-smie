// AVX-512 (VBMI + VNNI) MXFP4 x Q8_0 matrix-vector kernel for mul_mat_id with few columns (decode, short ubatches).
// Bit-exact with ggml_vec_dot_mxfp4_q8_0 (AVX2 path): the same int32 partials (4 products per lane), the same
// scale product, the same fmadd chain per even/odd block and the same final horizontal sum.
// What it adds: the weights of a pair of blocks are decoded once for up to 4 columns, 4 rows run interleaved
// (independent fmadd chains), and the rows are prefetched in software ahead of the hardware prefetcher, which
// stops at 4 KiB page boundaries.

#include "mxfp4-mmid.h"

#include "ggml-cpu.h"

#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <atomic>
#include <vector>
#include <algorithm>

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VBMI__) && defined(__AVX512VNNI__) && defined(__F16C__)
#define GGML_MXFP4_MMID 1
#include <immintrin.h>
#endif

namespace {

struct blk_q8 { uint16_t d; int8_t qs[32]; };
static_assert(sizeof(blk_q8) == 34, "");

// one pair of Q8_0 blocks (64 activations) in the layout of the kernel
struct alignas(64) act_pair {
    int8_t  y[64];      // block A qs, block B qs
    int32_t init[16];   // -12 * the sum of the 4 activations of each dword (the weights are unsigned, +12)
    float   dyh[16];    // fp32(d)/2 of A (x8), of B (x8)
};
static_assert(sizeof(act_pair) == 192, "");

int prefetch_bytes() {
    static int pf = -1;
    if (pf < 0) {
        const char * env = getenv("GGML_MXFP4_PREFETCH");
        pf = env != nullptr ? atoi(env) : 2048;
    }
    return pf;
}

#ifdef GGML_MXFP4_MMID

struct consts {
    __m512i idxq, idxe, shv, m4, tbl, e1;
    __mmask64 ld, emask;
    consts() {
        alignas(64) uint8_t iq[64], ie[64];
        for (int k = 0; k < 16; ++k) {
            iq[k]      = 1 + k;  iq[16 + k] = 1 + k;
            iq[32 + k] = 18 + k; iq[48 + k] = 18 + k;
        }
        for (int k = 0; k < 64; ++k) {
            ie[k] = k < 32 ? 0 : 17;
        }
        idxq = _mm512_load_si512(iq);
        idxe = _mm512_load_si512(ie);
        alignas(64) uint16_t sh[32];
        for (int k = 0; k < 32; ++k) {
            sh[k] = ((k / 8) & 1) ? 4 : 0;
        }
        shv = _mm512_load_si512(sh);
        m4  = _mm512_set1_epi8(0x0f);
        // kvalues_mxfp4 + 12
        const int8_t kv[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
        alignas(64) int8_t t[64];
        for (int k = 0; k < 64; ++k) {
            t[k] = (int8_t) (kv[k % 16] + 12);
        }
        tbl   = _mm512_load_si512(t);
        e1    = _mm512_set1_epi32(0x00400000); // e8m0 0: 2^-127, 2^-128 after the /2 of dyh, as GGML_E8M0_TO_FP32_HALF
        ld    = (__mmask64) 0x3FFFFFFFFull;    // 34 bytes, no read past the row
        emask = (__mmask64) 0x1111111111111111ull;
    }
};

const consts & K() {
    static const consts k;
    return k;
}

inline float hsum8(__m512 acc) {
    // as hsum_float_8(_mm256_add_ps(accum1, accum2))
    const __m256 x = _mm256_add_ps(_mm512_castps512_ps256(acc), _mm512_extractf32x8_ps(acc, 1));
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

inline void decode_pair(const consts & k, const uint8_t * p, __m512i & wv, __m512 & dw) {
    const __m512i raw = _mm512_maskz_loadu_epi8(k.ld, p);
    const __m512i q   = _mm512_permutexvar_epi8(k.idxq, raw);
    const __m512i n   = _mm512_and_si512(_mm512_srlv_epi16(q, k.shv), k.m4);
    wv = _mm512_shuffle_epi8(k.tbl, n);
    const __m512i ev  = _mm512_maskz_permutexvar_epi8(k.emask, k.idxe, raw);
    __m512i bits = _mm512_slli_epi32(ev, 23);
    bits = _mm512_mask_mov_epi32(bits, _mm512_cmpeq_epi32_mask(ev, _mm512_setzero_si512()), k.e1);
    dw = _mm512_castsi512_ps(bits);
}

// R consecutive rows (stride rb bytes) x C columns, np pairs per row; out[c][r]
template <int R, int C>
inline void kern(const consts & k, const uint8_t * w, size_t rb, int64_t np,
                 const act_pair * const * act, float * const * out, int64_t r_out, int pf) {
    __m512 acc[R][C];
    for (int r = 0; r < R; ++r) for (int c = 0; c < C; ++c) acc[r][c] = _mm512_setzero_ps();
    for (int64_t m = 0; m < np; ++m) {
        if (pf) {
            for (int r = 0; r < R; ++r) _mm_prefetch((const char *) w + r*rb + 34*m + pf, _MM_HINT_T0);
        }
        for (int r = 0; r < R; ++r) {
            __m512i wv; __m512 dw;
            decode_pair(k, w + r*rb + 34*m, wv, dw);
            for (int c = 0; c < C; ++c) {
                const act_pair & a = act[c][m];
                const __m512i i = _mm512_dpbusd_epi32(_mm512_load_si512(a.init), wv, _mm512_load_si512(a.y));
                const __m512  s = _mm512_mul_ps(dw, _mm512_load_ps(a.dyh));
                acc[r][c] = _mm512_fmadd_ps(s, _mm512_cvtepi32_ps(i), acc[r][c]);
            }
        }
    }
    for (int r = 0; r < R; ++r) for (int c = 0; c < C; ++c) out[c][r_out + r] = hsum8(acc[r][c]);
}

template <int R>
inline void kern_c(const consts & k, const uint8_t * w, size_t rb, int64_t np,
                   const act_pair * const * act, float * const * out, int64_t r_out, int nc, int pf) {
    switch (nc) {
        case 1: kern<R, 1>(k, w, rb, np, act, out, r_out, pf); break;
        case 2: kern<R, 2>(k, w, rb, np, act, out, r_out, pf); break;
        case 3: kern<R, 3>(k, w, rb, np, act, out, r_out, pf); break;
        default: kern<R, 4>(k, w, rb, np, act, out, r_out, pf); break;
    }
}

#endif // GGML_MXFP4_MMID

} // namespace

extern "C" {

bool ggml_mxfp4_mmid_available(void) {
#ifdef GGML_MXFP4_MMID
    static int on = -1;
    if (on < 0) {
        const char * env = getenv("GGML_MXFP4_MMID");
        on = env == nullptr || atoi(env) != 0;
    }
    return on;
#else
    return false;
#endif
}

size_t ggml_mxfp4_mmid_act_size(int64_t k, int64_t n_rows) {
    return (size_t) n_rows*(size_t) (k/64)*sizeof(act_pair);
}

void ggml_mxfp4_mmid_prep(const void * q8, size_t row_size, int64_t k, int64_t n_rows, void * act, int ith, int nth) {
    const int64_t np = k/64;
    for (int64_t j = ith; j < n_rows; j += nth) {
        const blk_q8 * q = (const blk_q8 *) ((const char *) q8 + j*row_size);
        act_pair * out = (act_pair *) act + j*np;
        for (int64_t m = 0; m < np; ++m) {
            const blk_q8 & A = q[2*m + 0];
            const blk_q8 & B = q[2*m + 1];
            act_pair & p = out[m];
            memcpy(p.y +  0, A.qs, 32);
            memcpy(p.y + 32, B.qs, 32);
            for (int i = 0; i < 8; ++i) {
                p.init[i]     = -12*(A.qs[4*i] + A.qs[4*i + 1] + A.qs[4*i + 2] + A.qs[4*i + 3]);
                p.init[8 + i] = -12*(B.qs[4*i] + B.qs[4*i + 1] + B.qs[4*i + 2] + B.qs[4*i + 3]);
            }
#ifdef GGML_MXFP4_MMID
            const float da = _cvtsh_ss(A.d)*0.5f;
            const float db = _cvtsh_ss(B.d)*0.5f;
#else
            const float da = 0.0f, db = 0.0f;
#endif
            for (int i = 0; i < 8; ++i) {
                p.dyh[i]     = da;
                p.dyh[8 + i] = db;
            }
        }
    }
}

void ggml_mxfp4_mmid_rows(const void * w, size_t nb01, int64_t k, int64_t r0, int64_t r1,
                          const void * const * act_cols, float * const * out_cols, int nc) {
#ifdef GGML_MXFP4_MMID
    const consts & kc = K();
    const int64_t np = k/64;
    const int pf = prefetch_bytes();
    const uint8_t * wb = (const uint8_t *) w;
    for (int c0 = 0; c0 < nc; c0 += 4) {
        const int cc = nc - c0 < 4 ? nc - c0 : 4;
        const act_pair * const * a = (const act_pair * const *) act_cols + c0;
        float * const * o = out_cols + c0;
        int64_t r = r0;
        for (; r + 4 <= r1; r += 4) {
            kern_c<4>(kc, wb + r*nb01, nb01, np, a, o, r, cc, pf);
        }
        for (; r < r1; ++r) {
            kern_c<1>(kc, wb + r*nb01, nb01, np, a, o, r, cc, pf);
        }
    }
#else
    (void) w; (void) nb01; (void) k; (void) r0; (void) r1; (void) act_cols; (void) out_cols; (void) nc;
    abort();
#endif
}

bool ggml_cpu_moe_mxfp4_relu2(int n_threads,
        const float * x, size_t x_nb1, const int32_t * ids, size_t ids_nb1, int n_used, int n_tok,
        const void * up, size_t up_nb1, size_t up_nb2, int64_t d, int64_t f,
        const void * dn, size_t dn_nb1, size_t dn_nb2,
        float * out, size_t out_nb1, size_t out_nb2, float clamp_in, float clamp_out) {
#if defined(GGML_MXFP4_MMID) && defined(GGML_USE_OPENMP)
    if (!ggml_mxfp4_mmid_available() || d % 64 != 0 || f % 64 != 0 || n_tok < 1 || n_used < 1 || n_threads < 1) {
        return false;
    }
    const ggml_from_float_t q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    if (q8 == nullptr) {
        return false;
    }
    const int64_t CU = 64; // rows of up per item: one pair of the activations of down
    const int64_t CD = 16; // rows of down per item
    const int     MC = 8;  // columns per unique expert entry

    struct uexp { int32_t e; int nc; float * out[MC]; const act_pair * act[MC]; };
    // the calling thread's buffers (one call at a time per caller)
    thread_local std::vector<act_pair> act_up, act_dn;
    thread_local std::vector<blk_q8>   qb;
    thread_local std::vector<uexp>     ue;
    thread_local std::vector<float>    tmp;

    act_up.resize((size_t) n_tok*(d/64));
    qb.resize(d/32);
    for (int t = 0; t < n_tok; ++t) {
        q8((const float *) ((const char *) x + t*x_nb1), qb.data(), d);
        ggml_mxfp4_mmid_prep(qb.data(), sizeof(blk_q8)*(d/32), d, 1, act_up.data() + (size_t) t*(d/64), 0, 1);
    }
    ue.clear();
    for (int t = 0; t < n_tok; ++t) {
        const int32_t * id = (const int32_t *) ((const char *) ids + t*ids_nb1);
        for (int k = 0; k < n_used; ++k) {
            float * o = (float *) ((char *) out + k*out_nb1 + t*out_nb2);
            if (id[k] < 0) {
                memset(o, 0, d*sizeof(float));
                continue;
            }
            size_t u = 0;
            while (u < ue.size() && !(ue[u].e == id[k] && ue[u].nc < MC)) {
                ++u;
            }
            if (u == ue.size()) {
                ue.push_back({ id[k], 0, {}, {} });
            }
            ue[u].out[ue[u].nc] = o;
            ue[u].act[ue[u].nc] = act_up.data() + (size_t) t*(d/64);
            ue[u].nc++;
        }
    }
    if (ue.empty()) {
        return true;
    }
    const int nu = (int) ue.size();
    act_dn.resize((size_t) nu*MC*(f/64));
    const int nth_max = n_threads;
    tmp.resize((size_t) nth_max*MC*CU);

    const int64_t items_up = (int64_t) nu*(f/CU);
    const int64_t items_dn = (int64_t) nu*((d + CD - 1)/CD);
    std::atomic<int64_t> ctr_up{0}, ctr_dn{0};
    const consts & kc = K();
    const int pf = prefetch_bytes();
    uexp * U = ue.data();
    act_pair * AD = act_dn.data();
    float * TB = tmp.data();

    #pragma omp parallel num_threads(nth_max)
    {
        const int ith = omp_get_thread_num();
        float * tb = TB + (size_t) ith*MC*CU;
        blk_q8 qd[CU/32];
        for (int64_t it; (it = ctr_up.fetch_add(1, std::memory_order_relaxed)) < items_up; ) {
            const int u = (int) (it / (f/CU));
            const int64_t r0 = (it % (f/CU))*CU;
            const uexp & E = U[u];
            float * o[MC];
            for (int c = 0; c < E.nc; ++c) {
                o[c] = tb + c*CU - r0;
            }
            const uint8_t * w = (const uint8_t *) up + (size_t) E.e*up_nb2;
            for (int c0 = 0; c0 < E.nc; c0 += 4) {
                const int cc = std::min(4, E.nc - c0);
                for (int64_t r = r0; r < r0 + CU; r += 4) {
                    kern_c<4>(kc, w + r*up_nb1, up_nb1, d/64, E.act + c0, o + c0, r, cc, pf);
                }
            }
            for (int c = 0; c < E.nc; ++c) {
                float * v = tb + c*CU;
                if (clamp_in != 0.0f) {
                    // scale, tanh, scale (the relu clamp of the graph), each rounded as the ops are
                    for (int64_t i = 0; i < CU; ++i) {
                        const float a = v[i]*clamp_in;
                        const float b = tanhf(a);
                        v[i] = b*clamp_out;
                    }
                }
                for (int64_t i = 0; i < CU; ++i) {
                    const float y = v[i] > 0.0f ? v[i] : 0.0f; // relu, then sqr, as the graph
                    v[i] = y*y;
                }
                q8(v, qd, CU);
                ggml_mxfp4_mmid_prep(qd, sizeof(qd), CU, 1, AD + ((size_t) u*MC + c)*(f/64) + r0/64, 0, 1);
            }
        }
        #pragma omp barrier
        for (int64_t it; (it = ctr_dn.fetch_add(1, std::memory_order_relaxed)) < items_dn; ) {
            const int64_t nchunk = (d + CD - 1)/CD;
            const int u = (int) (it / nchunk);
            const int64_t r0 = (it % nchunk)*CD, r1 = std::min(r0 + CD, d);
            const uexp & E = U[u];
            const act_pair * a[MC];
            for (int c = 0; c < E.nc; ++c) {
                a[c] = AD + ((size_t) u*MC + c)*(f/64);
            }
            ggml_mxfp4_mmid_rows((const uint8_t *) dn + (size_t) E.e*dn_nb2, dn_nb1, f, r0, r1, (const void * const *) a, E.out, E.nc);
        }
    }
    return true;
#else
    (void) n_threads; (void) x; (void) x_nb1; (void) ids; (void) ids_nb1; (void) n_used; (void) n_tok;
    (void) up; (void) up_nb1; (void) up_nb2; (void) d; (void) f; (void) dn; (void) dn_nb1; (void) dn_nb2;
    (void) out; (void) out_nb1; (void) out_nb2; (void) clamp_in; (void) clamp_out;
    return false;
#endif
}

}
