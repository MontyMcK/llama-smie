#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// AVX-512 MXFP4 x Q8_0 rows kernel for mul_mat_id with few columns (see mxfp4-mmid.cpp); GGML_MXFP4_MMID=0 turns it off
bool   ggml_mxfp4_mmid_available(void);
// bytes of the converted activations of n_rows rows of k values
size_t ggml_mxfp4_mmid_act_size(int64_t k, int64_t n_rows);
// converts the Q8_0 rows (row_size bytes apart) for the kernel, rows split over the threads
void   ggml_mxfp4_mmid_prep(const void * q8, size_t row_size, int64_t k, int64_t n_rows, void * act, int ith, int nth);
// rows [r0, r1) of one expert (nb01 bytes per row, k values) for nc columns: out_cols[c][r] = w[r] . act_cols[c]
void   ggml_mxfp4_mmid_rows(const void * w, size_t nb01, int64_t k, int64_t r0, int64_t r1,
                            const void * const * act_cols, float * const * out_cols, int nc);

// the MoE FFN chain mul_mat_id(up) -> [scale, tanh, scale] -> relu -> sqr -> mul_mat_id(down) of MXFP4 experts in one parallel
// region (one barrier), bit-exact with the graph: out[t][k] = down_e(relu(c(up_e(x[t])))^2) for e = ids[t][k] >= 0, zeros for ids < 0,
// c(v) = clamp_out*tanh(clamp_in*v) if clamp_in != 0 (the relu clamp), else v
// up: [d, f, n_expert], down: [f, d, n_expert]; false if it cannot (nothing written then)
bool   ggml_cpu_moe_mxfp4_relu2(int n_threads,
        const float * x, size_t x_nb1, const int32_t * ids, size_t ids_nb1, int n_used, int n_tok,
        const void * up, size_t up_nb1, size_t up_nb2, int64_t d, int64_t f,
        const void * dn, size_t dn_nb1, size_t dn_nb2,
        float * out, size_t out_nb1, size_t out_nb2, float clamp_in, float clamp_out);

#ifdef __cplusplus
}
#endif
