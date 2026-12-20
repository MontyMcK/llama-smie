// The MoE expert cache state, shared by the internal ops ggml_internal_cache_assign and ggml_internal_cache_book.
// Port of ggml/src/ggml-cuda/internal-ops.cu (cache_state, cache_move, cache_use, cache_class_of); the layout is the
// one of the host side (moe_cache_lru) and of tests/test-moe-cache-ops.cpp:
//   map      I32 [n_expert, n_layer]: slot of each expert, -1 if not cached
//   lru      I32 [4*n_slots + 2*n_class + 4 + 2*n_log]: key (layer*n_expert + expert, -1 if empty), prev, next and class of each slot,
//            head and tail of each class list, the slots in use, then the log of the last assign:
//            hits, misses, tokens, then (expert, slot) of each hit and of each miss
//   crf      F32 [n_expert, n_layer]: decayed number of uses of each expert
//   last_use I64 [n_expert, n_layer]: clock of the layer at the last use of each expert, -1 if not used
//   clock    I64 [n_layer + 2]: tokens seen by each layer, then the hits and the misses of all layers
//   decay    F32 [n_decay + n_class]: decay of the CRF after d tokens, then the least CRF of each class
//   carry    I32 [n_layer]: fraction of a miss that each layer carries to its next assign with a share, in 1/65536
// Unused bindings (book, assign without a share) are bound to the lru descriptor and never touched.
// The state buffers are coherent: one invocation updates the lists, the others read them after a barrier.

#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(push_constant) uniform parameter {
    // offsets in elements from the start of each descriptor
    uint off_ids, off_dst, off_carry, off_map, off_lru, off_crf, off_last_use, off_clock, off_decay;
    int  il, n_ids, n_tokens; uint share_q; int n_zero;
    int  n_expert, n_layer, n_slots, n_class, n_decay, n_log, has_carry;
};

layout(binding = 0, std430) readonly buffer Ids     { int     data_ids[];      };
layout(binding = 1, std430) coherent buffer Dst     { int     data_dst[];      };
layout(binding = 2, std430) coherent buffer Carry   { int     data_carry[];    };
layout(binding = 3, std430) coherent buffer Map     { int     data_map[];      };
layout(binding = 4, std430) coherent buffer Lru     { int     data_lru[];      };
layout(binding = 5, std430) coherent buffer Crf     { float   data_crf[];      };
layout(binding = 6, std430) coherent buffer LastUse { int64_t data_last_use[]; };
layout(binding = 7, std430) coherent buffer Clock   { int64_t data_clock[];    };
layout(binding = 8, std430) readonly buffer Decay   { float   data_decay[];    };

// lru: the arrays of the slots, the class lists, the slots in use and the log
int  lru_get(const int i)              { return data_lru[off_lru + uint(i)]; }
void lru_set(const int i, const int v) { data_lru[off_lru + uint(i)] = v; }

int  key_of (const int s) { return lru_get(0*n_slots + s); }
int  prev_of(const int s) { return lru_get(1*n_slots + s); }
int  next_of(const int s) { return lru_get(2*n_slots + s); }
int  list_of(const int s) { return lru_get(3*n_slots + s); }
int  head_of(const int c) { return lru_get(4*n_slots + c); }
int  tail_of(const int c) { return lru_get(4*n_slots + n_class + c); }
int  n_filled_get()       { return lru_get(4*n_slots + 2*n_class); }
int  log_get(const int i) { return lru_get(4*n_slots + 2*n_class + 1 + i); }

void set_key_of (const int s, const int v) { lru_set(0*n_slots + s, v); }
void set_prev_of(const int s, const int v) { lru_set(1*n_slots + s, v); }
void set_next_of(const int s, const int v) { lru_set(2*n_slots + s, v); }
void set_list_of(const int s, const int v) { lru_set(3*n_slots + s, v); }
void set_head_of(const int c, const int v) { lru_set(4*n_slots + c, v); }
void set_tail_of(const int c, const int v) { lru_set(4*n_slots + n_class + c, v); }
void n_filled_set(const int v)             { lru_set(4*n_slots + 2*n_class, v); }
void log_set(const int i, const int v)     { lru_set(4*n_slots + 2*n_class + 1 + i, v); }

int64_t clock_get(const int l)    { return data_clock[off_clock + uint(l)]; }
void    clock_set(const int l, const int64_t v) { data_clock[off_clock + uint(l)] = v; }
int64_t last_use_get(const int key) { return data_last_use[off_last_use + uint(key)]; }
float   crf_get(const int key)    { return data_crf[off_crf + uint(key)]; }
float   decay_get(const int i)    { return data_decay[off_decay + uint(i)]; }

// move slot s to the most recently used end of list c
void cache_move(const int s, const int c) {
    const int from = list_of(s);
    if (from == c && s == tail_of(from)) {
        return;
    }
    const int p = prev_of(s);
    const int n = next_of(s);
    if (p >= 0) {
        set_next_of(p, n);
    } else {
        set_head_of(from, n);
    }
    if (n >= 0) {
        set_prev_of(n, p);
    } else {
        set_tail_of(from, p);
    }
    const int t = tail_of(c);
    set_prev_of(s, t);
    set_next_of(s, -1);
    if (t >= 0) {
        set_next_of(t, s);
    } else {
        set_head_of(c, s);
    }
    set_tail_of(c, s);
    set_list_of(s, c);
}

// the CRF of a key at its use by layer il, the same fused multiply-add as on the host and in CUDA (fmaf)
void cache_use(const int key) {
    const int64_t cl = clock_get(il);
    const int64_t d  = cl - last_use_get(key);
    const float   f  = d < int64_t(n_decay) ? decay_get(int(d)) : 0.0;
    precise float r  = fma(crf_get(key), f, 1.0);
    data_crf[off_crf + uint(key)]           = r;
    data_last_use[off_last_use + uint(key)] = cl;
}

int cache_class_of(const int key) {
    const float crf = crf_get(key);
    int c = 0;
    for (int i = 1; i < n_class; ++i) {
        c += crf >= decay_get(n_decay + i) ? 1 : 0;
    }
    return c;
}
