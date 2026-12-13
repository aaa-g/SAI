/* Fixed-point inference. Only standard C library headers (+ optional Windows Sleep).
   GCC/Clang's 128-bit integer type keeps products bit-exact. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <stdatomic.h>
#if defined(_WIN32)
#include <windows.h>
#else
#include <sched.h>
#include <time.h>
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SAI_X86 1
#endif

typedef int64_t I;
typedef __int128 Wide;
enum { D=576, H=64, KV=192, FF=1536, MAX_POS=8192, ONE=1048576 };
#define UNIT ((I)1 << 40)
#define BOUND ((I)1 << 44)
#define CHECK(v) do { if ((v) <= -BOUND || (v) >= BOUND) return 0; } while (0)

typedef struct {
    I *scale;
    int8_t *data;
    int height, width;
} Matrix;

typedef struct {
    Matrix q, k, v, o, gate, up, down;
    I before[D], after[D];
} Layer;

/* Parse the data-only Python tuple format without executing any source. */
int read_rows(const char *src, Matrix *m, int start) {
    const char *p = strstr(src, "ROWS = (");
    if (!p || start < 0) return -1;
    p += 8;
    int row = start;
    unsigned char hex[256];
    memset(hex, 255, sizeof hex);
    for (int i=0; i<16; i++) hex[(int)"0123456789abcdef"[i]] = i;
    while ((p = strchr(p, '('))) {
        if (row >= m->height) return -1;
        p++;
        char *end;
        errno = 0;
        if (!m->data) {
            for (int i=0; i<D; i++) {
                I gain = strtoll(p, &end, 10);
                if (errno || end == p || gain <= -BOUND || gain >= BOUND ||
                    *end != (i+1 == D ? ')' : ',')) return -1;
                m->scale[i] = gain;
                p = end+1;
            }
        } else {
            I scale = strtoll(p, &end, 10);
            if (errno || end == p || scale < 0 || scale >= BOUND ||
                strncmp(end, ", '", 3)) return -1;
            p = end+3;
            int8_t *out = m->data + (size_t)row * m->width;
            for (int i=0; i<m->width; i++) {
                int a = hex[(unsigned char)*p++];
                if (a>15) return -1;
                int b = hex[(unsigned char)*p++];
                if (b>15) return -1;
                int byte = 16*a+b;
                out[i] = byte < 128 ? byte : byte-256;
            }
            if (*p != '\'') return -1;
            m->scale[row] = scale;
        }
        row++;
    }
    return row;
}

static inline Wide floor_div(Wide a, Wide b) {
    return a < 0 ? -1 - ((-1-a)/b) : a/b;
}

static inline Wide shift(Wide a, int n) {
    return a < 0 ? -1 - ((-1-a) >> n) : a >> n;
}

static I root(Wide n) {
    Wide bit = (Wide)1 << 88, r = 0;
    while (bit) {
        if (n >= r+bit) {
            n -= r+bit;
            r = (r>>1)+bit;
        } else r >>= 1;
        bit >>= 2;
    }
    return (I)r;
}

int normalize(const I *x, const I *gain, I *out) {
    Wide sq = 0;
    for (int i=0; i<D; i++) {
        CHECK(x[i]);
        sq += (Wide)x[i]*x[i];
    }
    I rms = root(sq/D + UNIT/100000);
    I denom = rms * 1024;
    for (int i=0; i<D; i++) {
        Wide v = floor_div((Wide)x[i]*gain[i], denom);
        CHECK(v);
        out[i] = (I)v;
    }
    return 1;
}

typedef struct {
    _Alignas(64) int16_t low[FF];
    _Alignas(64) int16_t high[FF];
    int valid;
} SplitVec;

#ifdef SAI_X86
static int g_isa = -1; /* 0=scalar, 1=avx512bw, 2=avx512vnni */
static inline int detect_isa(void) {
    if (g_isa < 0) {
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
            g_isa = __builtin_cpu_supports("avx512vnni") ? 2 : 1;
        } else {
            g_isa = 0;
        }
    }
    return g_isa;
}

__attribute__((target("avx512f,avx512bw")))
static int split_activation(const I *x, int width, SplitVec *sv) {
    if (width > FF || (width % 32) != 0 || detect_isa() == 0) {
        sv->valid = 0;
        return 0;
    }
    const __m512i bias = _mm512_set1_epi64(32768);
    const __m512i limit = _mm512_set1_epi64(2147450879LL);
    const __m512i lower = _mm512_set1_epi64(-2147483648LL);
    for (int j=0; j<width; j+=8) {
        __m512i values = _mm512_loadu_si512(x+j);
        __m512i biased = _mm512_add_epi64(values, bias);
        if (_mm512_cmplt_epi64_mask(values, lower) || _mm512_cmpgt_epi64_mask(values, limit)) {
            sv->valid = 0;
            return 0;
        }
        _mm512_mask_cvtepi64_storeu_epi16(sv->low+j, 0xff, values);
        _mm512_mask_cvtepi64_storeu_epi16(sv->high+j, 0xff, _mm512_srai_epi64(biased, 16));
    }
    sv->valid = 1;
    return 1;
}

__attribute__((target("avx512f,avx512bw")))
static inline I reduce_pair(__m512i lo, __m512i hi) {
    __m512i a = _mm512_add_epi64(
        _mm512_cvtepi32_epi64(_mm512_castsi512_si256(lo)),
        _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(lo, 1)));
    __m512i b = _mm512_add_epi64(
        _mm512_cvtepi32_epi64(_mm512_castsi512_si256(hi)),
        _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(hi, 1)));
    return _mm512_reduce_add_epi64(_mm512_add_epi64(a, _mm512_slli_epi64(b, 16)));
}

/* 4-row unrolled AVX-512 VNNI kernel (single vpdpwssd per 32-elem MAC!) */
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static int project_vector_vnni(const Matrix *m, const SplitVec *sv, I *out, int start, int count) {
    const int width = m->width;
    const int16_t *low = sv->low;
    const int16_t *high = sv->high;
    int i = start;
    int end = start + count;
    for (; i + 3 < end; i += 4) {
        const int8_t *r0 = m->data + (size_t)(i+0)*width;
        const int8_t *r1 = m->data + (size_t)(i+1)*width;
        const int8_t *r2 = m->data + (size_t)(i+2)*width;
        const int8_t *r3 = m->data + (size_t)(i+3)*width;
        __m512i lo0 = _mm512_setzero_si512(), hi0 = _mm512_setzero_si512();
        __m512i lo1 = _mm512_setzero_si512(), hi1 = _mm512_setzero_si512();
        __m512i lo2 = _mm512_setzero_si512(), hi2 = _mm512_setzero_si512();
        __m512i lo3 = _mm512_setzero_si512(), hi3 = _mm512_setzero_si512();
        for (int j=0; j<width; j+=32) {
            __m512i xl = _mm512_load_si512(low+j);
            __m512i xh = _mm512_load_si512(high+j);
            __m512i w0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r0+j)));
            __m512i w1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r1+j)));
            __m512i w2 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r2+j)));
            __m512i w3 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r3+j)));
            lo0 = _mm512_dpwssd_epi32(lo0, w0, xl);
            hi0 = _mm512_dpwssd_epi32(hi0, w0, xh);
            lo1 = _mm512_dpwssd_epi32(lo1, w1, xl);
            hi1 = _mm512_dpwssd_epi32(hi1, w1, xh);
            lo2 = _mm512_dpwssd_epi32(lo2, w2, xl);
            hi2 = _mm512_dpwssd_epi32(hi2, w2, xh);
            lo3 = _mm512_dpwssd_epi32(lo3, w3, xl);
            hi3 = _mm512_dpwssd_epi32(hi3, w3, xh);
        }
        Wide v0 = shift((Wide)reduce_pair(lo0, hi0)*m->scale[i+0], 40); CHECK(v0); out[i+0] = (I)v0;
        Wide v1 = shift((Wide)reduce_pair(lo1, hi1)*m->scale[i+1], 40); CHECK(v1); out[i+1] = (I)v1;
        Wide v2 = shift((Wide)reduce_pair(lo2, hi2)*m->scale[i+2], 40); CHECK(v2); out[i+2] = (I)v2;
        Wide v3 = shift((Wide)reduce_pair(lo3, hi3)*m->scale[i+3], 40); CHECK(v3); out[i+3] = (I)v3;
    }
    for (; i < end; i++) {
        const int8_t *row = m->data + (size_t)i*width;
        __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
        for (int j=0; j<width; j+=32) {
            __m512i w = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(row+j)));
            lo = _mm512_dpwssd_epi32(lo, w, _mm512_load_si512(low+j));
            hi = _mm512_dpwssd_epi32(hi, w, _mm512_load_si512(high+j));
        }
        Wide value = shift((Wide)reduce_pair(lo, hi)*m->scale[i], 40);
        CHECK(value);
        out[i] = (I)value;
    }
    return 1;
}

__attribute__((target("avx512f,avx512bw,avx512vnni")))
static int argmax_vector_vnni(const Matrix *m, const SplitVec *sv, int start, int count,
                              int *best_idx_out, I *best_val_out) {
    const int width = m->width;
    const int16_t *low = sv->low;
    const int16_t *high = sv->high;
    int i = start;
    int end = start + count;
    int best_i = start;
    I best_v = -BOUND;
    int has_best = 0;

    for (; i + 3 < end; i += 4) {
        const int8_t *r0 = m->data + (size_t)(i+0)*width;
        const int8_t *r1 = m->data + (size_t)(i+1)*width;
        const int8_t *r2 = m->data + (size_t)(i+2)*width;
        const int8_t *r3 = m->data + (size_t)(i+3)*width;
        __m512i lo0 = _mm512_setzero_si512(), hi0 = _mm512_setzero_si512();
        __m512i lo1 = _mm512_setzero_si512(), hi1 = _mm512_setzero_si512();
        __m512i lo2 = _mm512_setzero_si512(), hi2 = _mm512_setzero_si512();
        __m512i lo3 = _mm512_setzero_si512(), hi3 = _mm512_setzero_si512();
        for (int j=0; j<width; j+=32) {
            __m512i xl = _mm512_load_si512(low+j);
            __m512i xh = _mm512_load_si512(high+j);
            __m512i w0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r0+j)));
            __m512i w1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r1+j)));
            __m512i w2 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r2+j)));
            __m512i w3 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r3+j)));
            lo0 = _mm512_dpwssd_epi32(lo0, w0, xl);
            hi0 = _mm512_dpwssd_epi32(hi0, w0, xh);
            lo1 = _mm512_dpwssd_epi32(lo1, w1, xl);
            hi1 = _mm512_dpwssd_epi32(hi1, w1, xh);
            lo2 = _mm512_dpwssd_epi32(lo2, w2, xl);
            hi2 = _mm512_dpwssd_epi32(hi2, w2, xh);
            lo3 = _mm512_dpwssd_epi32(lo3, w3, xl);
            hi3 = _mm512_dpwssd_epi32(hi3, w3, xh);
        }
        I vals[4];
        Wide wv0 = shift((Wide)reduce_pair(lo0, hi0)*m->scale[i+0], 40); CHECK(wv0); vals[0] = (I)wv0;
        Wide wv1 = shift((Wide)reduce_pair(lo1, hi1)*m->scale[i+1], 40); CHECK(wv1); vals[1] = (I)wv1;
        Wide wv2 = shift((Wide)reduce_pair(lo2, hi2)*m->scale[i+2], 40); CHECK(wv2); vals[2] = (I)wv2;
        Wide wv3 = shift((Wide)reduce_pair(lo3, hi3)*m->scale[i+3], 40); CHECK(wv3); vals[3] = (I)wv3;
        for (int k=0; k<4; k++) {
            if (!has_best || vals[k] > best_v) { best_v = vals[k]; best_i = i+k; has_best = 1; }
        }
    }
    for (; i < end; i++) {
        const int8_t *row = m->data + (size_t)i*width;
        __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
        for (int j=0; j<width; j+=32) {
            __m512i w = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(row+j)));
            lo = _mm512_dpwssd_epi32(lo, w, _mm512_load_si512(low+j));
            hi = _mm512_dpwssd_epi32(hi, w, _mm512_load_si512(high+j));
        }
        Wide wv = shift((Wide)reduce_pair(lo, hi)*m->scale[i], 40); CHECK(wv);
        I v = (I)wv;
        if (!has_best || v > best_v) { best_v = v; best_i = i; has_best = 1; }
    }
    *best_idx_out = best_i;
    *best_val_out = best_v;
    return 1;
}

__attribute__((target("avx512f,avx512bw")))
static int project_vector_bw(const Matrix *m, const SplitVec *sv, I *out, int start, int count) {
    const int width = m->width;
    const int16_t *low = sv->low;
    const int16_t *high = sv->high;
    int i = start;
    int end = start + count;
    for (; i + 3 < end; i += 4) {
        const int8_t *r0 = m->data + (size_t)(i+0)*width;
        const int8_t *r1 = m->data + (size_t)(i+1)*width;
        const int8_t *r2 = m->data + (size_t)(i+2)*width;
        const int8_t *r3 = m->data + (size_t)(i+3)*width;
        __m512i lo0 = _mm512_setzero_si512(), hi0 = _mm512_setzero_si512();
        __m512i lo1 = _mm512_setzero_si512(), hi1 = _mm512_setzero_si512();
        __m512i lo2 = _mm512_setzero_si512(), hi2 = _mm512_setzero_si512();
        __m512i lo3 = _mm512_setzero_si512(), hi3 = _mm512_setzero_si512();
        for (int j=0; j<width; j+=32) {
            __m512i xl = _mm512_load_si512(low+j);
            __m512i xh = _mm512_load_si512(high+j);
            __m512i w0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r0+j)));
            __m512i w1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r1+j)));
            __m512i w2 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r2+j)));
            __m512i w3 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r3+j)));
            lo0 = _mm512_add_epi32(lo0, _mm512_madd_epi16(w0, xl));
            hi0 = _mm512_add_epi32(hi0, _mm512_madd_epi16(w0, xh));
            lo1 = _mm512_add_epi32(lo1, _mm512_madd_epi16(w1, xl));
            hi1 = _mm512_add_epi32(hi1, _mm512_madd_epi16(w1, xh));
            lo2 = _mm512_add_epi32(lo2, _mm512_madd_epi16(w2, xl));
            hi2 = _mm512_add_epi32(hi2, _mm512_madd_epi16(w2, xh));
            lo3 = _mm512_add_epi32(lo3, _mm512_madd_epi16(w3, xl));
            hi3 = _mm512_add_epi32(hi3, _mm512_madd_epi16(w3, xh));
        }
        Wide v0 = shift((Wide)reduce_pair(lo0, hi0)*m->scale[i+0], 40); CHECK(v0); out[i+0] = (I)v0;
        Wide v1 = shift((Wide)reduce_pair(lo1, hi1)*m->scale[i+1], 40); CHECK(v1); out[i+1] = (I)v1;
        Wide v2 = shift((Wide)reduce_pair(lo2, hi2)*m->scale[i+2], 40); CHECK(v2); out[i+2] = (I)v2;
        Wide v3 = shift((Wide)reduce_pair(lo3, hi3)*m->scale[i+3], 40); CHECK(v3); out[i+3] = (I)v3;
    }
    for (; i < end; i++) {
        const int8_t *row = m->data + (size_t)i*width;
        __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
        for (int j=0; j<width; j+=32) {
            __m512i w = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(row+j)));
            lo = _mm512_add_epi32(lo, _mm512_madd_epi16(w, _mm512_load_si512(low+j)));
            hi = _mm512_add_epi32(hi, _mm512_madd_epi16(w, _mm512_load_si512(high+j)));
        }
        Wide value = shift((Wide)reduce_pair(lo, hi)*m->scale[i], 40);
        CHECK(value);
        out[i] = (I)value;
    }
    return 1;
}

__attribute__((target("avx512f,avx512bw")))
static int argmax_vector_bw(const Matrix *m, const SplitVec *sv, int start, int count,
                            int *best_idx_out, I *best_val_out) {
    const int width = m->width;
    const int16_t *low = sv->low;
    const int16_t *high = sv->high;
    int i = start, end = start + count, best_i = start, has_best = 0;
    I best_v = -BOUND;
    for (; i + 3 < end; i += 4) {
        const int8_t *r0 = m->data + (size_t)(i+0)*width;
        const int8_t *r1 = m->data + (size_t)(i+1)*width;
        const int8_t *r2 = m->data + (size_t)(i+2)*width;
        const int8_t *r3 = m->data + (size_t)(i+3)*width;
        __m512i lo0 = _mm512_setzero_si512(), hi0 = _mm512_setzero_si512();
        __m512i lo1 = _mm512_setzero_si512(), hi1 = _mm512_setzero_si512();
        __m512i lo2 = _mm512_setzero_si512(), hi2 = _mm512_setzero_si512();
        __m512i lo3 = _mm512_setzero_si512(), hi3 = _mm512_setzero_si512();
        for (int j=0; j<width; j+=32) {
            __m512i xl = _mm512_load_si512(low+j);
            __m512i xh = _mm512_load_si512(high+j);
            __m512i w0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r0+j)));
            __m512i w1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r1+j)));
            __m512i w2 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r2+j)));
            __m512i w3 = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(r3+j)));
            lo0 = _mm512_add_epi32(lo0, _mm512_madd_epi16(w0, xl));
            hi0 = _mm512_add_epi32(hi0, _mm512_madd_epi16(w0, xh));
            lo1 = _mm512_add_epi32(lo1, _mm512_madd_epi16(w1, xl));
            hi1 = _mm512_add_epi32(hi1, _mm512_madd_epi16(w1, xh));
            lo2 = _mm512_add_epi32(lo2, _mm512_madd_epi16(w2, xl));
            hi2 = _mm512_add_epi32(hi2, _mm512_madd_epi16(w2, xh));
            lo3 = _mm512_add_epi32(lo3, _mm512_madd_epi16(w3, xl));
            hi3 = _mm512_add_epi32(hi3, _mm512_madd_epi16(w3, xh));
        }
        I vals[4];
        Wide wv0 = shift((Wide)reduce_pair(lo0, hi0)*m->scale[i+0], 40); CHECK(wv0); vals[0] = (I)wv0;
        Wide wv1 = shift((Wide)reduce_pair(lo1, hi1)*m->scale[i+1], 40); CHECK(wv1); vals[1] = (I)wv1;
        Wide wv2 = shift((Wide)reduce_pair(lo2, hi2)*m->scale[i+2], 40); CHECK(wv2); vals[2] = (I)wv2;
        Wide wv3 = shift((Wide)reduce_pair(lo3, hi3)*m->scale[i+3], 40); CHECK(wv3); vals[3] = (I)wv3;
        for (int k=0; k<4; k++) {
            if (!has_best || vals[k] > best_v) { best_v = vals[k]; best_i = i+k; has_best = 1; }
        }
    }
    for (; i < end; i++) {
        const int8_t *row = m->data + (size_t)i*width;
        __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
        for (int j=0; j<width; j+=32) {
            __m512i w = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i *)(row+j)));
            lo = _mm512_add_epi32(lo, _mm512_madd_epi16(w, _mm512_load_si512(low+j)));
            hi = _mm512_add_epi32(hi, _mm512_madd_epi16(w, _mm512_load_si512(high+j)));
        }
        Wide wv = shift((Wide)reduce_pair(lo, hi)*m->scale[i], 40); CHECK(wv);
        I v = (I)wv;
        if (!has_best || v > best_v) { best_v = v; best_i = i; has_best = 1; }
    }
    *best_idx_out = best_i;
    *best_val_out = best_v;
    return 1;
}
#endif

static int project_scalar_range(const Matrix *m, const I *x, I *out, int start, int count) {
    for (int j=0; j<m->width; j++) CHECK(x[j]);
    for (int i=start; i<start+count; i++) {
        const int8_t *row = m->data + (size_t)i*m->width;
        I dot = 0;
        for (int j=0; j<m->width; j++) dot += row[j]*x[j];
        Wide value = shift((Wide)dot*m->scale[i], 40);
        CHECK(value);
        out[i] = (I)value;
    }
    return 1;
}

int project(const Matrix *m, const I *x, I *out) {
#ifdef SAI_X86
    SplitVec sv;
    if (split_activation(x, m->width, &sv)) {
        if (detect_isa() == 2) return project_vector_vnni(m, &sv, out, 0, m->height);
        return project_vector_bw(m, &sv, out, 0, m->height);
    }
#endif
    return project_scalar_range(m, x, out, 0, m->height);
}

/* Work-stealing hybrid-spin thread pool (immune to OS thread preemption). */
enum { IDLE=0, READY=1, BUSY=2, STOP=3, MAX_HELPERS=15 };
typedef int (*Kernel)(const void *, const I *, I *, int, int, int);

typedef struct {
    _Alignas(64) atomic_int state;
    Kernel kernel;
    const void *context;
    const I *input;
    I *output;
    int start, count, slot;
    int ok;
} Job;

typedef struct {
    int helpers;
    Job jobs[MAX_HELPERS];
} Team;

size_t team_bytes(void) { return sizeof(Team); }

int init_team(Team *team, int helpers) {
    if (helpers<1 || helpers>MAX_HELPERS) return 0;
    team->helpers = helpers;
    for (int i=0; i<helpers; i++) {
        atomic_init(&team->jobs[i].state, IDLE);
        team->jobs[i].ok = 1;
    }
    return 1;
}

void stop_team(Team *team) {
    for (int i=0; i<team->helpers; i++)
        atomic_store_explicit(&team->jobs[i].state, STOP, memory_order_release);
}

static inline void pause_worker(void) {
#ifdef SAI_X86
    _mm_pause();
#endif
}

static inline void yield_worker(void) {
#if defined(_WIN32)
    Sleep(1);
#else
    struct timespec ts = {0, 1000000};
    nanosleep(&ts, NULL);
#endif
}

static inline void claim_job(Job *job) {
    int expected = READY;
    if (atomic_compare_exchange_strong(&job->state, &expected, BUSY)) {
        job->ok = job->kernel(job->context, job->input, job->output, job->start, job->count, job->slot);
        atomic_store_explicit(&job->state, IDLE, memory_order_release);
    }
}

void work(Team *team, int index) {
    Job *job = &team->jobs[index];
    int idle_spins = 0;
    for (;;) {
        int state = atomic_load_explicit(&job->state, memory_order_acquire);
        if (state == STOP) return;
        if (state == READY) {
            idle_spins = 0;
            claim_job(job);
        } else {
            if (idle_spins < 200000) {
                pause_worker();
                idle_spins++;
            } else {
                yield_worker();
            }
        }
    }
}

static int dispatch(Team *team, Kernel kernel, const void *context,
                    const I *x, I *out, int count) {
    if (!team || count <= 1) return kernel(context, x, out, 0, count, 0);
    int workers = team->helpers + 1;
    if (workers > count) workers = count;
    int active_helpers = workers - 1;

    for (int i=0; i<active_helpers; i++) {
        Job *job = &team->jobs[i];
        job->kernel = kernel;
        job->context = context;
        job->start = i * count / workers;
        job->count = (i + 1) * count / workers - job->start;
        job->slot = i;
        job->input = x;
        job->output = out;
        atomic_store_explicit(&job->state, READY, memory_order_release);
    }
    int start = active_helpers * count / workers;
    int ok = kernel(context, x, out, start, count - start, active_helpers);

    for (int i=0; i<active_helpers; i++) {
        Job *job = &team->jobs[i];
        if (atomic_load_explicit(&job->state, memory_order_acquire) == READY) claim_job(job);
        while (atomic_load_explicit(&job->state, memory_order_acquire) != IDLE) pause_worker();
        ok &= job->ok;
    }
    return ok;
}

typedef struct {
    const Matrix *m;
    const SplitVec *sv;
} ProjCtx;

static int project_rows_fast(const void *context, const I *x, I *out, int start, int count, int slot) {
    (void)slot;
    const ProjCtx *pc = context;
#ifdef SAI_X86
    if (pc->sv && pc->sv->valid) {
        if (detect_isa() == 2) return project_vector_vnni(pc->m, pc->sv, out, start, count);
        return project_vector_bw(pc->m, pc->sv, out, start, count);
    }
#endif
    return project_scalar_range(pc->m, x, out, start, count);
}

static int parallel_project(Team *team, const Matrix *m, const I *x, const SplitVec *sv, I *out) {
    ProjCtx pc = {m, sv};
    return dispatch(team, project_rows_fast, &pc, x, out, m->height);
}

typedef struct {
    const Matrix *m;
    const SplitVec *sv;
    int best_idx[MAX_HELPERS + 1];
    I best_val[MAX_HELPERS + 1];
} ArgmaxCtx;

static int argmax_worker(const void *context, const I *x, I *out, int start, int count, int slot) {
    ArgmaxCtx *ac = (ArgmaxCtx *)context;
    (void)out;
#ifdef SAI_X86
    if (ac->sv && ac->sv->valid) {
        if (detect_isa() == 2)
            return argmax_vector_vnni(ac->m, ac->sv, start, count, &ac->best_idx[slot], &ac->best_val[slot]);
        return argmax_vector_bw(ac->m, ac->sv, start, count, &ac->best_idx[slot], &ac->best_val[slot]);
    }
#endif
    for (int j=0; j<ac->m->width; j++) CHECK(x[j]);
    int bi = start;
    I bv = -BOUND;
    for (int i=start; i<start+count; i++) {
        const int8_t *row = ac->m->data + (size_t)i*ac->m->width;
        I dot = 0;
        for (int j=0; j<ac->m->width; j++) dot += row[j]*x[j];
        Wide val = shift((Wide)dot*ac->m->scale[i], 40);
        CHECK(val);
        if (i == start || (I)val > bv) { bv = (I)val; bi = i; }
    }
    ac->best_idx[slot] = bi;
    ac->best_val[slot] = bv;
    return 1;
}

int best_token(const Matrix *m, const I *x, I *scores, Team *team) {
    (void)scores;
    SplitVec sv = {0};
#ifdef SAI_X86
    split_activation(x, m->width, &sv);
#endif
    ArgmaxCtx ac;
    ac.m = m;
    ac.sv = &sv;
    int workers = team ? (team->helpers + 1) : 1;
    for (int i=0; i<workers; i++) { ac.best_idx[i] = -1; ac.best_val[i] = -BOUND; }
    if (!dispatch(team, argmax_worker, &ac, x, NULL, m->height)) return -1;
    int best = -1;
    I best_v = -BOUND;
    for (int i=0; i<workers; i++) {
        if (ac.best_idx[i] < 0) continue;
        if (best < 0 || ac.best_val[i] > best_v ||
            (ac.best_val[i] == best_v && ac.best_idx[i] < best)) {
            best = ac.best_idx[i];
            best_v = ac.best_val[i];
        }
    }
    return best;
}

int embed(const Matrix *m, int token, I *out) {
    if (token<0 || token>=m->height) return 0;
    const int8_t *row = m->data + (size_t)token*D;
    I sc = m->scale[token];
    for (int j=0; j<D; j++)
        out[j] = (I)shift((Wide)row[j]*sc, 20);
    return 1;
}

static inline I decay(Wide x) {
    if (x <= -28*ONE) return 0;
    I value = UNIT + (I)x*4;
    for (int i=0; i<18; i++) value = (I)(((Wide)value*value)>>40);
    return value;
}

static void rotate(I *x, int size, const I *angles) {
    for (int start=0; start<size; start+=H) {
        for (int i=0; i<H/2; i++) {
            I a=x[start+i], b=x[start+i+32];
            Wide c=angles[2*i], s=angles[2*i+1];
            x[start+i] = (I)shift(a*c-b*s, 30);
            x[start+i+32] = (I)shift(a*s+b*c, 30);
        }
    }
}

typedef struct { const I *cache; int pos; } Attention;

static int attention(const void *context, const I *query, I *mixed, int start, int count, int slot) {
    (void)slot;
    const Attention *att=context;
    const I *cache=att->cache;
    int pos=att->pos;
    Wide scores[MAX_POS];
    for (int head=start; head<start+count; head++) {
        const I *q=query+head*H;
        const I *base=cache+(head/3)*H;
        Wide peak=0;
        for (int t=0; t<=pos; t++) {
            const I *key=base+t*2*KV;
            Wide dot=0;
            for (int j=0; j<H; j++) dot += (Wide)q[j]*key[j];
            scores[t]=shift(dot, 23);
            if (!t || scores[t]>peak) peak=scores[t];
        }
        Wide sums[H]={0};
        I total=0;
        for (int t=0; t<=pos; t++) {
            const I *value=base+t*2*KV+KV;
            I prob=decay(scores[t]-peak);
            total += prob;
            for (int j=0; j<H; j++) sums[j] += (Wide)prob*value[j];
        }
        for (int j=0; j<H; j++) mixed[head*H+j]=(I)floor_div(sums[j], total);
    }
    return 1;
}

typedef struct { const Layer *layer; const SplitVec *sv; I *key; } Projections;

static int project_qkv(const void *context, const I *h, I *q, int start, int count, int slot) {
    const Projections *p=context;
    const Layer *layer=p->layer;
    int first=start/3, rows=(start+count)/3-first;
    ProjCtx pq = {&layer->q, p->sv};
    ProjCtx pk = {&layer->k, p->sv};
    ProjCtx pv = {&layer->v, p->sv};
    return project_rows_fast(&pq, h, q, start, count, slot) &&
           project_rows_fast(&pk, h, p->key, first, rows, slot) &&
           project_rows_fast(&pv, h, p->key+KV, first, rows, slot);
}

typedef struct { const Layer *layer; const SplitVec *sv; } GateCtx;

static int gated_projection(const void *context, const I *h, I *gate, int start, int count, int slot) {
    const GateCtx *gc=context;
    const Layer *layer=gc->layer;
    I up[FF];
    ProjCtx pg = {&layer->gate, gc->sv};
    ProjCtx pu = {&layer->up, gc->sv};
    if (!project_rows_fast(&pg, h, gate, start, count, slot) ||
        !project_rows_fast(&pu, h, up, start, count, slot)) return 0;
    for (int i=start; i<start+count; i++) {
        I a=gate[i], e=decay(a>0 ? -a : a);
        Wide silu=floor_div((Wide)a*(a>=0 ? UNIT : e), UNIT+e);
        Wide product=shift(silu*up[i],20);
        CHECK(product);
        gate[i]=(I)product;
    }
    return 1;
}

int forward(const Layer *layer, I *x, I *cache, int pos, const I *angles, Team *team) {
    if (pos<0 || pos>=MAX_POS) return 0;
    I h[D], q[D], mixed[D], gate[FF];
    I *key=cache+pos*2*KV;
    SplitVec sv = {0};
    if (!normalize(x,layer->before,h)) return 0;
#ifdef SAI_X86
    split_activation(h, D, &sv);
#endif
    Projections projections={layer, &sv, key};
    if (!dispatch(team,project_qkv,&projections,h,q,D)) return 0;
    rotate(q,D,angles);
    rotate(key,KV,angles);
    Attention att={cache,pos};
    dispatch(team,attention,&att,q,mixed,9);
#ifdef SAI_X86
    split_activation(mixed, D, &sv);
#endif
    if (!parallel_project(team,&layer->o,mixed,&sv,h)) return 0;
    for (int i=0; i<D; i++) x[i]+=h[i];
    if (!normalize(x,layer->after,h)) return 0;
#ifdef SAI_X86
    split_activation(h, D, &sv);
#endif
    GateCtx gc = {layer, &sv};
    if (!dispatch(team,gated_projection,&gc,h,gate,FF)) return 0;
#ifdef SAI_X86
    split_activation(gate, FF, &sv);
#endif
    if (!parallel_project(team,&layer->down,gate,&sv,h)) return 0;
    for (int i=0; i<D; i++) x[i]+=h[i];
    return 1;
}

int step_all(const Matrix *embeddings, const Layer *layers, int n_layers,
             const I *final_norm, I **caches, int token, int pos,
             const I *angles, I *hidden_out, Team *team) {
    I x[D];
    if (!embed(embeddings, token, x)) return 0;
    for (int i=0; i<n_layers; i++) {
        if (!forward(&layers[i], x, caches[i], pos, angles, team)) return -(i+1);
    }
    if (!normalize(x, final_norm, hidden_out)) return -100;
    return 1;
}

int step_and_best(const Matrix *embeddings, const Layer *layers, int n_layers,
                  const I *final_norm, const Matrix *output, I **caches,
                  int token, int pos, const I *angles, I *hidden_out,
                  I *scores, Team *team) {
    int rc = step_all(embeddings, layers, n_layers, final_norm, caches, token, pos, angles, hidden_out, team);
    if (rc <= 0) return -1;
    return best_token(output, hidden_out, scores, team);
}
