/* Fixed-point inference. Only standard C library headers.
   GCC/Clang's 128-bit integer type keeps products exact. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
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

/* Parse the data-only Python tuple format without executing any source.
   Python passes an open file's bytes so Unicode paths work on Windows too. */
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
            int8_t *out = m->data + row * m->width;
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

/* C division truncates toward zero. Python // rounds down. */
static Wide floor_div(Wide a, Wide b) {
    return a < 0 ? -1 - ((-1-a)/b) : a/b;
}

static Wide shift(Wide a, int n) {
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
    for (int i=0; i<D; i++) {
        Wide v = floor_div((Wide)x[i]*gain[i], rms*1024);
        CHECK(v);
        out[i] = (I)v;
    }
    return 1;
}

static int project_scalar(const Matrix *m, const I *x, I *out) {
    /* 1536 * 128 * 2^44 fits in int64_t. */
    for (int j=0; j<m->width; j++) CHECK(x[j]);
    for (int i=0; i<m->height; i++) {
        const int8_t *row = m->data + i*m->width;
        I dot = 0;
        for (int j=0; j<m->width; j++) dot += row[j]*x[j];
        Wide value = shift((Wide)dot*m->scale[i], 40);
        CHECK(value);
        out[i] = (I)value;
    }
    return 1;
}

#ifdef SAI_X86
/* x = low + 65536 * high exactly. Each 32-bit lane sums at most
   96 products of magnitude <= 128 * 32768, then widens for reduction. */
__attribute__((target("avx512f,avx512bw")))
static int project_vector(const Matrix *m, const I *x, I *out) {
    int16_t low[FF], high[FF];
    for (int j=0; j<m->width; j++) {
        if (x[j] < -2147483648LL || x[j] > 2147450879LL)
            return project_scalar(m, x, out);
        I upper = shift(x[j] + 32768, 16);
        low[j] = (int16_t)(x[j] - upper * 65536);
        high[j] = (int16_t)upper;
    }
    for (int i=0; i<m->height; i++) {
        const int8_t *row = m->data + i*m->width;
        __m512i lo = _mm512_setzero_si512(), hi = _mm512_setzero_si512();
        for (int j=0; j<m->width; j+=32) {
            __m256i bytes = _mm256_loadu_si256((const __m256i *)(row+j));
            __m512i w = _mm512_cvtepi8_epi16(bytes);
            lo = _mm512_add_epi32(lo, _mm512_madd_epi16(w, _mm512_loadu_si512(low+j)));
            hi = _mm512_add_epi32(hi, _mm512_madd_epi16(w, _mm512_loadu_si512(high+j)));
        }
        __m512i a = _mm512_add_epi64(
            _mm512_cvtepi32_epi64(_mm512_castsi512_si256(lo)),
            _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(lo, 1)));
        __m512i b = _mm512_add_epi64(
            _mm512_cvtepi32_epi64(_mm512_castsi512_si256(hi)),
            _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(hi, 1)));
        I dot = _mm512_reduce_add_epi64(_mm512_add_epi64(a, _mm512_slli_epi64(b,16)));
        Wide value = shift((Wide)dot*m->scale[i], 40);
        CHECK(value);
        out[i] = (I)value;
    }
    return 1;
}
#endif

int project(const Matrix *m, const I *x, I *out) {
#ifdef SAI_X86
    if (m->width <= FF && m->width % 32 == 0 &&
        __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw"))
        return project_vector(m, x, out);
#endif
    return project_scalar(m, x, out);
}

int best_token(const Matrix *m, const I *x, I *scores) {
    if (!project(m, x, scores)) return -1;
    int best = 0;
    for (int i=1; i<m->height; i++)
        if (scores[i] > scores[best]) best = i;
    return best;
}

int embed(const Matrix *m, int token, I *out) {
    if (token<0 || token>=m->height) return 0;
    for (int j=0; j<D; j++)
        out[j] = (I)shift((Wide)m->data[token*D+j]*m->scale[token], 20);
    return 1;
}

static I decay(Wide x) {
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

static void attention(const I *query, const I *cache, int pos, I *mixed) {
    Wide scores[MAX_POS];
    for (int head=0; head<9; head++) {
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
}

int forward(const Layer *layer, I *x, I *cache, int pos, const I *angles) {
    if (pos<0 || pos>=MAX_POS) return 0;
    I h[D], q[D], mixed[D], gate[FF], up[FF];
    I *key=cache+pos*2*KV;
    if (!normalize(x,layer->before,h) || !project(&layer->q,h,q) ||
        !project(&layer->k,h,key) || !project(&layer->v,h,key+KV)) return 0;
    rotate(q,D,angles);
    rotate(key,KV,angles);
    attention(q,cache,pos,mixed);
    if (!project(&layer->o,mixed,h)) return 0;
    for (int i=0; i<D; i++) x[i]+=h[i];
    if (!normalize(x,layer->after,h) || !project(&layer->gate,h,gate) ||
        !project(&layer->up,h,up)) return 0;
    for (int i=0; i<FF; i++) {
        I a=gate[i], e=decay(a>0 ? -a : a);
        Wide silu=floor_div((Wide)a*(a>=0 ? UNIT : e), UNIT+e);
        Wide product=shift(silu*up[i],20);
        CHECK(product);
        gate[i]=(I)product;
    }
    if (!project(&layer->down,gate,h)) return 0;
    for (int i=0; i<D; i++) x[i]+=h[i];
    return 1;
}
