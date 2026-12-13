/* Fixed-point inference. Only standard C library headers.
   GCC/Clang's 128-bit integer type keeps products exact. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <stdatomic.h>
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
    const __m512i bias = _mm512_set1_epi64(32768);
    const __m512i limit = _mm512_set1_epi64(2147450879LL);
    const __m512i lower = _mm512_set1_epi64(-2147483648LL);
    for (int j=0; j<m->width; j+=8) {
        __m512i values = _mm512_loadu_si512(x+j);
        __m512i biased = _mm512_add_epi64(values, bias);
        if (_mm512_cmplt_epi64_mask(values,lower) || _mm512_cmpgt_epi64_mask(values,limit))
            return project_scalar(m,x,out);
        _mm512_mask_cvtepi64_storeu_epi16(low+j,0xff,values);
        _mm512_mask_cvtepi64_storeu_epi16(high+j,0xff,_mm512_srai_epi64(biased,16));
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

/* Python owns the threads. A worker can claim one disjoint slice at a time.
   The caller also claims unattended slices, so late workers never block startup. */
enum { IDLE, READY, BUSY, STOP, MAX_HELPERS=7 };
typedef int (*Kernel)(const void *, const I *, I *, int, int);
typedef struct {
    atomic_int state;
    Kernel kernel;
    const void *context;
    const I *input;
    I *output;
    int start, count;
    int ok;
} Job;

typedef struct {
    int helpers;
    Job jobs[MAX_HELPERS];
} Team;

size_t team_bytes(void) { return sizeof(Team); }

int init_team(Team *team, int helpers) {
    if (helpers<1 || helpers>MAX_HELPERS) return 0;
    team->helpers=helpers;
    for (int i=0; i<helpers; i++) atomic_init(&team->jobs[i].state, IDLE);
    return 1;
}

void stop_team(Team *team) {
    for (int i=0; i<team->helpers; i++) atomic_store(&team->jobs[i].state, STOP);
}

static void pause_worker(void) {
#ifdef SAI_X86
    _mm_pause();
#endif
}

static void claim_job(Job *job) {
    int expected=READY;
    if (atomic_compare_exchange_strong(&job->state, &expected, BUSY)) {
        job->ok=job->kernel(job->context,job->input,job->output,job->start,job->count);
        atomic_store(&job->state, IDLE);
    }
}

void work(Team *team, int index) {
    Job *job=&team->jobs[index];
    for (;;) {
        int state=atomic_load(&job->state);
        if (state==STOP) return;
        if (state==READY) claim_job(job);
        else pause_worker();
    }
}

static int dispatch(Team *team, Kernel kernel, const void *context,
                    const I *x, I *out, int count) {
    if (!team) return kernel(context,x,out,0,count);
    int workers=team->helpers+1;
    for (int i=0; i<team->helpers; i++) {
        Job *job=&team->jobs[i];
        job->kernel=kernel;
        job->context=context;
        job->start=i*count/workers;
        job->count=(i+1)*count/workers-job->start;
        job->input=x;
        job->output=out;
        atomic_store(&job->state,READY);
    }
    int start=team->helpers*count/workers;
    int ok=kernel(context,x,out,start,count-start);
    for (int i=0; i<team->helpers; i++) {
        Job *job=&team->jobs[i];
        if (atomic_load(&job->state)==READY) claim_job(job);
        while (atomic_load(&job->state)!=IDLE) pause_worker();
        ok &= job->ok;
    }
    return ok;
}

static int project_rows(const void *context, const I *x, I *out, int start, int count) {
    const Matrix *m=context;
    Matrix slice={m->scale+start,m->data+start*m->width,count,m->width};
    return project(&slice,x,out+start);
}

static int parallel_project(Team *team, const Matrix *m, const I *x, I *out) {
    return dispatch(team,project_rows,m,x,out,m->height);
}

int best_token(const Matrix *m, const I *x, I *scores, Team *team) {
    if (!parallel_project(team,m,x,scores)) return -1;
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

typedef struct { const I *cache; int pos; } Attention;

static int attention(const void *context, const I *query, I *mixed, int start, int count) {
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

typedef struct { const Layer *layer; I *key; } Projections;

static int project_qkv(const void *context, const I *h, I *q, int start, int count) {
    const Projections *p=context;
    const Layer *layer=p->layer;
    int first=start/3, rows=(start+count)/3-first;
    return project_rows(&layer->q,h,q,start,count) &&
           project_rows(&layer->k,h,p->key,first,rows) &&
           project_rows(&layer->v,h,p->key+KV,first,rows);
}

static int gated_projection(const void *context, const I *h, I *gate, int start, int count) {
    const Layer *layer=context;
    I up[FF];
    if (!project_rows(&layer->gate,h,gate,start,count) ||
        !project_rows(&layer->up,h,up,start,count)) return 0;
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
    Projections projections={layer,key};
    if (!normalize(x,layer->before,h) ||
        !dispatch(team,project_qkv,&projections,h,q,D)) return 0;
    rotate(q,D,angles);
    rotate(key,KV,angles);
    Attention att={cache,pos};
    dispatch(team,attention,&att,q,mixed,9);
    if (!parallel_project(team,&layer->o,mixed,h)) return 0;
    for (int i=0; i<D; i++) x[i]+=h[i];
    if (!normalize(x,layer->after,h) ||
        !dispatch(team,gated_projection,layer,h,gate,FF)) return 0;
    if (!parallel_project(team,&layer->down,gate,h)) return 0;
    for (int i=0; i<D; i++) x[i]+=h[i];
    return 1;
}
