/*
 * mimi_ort.c - Mimi codec on top of the ONNX Runtime C API.
 *
 * Expects the streaming ONNX export of kyutai/mimi published as
 * BMekiker/mimi-onnx-streaming (encoder_model.onnx / decoder_model.onnx),
 * which exposes the SEANet convolution states and the transformer KV cache
 * as explicit graph inputs/outputs ("past_*" -> "present_*").
 *
 * The export lets the KV cache grow forever and stores keys already
 * rotated (RoPE) at their absolute position. Reference Mimi uses a sliding
 * attention window of 250 tokens (10 s), so this wrapper keeps *unrotated*
 * keys, trims the cache to MIMI_CONTEXT tokens and re-applies RoPE for
 * positions 0..len-1 before every run. Relative positions are preserved,
 * so the result is exact sliding-window attention, and cost and memory stay
 * bounded on arbitrarily long streams.
 */
#include "mimi.h"

#if defined(__has_include) && !__has_include(<onnxruntime_c_api.h>)
#include <onnxruntime/onnxruntime_c_api.h> /* iOS CocoaPod "onnxruntime-c" */
#else
#include <onnxruntime_c_api.h>
#endif

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef MIMI_CONTEXT
#define MIMI_CONTEXT 250        /* transformer attention window, in tokens */
#endif
#ifndef MIMI_ROPE_THETA
#define MIMI_ROPE_THETA 10000.0
#endif
#ifndef MAX_RUN_FRAMES
#define MAX_RUN_FRAMES 8        /* max frames per inference call */
#endif
#define MAX_RUN_TOKENS 32       /* transformer tokens per call (2 per frame for Mimi) */

/* ------------------------------------------------------------------ errors */

#if defined(_MSC_VER)
#define MIMI_TLS __declspec(thread)
#else
#define MIMI_TLS _Thread_local
#endif

static MIMI_TLS char g_err[512];

static void set_err(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof g_err, fmt, ap);
    va_end(ap);
}

const char *mimi_last_error(void) { return g_err; }

static const OrtApi *ort;

/* Returns 1 (and records the message) if `st` is an error. */
static int ort_failed(OrtStatus *st, const char *what)
{
    if (!st) return 0;
    set_err("%s: %s", what, ort->GetErrorMessage(st));
    ort->ReleaseStatus(st);
    return 1;
}

/* For calls whose failure is harmless (frees, tuning options). */
static void drop(OrtStatus *st)
{
    if (st) ort->ReleaseStatus(st);
}

static char *xstrdup(const char *s)
{
    size_t n = strlen(s) + 1;
    char *d = malloc(n);
    if (d) memcpy(d, s, n);
    return d;
}

/* ------------------------------------------------------------- one model */

typedef struct {
    int64_t ch, t;              /* state tensor is [1, ch, t] */
    float *buf;
} ConvState;

typedef struct {
    OrtSession *sess;
    int n_conv, n_kv;           /* n_kv = 2 * layers */
    ConvState *conv;
    int64_t heads, head_dim;
    int len;                    /* tokens currently in the KV cache */
    int tokens_per_frame;       /* learnt on first run (2 for Mimi) */
    int cap;                    /* MIMI_CONTEXT + MAX_RUN_TOKENS */
    float **raw;                /* per KV tensor: [heads][cap][head_dim]; keys unrotated */
    float **scratch;            /* per KV tensor: contiguous [heads][len][head_dim] */
    int *is_key;
    float *rope_cos, *rope_sin; /* [cap][head_dim / 2] */
    int64_t codebooks;
    size_t n_io;                /* inputs == outputs == 1 + n_conv + n_kv */
    char **in_names, **out_names;
    OrtValue **in_vals;
} Model;

struct MimiContext {
    OrtEnv *env;
    OrtMemoryInfo *mem;
    Model *enc, *dec;
    int codebooks;
    float pending[MIMI_FRAME_SIZE];
    size_t n_pending;
    float run_buf[MAX_RUN_FRAMES * MIMI_FRAME_SIZE];
    int64_t dec_codes[MAX_RUN_FRAMES * 32];
};

static void model_free(Model *m)
{
    if (!m) return;
    if (m->sess) ort->ReleaseSession(m->sess);
    for (int i = 0; i < m->n_conv; i++) free(m->conv[i].buf);
    for (int i = 0; i < m->n_kv; i++) {
        if (m->raw) free(m->raw[i]);
        if (m->scratch) free(m->scratch[i]);
    }
    for (size_t i = 0; i < m->n_io; i++) {
        if (m->in_names) free(m->in_names[i]);
        if (m->out_names) free(m->out_names[i]);
    }
    free(m->conv); free(m->raw); free(m->scratch); free(m->is_key);
    free(m->rope_cos); free(m->rope_sin);
    free(m->in_names); free(m->out_names); free(m->in_vals);
    free(m);
}

static void model_reset(Model *m)
{
    if (!m) return;
    for (int i = 0; i < m->n_conv; i++)
        memset(m->conv[i].buf, 0, (size_t)(m->conv[i].ch * m->conv[i].t) * sizeof(float));
    m->len = 0;
}

static int input_dims(OrtSession *s, size_t i, int64_t *dims, size_t *nd)
{
    OrtTypeInfo *ti = NULL;
    const OrtTensorTypeAndShapeInfo *tsi;
    int bad = ort_failed(ort->SessionGetInputTypeInfo(s, i, &ti), "input type") ||
              ort_failed(ort->CastTypeInfoToTensorInfo(ti, &tsi), "input type") ||
              ort_failed(ort->GetDimensionsCount(tsi, nd), "input dims") ||
              *nd > 4 || ort_failed(ort->GetDimensions(tsi, dims, *nd), "input dims");
    if (ti) ort->ReleaseTypeInfo(ti);
    return bad ? -1 : 0;
}

/* Build the I/O tables of a loaded session. */
static int model_setup(Model *m, int is_encoder)
{
    OrtAllocator *al;
    size_t n_in, n_out;
    if (ort_failed(ort->GetAllocatorWithDefaultOptions(&al), "allocator") ||
        ort_failed(ort->SessionGetInputCount(m->sess, &n_in), "inputs") ||
        ort_failed(ort->SessionGetOutputCount(m->sess, &n_out), "outputs"))
        return MIMI_ERR_RUNTIME;
    if (n_in != n_out || n_in < 3) {
        set_err("unexpected model signature (%zu inputs, %zu outputs)", n_in, n_out);
        return MIMI_ERR_INVALID_ARG;
    }

    /* Slot 0: main input; 1..n_conv: conv states; then KV tensors. */
    m->n_io = n_in;
    m->in_names = calloc(n_in, sizeof(char *));
    m->out_names = calloc(n_in, sizeof(char *));
    m->in_vals = calloc(n_in, sizeof(OrtValue *));
    m->conv = calloc(n_in, sizeof(ConvState));
    m->raw = calloc(n_in, sizeof(float *));
    m->scratch = calloc(n_in, sizeof(float *));
    m->is_key = calloc(n_in, sizeof(int));
    char **names = calloc(n_in, sizeof(char *));
    int64_t (*dims)[4] = calloc(n_in, sizeof *dims);
    if (!m->in_names || !m->out_names || !m->in_vals || !m->conv || !m->raw ||
        !m->scratch || !m->is_key || !names || !dims) {
        free(names); free(dims);
        set_err("out of memory");
        return MIMI_ERR_NO_MEMORY;
    }

    int rc = MIMI_OK, n_main = 0;
    size_t conv_idx[64], kv_idx[64];
    int nc = 0, nk = 0;
    for (size_t i = 0; i < n_in && rc == MIMI_OK; i++) {
        char *nm;
        size_t nd;
        if (ort_failed(ort->SessionGetInputName(m->sess, i, al, &nm), "input name")) { rc = MIMI_ERR_RUNTIME; break; }
        names[i] = xstrdup(nm);
        drop(ort->AllocatorFree(al, nm));
        if (input_dims(m->sess, i, dims[i], &nd)) { rc = MIMI_ERR_RUNTIME; break; }
        if (!strncmp(names[i], "past_conv_", 10)) {
            if (nd != 3 || dims[i][1] <= 0 || dims[i][2] <= 0 || nc >= 64) rc = MIMI_ERR_INVALID_ARG;
            else conv_idx[nc++] = i;
        } else if (!strncmp(names[i], "past_key_", 9) || !strncmp(names[i], "past_value_", 11)) {
            if (nd != 4 || dims[i][1] <= 0 || dims[i][3] <= 0 || nk >= 64) rc = MIMI_ERR_INVALID_ARG;
            else kv_idx[nk++] = i;
        } else {
            n_main++;
            if (is_encoder) {
                if (nd != 3) rc = MIMI_ERR_INVALID_ARG;
            } else {
                if (nd != 3 || dims[i][1] <= 0) rc = MIMI_ERR_INVALID_ARG;
                else m->codebooks = dims[i][1];
            }
            m->in_names[0] = names[i];
            names[i] = NULL;
        }
        if (rc == MIMI_ERR_INVALID_ARG) set_err("unexpected shape for model input '%s'", names[i] ? names[i] : m->in_names[0]);
    }
    if (rc == MIMI_OK && (n_main != 1 || nk == 0 || nk % 2)) {
        set_err("model is not a streaming Mimi export (missing state inputs)");
        rc = MIMI_ERR_INVALID_ARG;
    }

    if (rc == MIMI_OK) {
        m->n_conv = nc;
        m->n_kv = nk;
        m->heads = dims[kv_idx[0]][1];
        m->head_dim = dims[kv_idx[0]][3];
        m->cap = MIMI_CONTEXT + MAX_RUN_TOKENS;
        size_t slot = 1;
        for (int c = 0; c < nc; c++, slot++) {
            size_t i = conv_idx[c];
            m->in_names[slot] = names[i]; names[i] = NULL;
            m->conv[c].ch = dims[i][1];
            m->conv[c].t = dims[i][2];
            m->conv[c].buf = calloc((size_t)(dims[i][1] * dims[i][2]), sizeof(float));
            if (!m->conv[c].buf) rc = MIMI_ERR_NO_MEMORY;
        }
        size_t kv_elems = (size_t)(m->heads * m->cap * m->head_dim);
        for (int k = 0; k < nk; k++, slot++) {
            size_t i = kv_idx[k];
            if (dims[i][1] != m->heads || dims[i][3] != m->head_dim) {
                set_err("inconsistent KV cache shapes");
                rc = MIMI_ERR_INVALID_ARG;
                break;
            }
            m->is_key[k] = !strncmp(names[i], "past_key_", 9);
            m->in_names[slot] = names[i]; names[i] = NULL;
            m->raw[k] = calloc(kv_elems, sizeof(float));
            m->scratch[k] = calloc(kv_elems, sizeof(float));
            if (!m->raw[k] || !m->scratch[k]) rc = MIMI_ERR_NO_MEMORY;
        }
    }

    /* Output names: "past_X" -> "present_X"; main output found by elimination. */
    if (rc == MIMI_OK) {
        for (size_t s = 1; s < n_in && rc == MIMI_OK; s++) {
            const char *suffix = m->in_names[s] + 5; /* skip "past_" */
            m->out_names[s] = malloc(strlen(suffix) + 9);
            if (!m->out_names[s]) rc = MIMI_ERR_NO_MEMORY;
            else sprintf(m->out_names[s], "present_%s", suffix);
        }
        for (size_t i = 0; i < n_out && rc == MIMI_OK; i++) {
            char *nm;
            if (ort_failed(ort->SessionGetOutputName(m->sess, i, al, &nm), "output name")) { rc = MIMI_ERR_RUNTIME; break; }
            if (strncmp(nm, "present_", 8)) {
                free(m->out_names[0]);
                m->out_names[0] = xstrdup(nm);
            }
            drop(ort->AllocatorFree(al, nm));
        }
        if (rc == MIMI_OK && !m->out_names[0]) {
            set_err("model has no main output");
            rc = MIMI_ERR_INVALID_ARG;
        }
    }

    if (rc == MIMI_OK && is_encoder) {
        OrtTypeInfo *ti = NULL;
        const OrtTensorTypeAndShapeInfo *tsi;
        int64_t od[4];
        size_t nd = 0;
        for (size_t i = 0; i < n_out; i++) {
            char *nm;
            if (ort_failed(ort->SessionGetOutputName(m->sess, i, al, &nm), "output name")) { rc = MIMI_ERR_RUNTIME; break; }
            int is_main = !strcmp(nm, m->out_names[0]);
            drop(ort->AllocatorFree(al, nm));
            if (!is_main) continue;
            if (ort_failed(ort->SessionGetOutputTypeInfo(m->sess, i, &ti), "output type") ||
                ort_failed(ort->CastTypeInfoToTensorInfo(ti, &tsi), "output type") ||
                ort_failed(ort->GetDimensionsCount(tsi, &nd), "output dims") || nd != 3 ||
                ort_failed(ort->GetDimensions(tsi, od, nd), "output dims"))
                rc = MIMI_ERR_RUNTIME;
            else
                m->codebooks = od[1];
            if (ti) ort->ReleaseTypeInfo(ti);
            break;
        }
    }
    if (rc == MIMI_OK && (m->codebooks <= 0 || m->codebooks > 32)) {
        set_err("unsupported number of codebooks (%lld)", (long long)m->codebooks);
        rc = MIMI_ERR_INVALID_ARG;
    }

    /* RoPE tables (HF "rotate_half" layout: pairs (i, i + head_dim/2)). */
    if (rc == MIMI_OK) {
        int half = (int)(m->head_dim / 2);
        m->rope_cos = malloc((size_t)m->cap * half * sizeof(float));
        m->rope_sin = malloc((size_t)m->cap * half * sizeof(float));
        if (!m->rope_cos || !m->rope_sin) rc = MIMI_ERR_NO_MEMORY;
        else
            for (int p = 0; p < m->cap; p++)
                for (int i = 0; i < half; i++) {
                    double th = p * pow(MIMI_ROPE_THETA, -2.0 * i / (double)m->head_dim);
                    m->rope_cos[p * half + i] = (float)cos(th);
                    m->rope_sin[p * half + i] = (float)sin(th);
                }
    }

    for (size_t i = 0; i < n_in; i++) free(names[i]);
    free(names);
    free(dims);
    if (rc == MIMI_ERR_NO_MEMORY) set_err("out of memory");
    return rc;
}

/* Rotate (sign = +1) or unrotate (sign = -1) one head_dim vector at position p. */
static void rope(const Model *m, const float *src, float *dst, int p, float sign)
{
    int half = (int)(m->head_dim / 2);
    const float *c = m->rope_cos + (size_t)p * half, *s = m->rope_sin + (size_t)p * half;
    for (int i = 0; i < half; i++) {
        float x = src[i], y = src[i + half], sn = sign * s[i];
        dst[i] = x * c[i] - y * sn;
        dst[i + half] = y * c[i] + x * sn;
    }
}

/*
 * Run the model once. `main_in` is the already created main input tensor
 * (ownership taken). On success *main_out holds the main output, which the
 * caller releases.
 */
/*
 * How many of `avail` frames to process in the next run. Several frames per
 * run are only used while the whole run fits in the attention window: there
 * the result is identical to one frame per run. Once the window slides, one
 * frame per run gives each frame exactly the reference context, so tokens
 * never depend on how the caller splits the stream.
 */
static int run_frames(const Model *m, size_t avail)
{
    int tpf = m->tokens_per_frame ? m->tokens_per_frame : 2;
    int fit = (MIMI_CONTEXT - m->len) / tpf;
    int n = fit < 1 ? 1 : fit > MAX_RUN_FRAMES ? MAX_RUN_FRAMES : fit;
    return avail < (size_t)n ? (int)avail : n;
}

static int model_run(MimiContext *ctx, Model *m, OrtValue *main_in, int frames, OrtValue **main_out)
{
    int rc = MIMI_OK;
    size_t n = m->n_io, hd = (size_t)m->head_dim, H = (size_t)m->heads, cap = (size_t)m->cap;
    OrtValue **outs = calloc(n, sizeof(OrtValue *));
    if (!outs) {
        ort->ReleaseValue(main_in);
        set_err("out of memory");
        return MIMI_ERR_NO_MEMORY;
    }
    memset(m->in_vals, 0, n * sizeof(OrtValue *));
    m->in_vals[0] = main_in;

    for (int c = 0; c < m->n_conv && rc == MIMI_OK; c++) {
        int64_t d[3] = {1, m->conv[c].ch, m->conv[c].t};
        size_t bytes = (size_t)(d[1] * d[2]) * sizeof(float);
        if (ort_failed(ort->CreateTensorWithDataAsOrtValue(ctx->mem, m->conv[c].buf, bytes, d, 3,
                       ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &m->in_vals[1 + c]), "conv state"))
            rc = MIMI_ERR_RUNTIME;
    }
    for (int k = 0; k < m->n_kv && rc == MIMI_OK; k++) {
        float *dst = m->scratch[k];
        for (size_t h = 0; h < H; h++)
            for (int t = 0; t < m->len; t++) {
                const float *src = m->raw[k] + (h * cap + t) * hd;
                float *o = dst + (h * m->len + t) * hd;
                if (m->is_key[k]) rope(m, src, o, t, 1.0f);
                else memcpy(o, src, hd * sizeof(float));
            }
        int64_t d[4] = {1, m->heads, m->len, m->head_dim};
        if (ort_failed(ort->CreateTensorWithDataAsOrtValue(ctx->mem, dst, H * m->len * hd * sizeof(float), d, 4,
                       ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &m->in_vals[1 + m->n_conv + k]), "kv cache"))
            rc = MIMI_ERR_RUNTIME;
    }

    if (rc == MIMI_OK &&
        ort_failed(ort->Run(m->sess, NULL, (const char *const *)m->in_names, (const OrtValue *const *)m->in_vals, n,
                            (const char *const *)m->out_names, n, outs), "inference"))
        rc = MIMI_ERR_RUNTIME;

    /* Save the new convolution states. */
    for (int c = 0; c < m->n_conv && rc == MIMI_OK; c++) {
        OrtTensorTypeAndShapeInfo *ti;
        size_t count = 0;
        float *p;
        if (ort_failed(ort->GetTensorTypeAndShape(outs[1 + c], &ti), "conv output")) { rc = MIMI_ERR_RUNTIME; break; }
        int bad = ort_failed(ort->GetTensorShapeElementCount(ti, &count), "conv output");
        ort->ReleaseTensorTypeAndShapeInfo(ti);
        if (bad) {
            rc = MIMI_ERR_RUNTIME;
        } else if (count != (size_t)(m->conv[c].ch * m->conv[c].t)) {
            set_err("conv state '%s' changed size", m->out_names[1 + c]);
            rc = MIMI_ERR_RUNTIME;
        } else if (ort_failed(ort->GetTensorMutableData(outs[1 + c], (void **)&p), "conv output")) {
            rc = MIMI_ERR_RUNTIME;
        } else {
            memcpy(m->conv[c].buf, p, count * sizeof(float));
        }
    }

    /* Append the new KV entries (unrotated), then slide the window. */
    int new_tokens = -1;
    for (int k = 0; k < m->n_kv && rc == MIMI_OK; k++) {
        OrtValue *v = outs[1 + m->n_conv + k];
        OrtTensorTypeAndShapeInfo *ti;
        int64_t d[4];
        float *p;
        if (ort_failed(ort->GetTensorTypeAndShape(v, &ti), "kv output")) { rc = MIMI_ERR_RUNTIME; break; }
        int bad = ort_failed(ort->GetDimensions(ti, d, 4), "kv output");
        ort->ReleaseTensorTypeAndShapeInfo(ti);
        if (bad) { rc = MIMI_ERR_RUNTIME; break; }
        int nt = (int)(d[2] - m->len);
        if (new_tokens < 0) new_tokens = nt;
        if (d[1] != m->heads || d[3] != m->head_dim || nt != new_tokens || nt < 0 || m->len + nt > m->cap) {
            set_err("unexpected KV cache output shape");
            rc = MIMI_ERR_RUNTIME;
            break;
        }
        if (ort_failed(ort->GetTensorMutableData(v, (void **)&p), "kv output")) { rc = MIMI_ERR_RUNTIME; break; }
        for (size_t h = 0; h < H; h++)
            for (int t = 0; t < nt; t++) {
                int pos = m->len + t;
                const float *src = p + (h * (size_t)d[2] + pos) * hd;
                float *dst = m->raw[k] + (h * cap + pos) * hd;
                if (m->is_key[k]) rope(m, src, dst, pos, -1.0f);
                else memcpy(dst, src, hd * sizeof(float));
            }
    }
    if (rc == MIMI_OK && new_tokens > 0) {
        m->len += new_tokens;
        if (!m->tokens_per_frame) m->tokens_per_frame = new_tokens / (int)frames;
        if (m->len > MIMI_CONTEXT) {
            int drop = m->len - MIMI_CONTEXT;
            for (int k = 0; k < m->n_kv; k++)
                for (size_t h = 0; h < H; h++) {
                    float *b = m->raw[k] + h * cap * hd;
                    memmove(b, b + drop * hd, (size_t)MIMI_CONTEXT * hd * sizeof(float));
                }
            m->len = MIMI_CONTEXT;
        }
    }

    for (size_t i = 0; i < n; i++)
        if (m->in_vals[i]) ort->ReleaseValue(m->in_vals[i]);
    for (size_t i = 1; i < n; i++)
        if (outs[i]) ort->ReleaseValue(outs[i]);
    if (rc == MIMI_OK) *main_out = outs[0];
    else if (outs[0]) ort->ReleaseValue(outs[0]);
    free(outs);
    return rc;
}

/* --------------------------------------------------------------- context */

static OrtSessionOptions *make_options(void)
{
    OrtSessionOptions *so = NULL;
    if (ort_failed(ort->CreateSessionOptions(&so), "session options")) return NULL;
    drop(ort->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));
#ifdef __EMSCRIPTEN__
    int threads = 1;
#else
    int threads = 0; /* ORT default: one per physical core */
    const char *env = getenv("MIMI_NUM_THREADS");
    if (env) threads = atoi(env);
#endif
    if (threads > 0) {
        drop(ort->SetIntraOpNumThreads(so, threads));
        drop(ort->SetInterOpNumThreads(so, 1));
    }
    return so;
}

static MimiContext *ctx_new(void)
{
    const OrtApiBase *base = OrtGetApiBase();
    ort = base ? base->GetApi(ORT_API_VERSION) : NULL;
    if (!ort) {
        set_err("ONNX Runtime library is older than the headers used at build time");
        return NULL;
    }
    MimiContext *ctx = calloc(1, sizeof *ctx);
    if (!ctx) {
        set_err("out of memory");
        return NULL;
    }
    if (ort_failed(ort->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "mimi", &ctx->env), "environment") ||
        ort_failed(ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &ctx->mem), "memory info")) {
        mimi_destroy(ctx);
        return NULL;
    }
    return ctx;
}

/* Load one model from a path or a buffer. Returns 0 on success. */
static int load_model(MimiContext *ctx, Model **out, int is_encoder,
                      const char *path, const void *data, size_t size)
{
    Model *m = calloc(1, sizeof *m);
    OrtSessionOptions *so = make_options();
    OrtStatus *st;
    if (!m || !so) {
        if (so) ort->ReleaseSessionOptions(so);
        free(m);
        if (!m) set_err("out of memory");
        return -1;
    }
    if (path) {
#ifdef _WIN32
        wchar_t wpath[1024];
        mbstowcs(wpath, path, 1024);
        st = ort->CreateSession(ctx->env, wpath, so, &m->sess);
#else
        st = ort->CreateSession(ctx->env, path, so, &m->sess);
#endif
    } else {
        st = ort->CreateSessionFromArray(ctx->env, data, size, so, &m->sess);
    }
    ort->ReleaseSessionOptions(so);
    if (ort_failed(st, is_encoder ? "loading encoder" : "loading decoder") || model_setup(m, is_encoder) != MIMI_OK) {
        model_free(m);
        return -1;
    }
    *out = m;
    return 0;
}

static MimiContext *ctx_finish(MimiContext *ctx)
{
    if (!ctx->enc && !ctx->dec) {
        set_err("no encoder_model.onnx or decoder_model.onnx found");
        mimi_destroy(ctx);
        return NULL;
    }
    if (ctx->enc && ctx->dec && ctx->enc->codebooks != ctx->dec->codebooks) {
        set_err("encoder (%lld) and decoder (%lld) codebook counts differ",
                (long long)ctx->enc->codebooks, (long long)ctx->dec->codebooks);
        mimi_destroy(ctx);
        return NULL;
    }
    ctx->codebooks = (int)(ctx->enc ? ctx->enc->codebooks : ctx->dec->codebooks);
    g_err[0] = 0;
    return ctx;
}

static int file_exists(const char *p)
{
    FILE *f = fopen(p, "rb");
    if (f) fclose(f);
    return f != NULL;
}

MimiContext *mimi_create(const char *model_dir)
{
    if (!model_dir) {
        set_err("model_dir is NULL");
        return NULL;
    }
    MimiContext *ctx = ctx_new();
    if (!ctx) return NULL;
    size_t n = strlen(model_dir) + 32;
    char *p = malloc(n);
    if (!p) {
        set_err("out of memory");
        mimi_destroy(ctx);
        return NULL;
    }
    snprintf(p, n, "%s/encoder_model.onnx", model_dir);
    int bad = file_exists(p) && load_model(ctx, &ctx->enc, 1, p, NULL, 0);
    if (!bad) {
        snprintf(p, n, "%s/decoder_model.onnx", model_dir);
        bad = file_exists(p) && load_model(ctx, &ctx->dec, 0, p, NULL, 0);
    }
    free(p);
    if (bad) {
        mimi_destroy(ctx);
        return NULL;
    }
    return ctx_finish(ctx);
}

MimiContext *mimi_create_from_memory(const void *encoder_model, size_t encoder_size,
                                     const void *decoder_model, size_t decoder_size)
{
    MimiContext *ctx = ctx_new();
    if (!ctx) return NULL;
    if ((encoder_model && load_model(ctx, &ctx->enc, 1, NULL, encoder_model, encoder_size)) ||
        (decoder_model && load_model(ctx, &ctx->dec, 0, NULL, decoder_model, decoder_size))) {
        mimi_destroy(ctx);
        return NULL;
    }
    return ctx_finish(ctx);
}

int mimi_num_codebooks(const MimiContext *ctx) { return ctx ? ctx->codebooks : MIMI_ERR_INVALID_ARG; }

void mimi_reset(MimiContext *ctx)
{
    if (!ctx) return;
    model_reset(ctx->enc);
    model_reset(ctx->dec);
    ctx->n_pending = 0;
}

void mimi_destroy(MimiContext *ctx)
{
    if (!ctx) return;
    model_free(ctx->enc);
    model_free(ctx->dec);
    if (ctx->mem) ort->ReleaseMemoryInfo(ctx->mem);
    if (ctx->env) ort->ReleaseEnv(ctx->env);
    free(ctx);
}

/* ---------------------------------------------------------------- encode */

/* Encode `frames` whole frames from ctx->run_buf into `tokens`. */
static int encode_frames(MimiContext *ctx, int frames, int32_t *tokens)
{
    Model *m = ctx->enc;
    int64_t shape[3] = {1, 1, (int64_t)frames * MIMI_FRAME_SIZE};
    OrtValue *in = NULL, *out = NULL;
    if (ort_failed(ort->CreateTensorWithDataAsOrtValue(ctx->mem, ctx->run_buf,
                   (size_t)frames * MIMI_FRAME_SIZE * sizeof(float), shape, 3,
                   ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in), "audio input"))
        return MIMI_ERR_RUNTIME;
    int rc = model_run(ctx, m, in, frames, &out);
    if (rc != MIMI_OK) return rc;

    OrtTensorTypeAndShapeInfo *ti;
    int64_t d[3] = {0};
    int64_t *codes;
    if (ort_failed(ort->GetTensorTypeAndShape(out, &ti), "codes")) rc = MIMI_ERR_RUNTIME;
    else {
        int bad = ort_failed(ort->GetDimensions(ti, d, 3), "codes");
        ort->ReleaseTensorTypeAndShapeInfo(ti);
        if (bad) {
            rc = MIMI_ERR_RUNTIME;
        } else if (d[1] != m->codebooks || d[2] != frames) {
            set_err("encoder returned %lld frames for %d", (long long)d[2], frames);
            rc = MIMI_ERR_RUNTIME;
        } else if (ort_failed(ort->GetTensorMutableData(out, (void **)&codes), "codes")) {
            rc = MIMI_ERR_RUNTIME;
        } else {
            int K = (int)m->codebooks;
            for (int f = 0; f < frames; f++)
                for (int k = 0; k < K; k++)
                    tokens[f * K + k] = (int32_t)codes[(size_t)k * frames + f];
        }
    }
    ort->ReleaseValue(out);
    return rc;
}

int mimi_encode(MimiContext *ctx, const float *pcm, size_t samples, int32_t *tokens)
{
    if (!ctx || (samples && (!pcm || !tokens))) {
        set_err("invalid argument");
        return MIMI_ERR_INVALID_ARG;
    }
    if (!ctx->enc) {
        set_err("encoder model not loaded");
        return MIMI_ERR_NOT_LOADED;
    }
    int total = 0;
    while (ctx->n_pending + samples >= MIMI_FRAME_SIZE) {
        /* Gather whole frames for one run: pending samples first. */
        int frames = run_frames(ctx->enc, (ctx->n_pending + samples) / MIMI_FRAME_SIZE);
        size_t need = (size_t)frames * MIMI_FRAME_SIZE;
        memcpy(ctx->run_buf, ctx->pending, ctx->n_pending * sizeof(float));
        size_t take = need - ctx->n_pending;
        memcpy(ctx->run_buf + ctx->n_pending, pcm, take * sizeof(float));
        ctx->n_pending = 0;
        pcm += take;
        samples -= take;
        int rc = encode_frames(ctx, frames, tokens + (size_t)total * ctx->codebooks);
        if (rc != MIMI_OK) return rc;
        total += frames;
    }
    memcpy(ctx->pending + ctx->n_pending, pcm, samples * sizeof(float));
    ctx->n_pending += samples;
    return total;
}

int mimi_encode_flush(MimiContext *ctx, int32_t *tokens)
{
    if (!ctx || !tokens) {
        set_err("invalid argument");
        return MIMI_ERR_INVALID_ARG;
    }
    if (!ctx->enc) {
        set_err("encoder model not loaded");
        return MIMI_ERR_NOT_LOADED;
    }
    if (!ctx->n_pending) return 0;
    memcpy(ctx->run_buf, ctx->pending, ctx->n_pending * sizeof(float));
    memset(ctx->run_buf + ctx->n_pending, 0, (MIMI_FRAME_SIZE - ctx->n_pending) * sizeof(float));
    ctx->n_pending = 0;
    int rc = encode_frames(ctx, 1, tokens);
    return rc == MIMI_OK ? 1 : rc;
}

/* ---------------------------------------------------------------- decode */

int mimi_decode(MimiContext *ctx, const int32_t *tokens, size_t num_frames, float *pcm)
{
    if (!ctx || (num_frames && (!tokens || !pcm)) || num_frames > (size_t)(INT32_MAX / MIMI_FRAME_SIZE)) {
        set_err("invalid argument");
        return MIMI_ERR_INVALID_ARG;
    }
    Model *m = ctx->dec;
    if (!m) {
        set_err("decoder model not loaded");
        return MIMI_ERR_NOT_LOADED;
    }
    int K = (int)m->codebooks;
    for (size_t i = 0; i < num_frames * K; i++)
        if (tokens[i] < 0 || tokens[i] >= MIMI_CARDINALITY) {
            set_err("token %d out of range at index %zu", tokens[i], i);
            return MIMI_ERR_INVALID_ARG;
        }

    size_t done = 0;
    while (done < num_frames) {
        int frames = run_frames(m, num_frames - done);
        for (int f = 0; f < frames; f++)
            for (int k = 0; k < K; k++)
                ctx->dec_codes[(size_t)k * frames + f] = tokens[(done + f) * K + k];
        int64_t shape[3] = {1, K, frames};
        OrtValue *in = NULL, *out = NULL;
        if (ort_failed(ort->CreateTensorWithDataAsOrtValue(ctx->mem, ctx->dec_codes,
                       (size_t)K * frames * sizeof(int64_t), shape, 3,
                       ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &in), "codes input"))
            return MIMI_ERR_RUNTIME;
        int rc = model_run(ctx, m, in, frames, &out);
        if (rc != MIMI_OK) return rc;

        OrtTensorTypeAndShapeInfo *ti;
        size_t count = 0;
        float *audio;
        if (ort_failed(ort->GetTensorTypeAndShape(out, &ti), "audio")) rc = MIMI_ERR_RUNTIME;
        else {
            int bad = ort_failed(ort->GetTensorShapeElementCount(ti, &count), "audio");
            ort->ReleaseTensorTypeAndShapeInfo(ti);
            if (bad) {
                rc = MIMI_ERR_RUNTIME;
            } else if (count != (size_t)frames * MIMI_FRAME_SIZE) {
                set_err("decoder returned %zu samples for %d frames", count, frames);
                rc = MIMI_ERR_RUNTIME;
            } else if (ort_failed(ort->GetTensorMutableData(out, (void **)&audio), "audio")) {
                rc = MIMI_ERR_RUNTIME;
            } else {
                memcpy(pcm + done * MIMI_FRAME_SIZE, audio, count * sizeof(float));
            }
        }
        ort->ReleaseValue(out);
        if (rc != MIMI_OK) return rc;
        done += frames;
    }
    return (int)(num_frames * MIMI_FRAME_SIZE);
}
