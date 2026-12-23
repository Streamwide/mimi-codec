/*
 * test_mimi <model_dir>
 *
 * Checks, on a synthetic 30 s speech-like signal:
 *  1. streaming encode in odd-sized chunks == encode in one call (first 10 s,
 *     i.e. inside the attention window) -> validates buffering and the RoPE
 *     re-rotation of the KV cache across calls;
 *  2. mimi_create_from_memory() == mimi_create();
 *  3. decode quality stays stable after the 10 s window starts sliding;
 *  4. mimi_reset() restores a fresh stream; API error paths.
 */
#include "mimi.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int failures;
#define CHECK(c, ...) do { if (!(c)) { failures++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* Glottal pulse train through 3 formant resonators, vowel changes every 250 ms. */
static void synth(float *x, size_t n)
{
    static const float F[5][3] = {{730, 1090, 2440}, {270, 2290, 3010}, {530, 1840, 2480}, {570, 840, 2410}, {300, 870, 2240}};
    double ph = 0, y[3][2] = {{0}};
    unsigned seed = 1;
    for (size_t i = 0; i < n; i++) {
        double t = i / (double)MIMI_SAMPLE_RATE;
        int seg = (int)(t / 0.25);
        double f0 = 110 + 40 * sin(t * 1.7) + 20 * (seg % 3);
        ph += f0 / MIMI_SAMPLE_RATE;
        double src = 0;
        if (ph >= 1) { ph -= 1; src = 1; }
        seed = seed * 1103515245 + 12345;
        src += 0.02 * ((seed >> 16 & 0x7fff) / 16384.0 - 1);
        double out = 0;
        for (int k = 0; k < 3; k++) {
            double fc = F[seg % 5][k], bw = 80 + 40 * k, r = exp(-M_PI * bw / MIMI_SAMPLE_RATE);
            double a1 = 2 * r * cos(2 * M_PI * fc / MIMI_SAMPLE_RATE), a2 = -r * r;
            double v = (1 - r) * src + a1 * y[k][0] + a2 * y[k][1];
            y[k][1] = y[k][0]; y[k][0] = v;
            out += v / (k + 1);
        }
        double env = (seg % 8 == 7) ? 0.0 : 0.5 + 0.5 * sin(M_PI * fmod(t, 0.25) / 0.25);
        x[i] = (float)(0.3 * env * out);
    }
}

/* Log-spectral distance (dB) between a and b over [from, to), 512-pt frames. */
static double lsd(const float *a, const float *b, size_t from, size_t to)
{
    enum { N = 512, HOP = 256, BINS = 128 };
    static double cs[N][BINS], sn[N][BINS];
    static int init;
    if (!init) {
        for (int i = 0; i < N; i++)
            for (int k = 0; k < BINS; k++) {
                double w = 0.5 - 0.5 * cos(2 * M_PI * i / N), th = 2 * M_PI * (k + 1) * i / N; /* bins up to 6 kHz */
                cs[i][k] = w * cos(th); sn[i][k] = w * sin(th);
            }
        init = 1;
    }
    double acc = 0;
    int frames = 0;
    for (size_t s = from; s + N <= to; s += HOP) {
        double e = 0, ea = 0;
        for (int i = 0; i < N; i++) ea += (double)a[s + i] * a[s + i];
        if (ea < 1e-4) continue; /* skip silence */
        for (int k = 0; k < BINS; k++) {
            double ar = 0, ai = 0, br = 0, bi = 0;
            for (int i = 0; i < N; i++) {
                ar += a[s + i] * cs[i][k]; ai += a[s + i] * sn[i][k];
                br += b[s + i] * cs[i][k]; bi += b[s + i] * sn[i][k];
            }
            double d = 10 * log10((ar * ar + ai * ai + 1e-8) / (br * br + bi * bi + 1e-8));
            e += d * d;
        }
        acc += sqrt(e / BINS);
        frames++;
    }
    return frames ? acc / frames : 0;
}

static void *slurp(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    *size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    void *b = malloc(*size);
    if (b && fread(b, 1, *size, f) != *size) { free(b); b = NULL; }
    fclose(f);
    return b;
}

static size_t encode_chunked(MimiContext *ctx, const float *x, size_t n, size_t chunk, int32_t *tok)
{
    int K = mimi_num_codebooks(ctx);
    size_t nf = 0;
    for (size_t p = 0; p < n; p += chunk) {
        int r = mimi_encode(ctx, x + p, n - p < chunk ? n - p : chunk, tok + nf * K);
        if (r < 0) { printf("encode error: %s\n", mimi_last_error()); exit(1); }
        nf += r;
    }
    return nf;
}

int main(int argc, char **argv)
{
    const char *dir = argc > 1 ? argv[1] : "models";
    const size_t secs = 30, n = secs * MIMI_SAMPLE_RATE, nframes = n / MIMI_FRAME_SIZE;
    const size_t win_frames = 125; /* 250 transformer tokens = 10 s */

    double t0 = now();
    MimiContext *ctx = mimi_create(dir);
    if (!ctx) { printf("mimi_create(%s): %s\n", dir, mimi_last_error()); return 1; }
    int K = mimi_num_codebooks(ctx);
    printf("loaded %s: %d codebooks (%.2f s)\n", dir, K, now() - t0);

    float *x = malloc(n * sizeof(float)), *y = malloc(n * sizeof(float));
    int32_t *ta = malloc((nframes + 1) * K * sizeof(int32_t)), *tb = malloc((nframes + 1) * K * sizeof(int32_t));
    synth(x, n);

    /* 1. one big call vs 1-frame calls vs odd 777-sample chunks. */
    t0 = now();
    size_t fa = encode_chunked(ctx, x, n, n, ta);
    double enc_t = now() - t0;
    CHECK(fa == nframes, "one-shot encode returned %zu frames, want %zu", fa, nframes);
    int ranges_ok = 1;
    for (size_t i = 0; i < fa * K; i++) ranges_ok &= ta[i] >= 0 && ta[i] < MIMI_CARDINALITY;
    CHECK(ranges_ok, "tokens out of range");

    size_t chunks[2] = {MIMI_FRAME_SIZE, 777};
    for (int c = 0; c < 2; c++) {
        mimi_reset(ctx);
        size_t fb = encode_chunked(ctx, x, n, chunks[c], tb);
        CHECK(fb == nframes, "chunked encode returned %zu frames", fb);
        size_t diff_win = 0, diff_all = 0, diff_q0 = 0;
        for (size_t f = 0; f < fb; f++)
            for (int k = 0; k < K; k++)
                if (ta[f * K + k] != tb[f * K + k]) {
                    diff_all++;
                    if (f < win_frames) diff_win++;
                    if (k == 0) diff_q0++;
                }
        printf("chunk %4zu: token mismatches vs one-shot: %zu/%zu in first 10 s, %zu/%zu overall (%zu in codebook 0)\n",
               chunks[c], diff_win, win_frames * K, diff_all, fb * K, diff_q0);
        /* Batching is only used where it is exactly equivalent, so tokens must match. */
        CHECK(diff_win == 0, "mismatches inside the window");
        CHECK(diff_all == 0, "tokens depend on how the stream is chunked");
    }

    /* 2. from memory. */
    {
        char p[1024];
        size_t es, ds;
        snprintf(p, sizeof p, "%s/encoder_model.onnx", dir);
        void *eb = slurp(p, &es);
        snprintf(p, sizeof p, "%s/decoder_model.onnx", dir);
        void *db = slurp(p, &ds);
        MimiContext *m = mimi_create_from_memory(eb, es, db, ds);
        free(eb);
        free(db);
        CHECK(m != NULL, "mimi_create_from_memory: %s", mimi_last_error());
        if (m) {
            size_t fm = encode_chunked(m, x, MIMI_FRAME_SIZE * 20, MIMI_FRAME_SIZE * 20, tb);
            CHECK(fm == 20 && !memcmp(ta, tb, 20 * K * sizeof(int32_t)), "from_memory tokens differ");
            mimi_destroy(m);
        }
    }

    /* 3. decode, one packet at a time, and measure quality per 5 s segment. */
    mimi_reset(ctx);
    t0 = now();
    for (size_t f = 0; f < nframes; f++) {
        int r = mimi_decode(ctx, ta + f * K, 1, y + f * MIMI_FRAME_SIZE);
        if (r != MIMI_FRAME_SIZE) { printf("decode error %d: %s\n", r, mimi_last_error()); return 1; }
    }
    double dec_t = now() - t0;
    printf("encode %.2fx realtime, decode (80 ms packets) %.2fx realtime\n", secs / enc_t, secs / dec_t);
    printf("log-spectral distance per 5 s segment (dB):");
    double first = 0, worst = 0;
    for (size_t s = 0; s < secs; s += 5) {
        double d = lsd(x, y, s * MIMI_SAMPLE_RATE, (s + 5) * MIMI_SAMPLE_RATE);
        printf(" %.2f", d);
        if (s == 0) first = d;
        if (d > worst) worst = d;
    }
    printf("\n");
    /* reference: silence vs signal */
    float *z = calloc(n, sizeof(float));
    printf("(baseline, output = silence: %.2f dB)\n", lsd(x, z, 0, 5 * MIMI_SAMPLE_RATE));
    free(z);
    CHECK(worst < first * 1.5 + 1, "quality degrades over time (window sliding broken?)");

    /* 4. reset + error paths. */
    mimi_reset(ctx);
    size_t fr = encode_chunked(ctx, x, MIMI_FRAME_SIZE * 10, 1000, tb);
    CHECK(fr == 10 && !memcmp(ta, tb, 10 * K * sizeof(int32_t)), "reset does not restore initial state");
    int32_t bad[32] = {0};
    bad[0] = MIMI_CARDINALITY;
    CHECK(mimi_decode(ctx, bad, 1, y) == MIMI_ERR_INVALID_ARG, "out-of-range token accepted");
    CHECK(mimi_encode(NULL, x, 10, tb) == MIMI_ERR_INVALID_ARG, "NULL ctx accepted");
    CHECK(mimi_encode(ctx, x, 0, NULL) == 0, "empty encode failed");
    mimi_reset(ctx);
    CHECK(mimi_encode(ctx, x, 100, tb) == 0 && mimi_encode_flush(ctx, tb) == 1 && mimi_encode_flush(ctx, tb) == 0,
          "flush semantics");
    CHECK(mimi_create("/nonexistent") == NULL && mimi_last_error()[0], "bad path accepted");

    mimi_destroy(ctx);
    free(x); free(y); free(ta); free(tb);
    printf(failures ? "%d FAILURE(S)\n" : "all tests passed\n", failures);
    return failures != 0;
}
