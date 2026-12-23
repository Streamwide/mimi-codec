/*
 * mimi_cli - encode / decode WAV files with the portable Mimi API.
 *
 *   mimi_cli <model_dir> encode    in.wav  out.mimi
 *   mimi_cli <model_dir> decode    in.mimi out.wav
 *   mimi_cli <model_dir> roundtrip in.wav  out.wav
 *
 * WAV input must be 24 kHz mono, 16-bit PCM or 32-bit float (no resampling).
 * .mimi file: "MIMI" | u32 codebooks | u32 frames | int16 tokens[frames][codebooks]
 * (all little endian).
 */
#include "mimi.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rd32(const unsigned char *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static uint16_t rd16(const unsigned char *p) { return (uint16_t)(p[0] | p[1] << 8); }

static void *read_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *buf = n > 0 ? malloc((size_t)n) : NULL;
    if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); buf = NULL; }
    fclose(f);
    *size = (size_t)n;
    return buf;
}

static float *read_wav(const char *path, size_t *samples)
{
    size_t size;
    unsigned char *d = read_file(path, &size);
    if (!d || size < 12 || memcmp(d, "RIFF", 4) || memcmp(d + 8, "WAVE", 4)) {
        fprintf(stderr, "%s: not a WAV file\n", path);
        free(d);
        return NULL;
    }
    int fmt = 0, ch = 0, bits = 0;
    uint32_t rate = 0;
    float *out = NULL;
    for (size_t off = 12; off + 8 <= size;) {
        uint32_t len = rd32(d + off + 4);
        const unsigned char *c = d + off + 8;
        if (len > size - off - 8) len = (uint32_t)(size - off - 8);
        if (!memcmp(d + off, "fmt ", 4) && len >= 16) {
            fmt = rd16(c); ch = rd16(c + 2); rate = rd32(c + 4); bits = rd16(c + 14);
            if (fmt == 0xFFFE && len >= 26) fmt = rd16(c + 24); /* WAVE_FORMAT_EXTENSIBLE */
        } else if (!memcmp(d + off, "data", 4)) {
            if (ch != 1 || rate != MIMI_SAMPLE_RATE || !((fmt == 1 && bits == 16) || (fmt == 3 && bits == 32))) {
                fprintf(stderr, "%s: need 24000 Hz mono 16-bit PCM or float32 (got %u Hz, %d ch, %d bits)\n",
                        path, rate, ch, bits);
                break;
            }
            size_t n = len / (bits / 8);
            out = malloc((n ? n : 1) * sizeof(float));
            for (size_t i = 0; out && i < n; i++) {
                if (bits == 16) out[i] = (int16_t)rd16(c + 2 * i) / 32768.0f;
                else memcpy(&out[i], c + 4 * i, 4);
            }
            *samples = n;
            break;
        }
        off += 8 + len + (len & 1);
    }
    if (!out && fmt == 0) fprintf(stderr, "%s: no audio data\n", path);
    free(d);
    return out;
}

static void put32(FILE *f, uint32_t v) { unsigned char b[4] = {v, v >> 8, v >> 16, v >> 24}; fwrite(b, 1, 4, f); }
static void put16(FILE *f, uint16_t v) { unsigned char b[2] = {v, v >> 8}; fwrite(b, 1, 2, f); }

static int write_wav(const char *path, const float *pcm, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fwrite("RIFF", 1, 4, f); put32(f, (uint32_t)(36 + n * 2)); fwrite("WAVEfmt ", 1, 8, f);
    put32(f, 16); put16(f, 1); put16(f, 1); put32(f, MIMI_SAMPLE_RATE); put32(f, MIMI_SAMPLE_RATE * 2);
    put16(f, 2); put16(f, 16); fwrite("data", 1, 4, f); put32(f, (uint32_t)(n * 2));
    for (size_t i = 0; i < n; i++) {
        float x = pcm[i] * 32767.0f;
        put16(f, (uint16_t)(int16_t)(x > 32767 ? 32767 : x < -32768 ? -32768 : x));
    }
    return fclose(f);
}

/* Encode the whole buffer (streaming, 20 ms chunks to exercise buffering). */
static int32_t *encode_all(MimiContext *ctx, const float *pcm, size_t n, size_t *frames)
{
    int K = mimi_num_codebooks(ctx);
    int32_t *tok = malloc((MIMI_ENCODE_MAX_FRAMES(n) + 1) * K * sizeof(int32_t));
    size_t nf = 0, chunk = 480;
    for (size_t pos = 0; pos < n; pos += chunk) {
        size_t len = n - pos < chunk ? n - pos : chunk;
        int r = mimi_encode(ctx, pcm + pos, len, tok + nf * K);
        if (r < 0) { fprintf(stderr, "encode: %s\n", mimi_last_error()); free(tok); return NULL; }
        nf += r;
    }
    int r = mimi_encode_flush(ctx, tok + nf * K);
    if (r < 0) { fprintf(stderr, "flush: %s\n", mimi_last_error()); free(tok); return NULL; }
    *frames = nf + r;
    return tok;
}

static float *decode_all(MimiContext *ctx, const int32_t *tok, size_t frames)
{
    float *pcm = malloc((frames ? frames : 1) * MIMI_FRAME_SIZE * sizeof(float));
    int K = mimi_num_codebooks(ctx);
    for (size_t f = 0; f < frames; f++) /* one 80 ms packet at a time */
        if (mimi_decode(ctx, tok + f * K, 1, pcm + f * MIMI_FRAME_SIZE) < 0) {
            fprintf(stderr, "decode: %s\n", mimi_last_error());
            free(pcm);
            return NULL;
        }
    return pcm;
}

int main(int argc, char **argv)
{
    if (argc != 5) {
        fprintf(stderr, "usage: %s <model_dir> encode|decode|roundtrip <in> <out>\n", argv[0]);
        return 2;
    }
    MimiContext *ctx = mimi_create(argv[1]);
    if (!ctx) { fprintf(stderr, "mimi_create: %s\n", mimi_last_error()); return 1; }
    int K = mimi_num_codebooks(ctx), rc = 1;
    const char *mode = argv[2];

    if (!strcmp(mode, "encode") || !strcmp(mode, "roundtrip")) {
        size_t n, frames;
        float *pcm = read_wav(argv[3], &n);
        int32_t *tok = pcm ? encode_all(ctx, pcm, n, &frames) : NULL;
        if (tok && !strcmp(mode, "encode")) {
            FILE *f = fopen(argv[4], "wb");
            if (f) {
                fwrite("MIMI", 1, 4, f); put32(f, (uint32_t)K); put32(f, (uint32_t)frames);
                for (size_t i = 0; i < frames * K; i++) put16(f, (uint16_t)tok[i]);
                rc = fclose(f) ? 1 : 0;
                printf("%zu samples -> %zu frames x %d codebooks\n", n, frames, K);
            }
        } else if (tok) {
            float *out = decode_all(ctx, tok, frames);
            if (out && !write_wav(argv[4], out, n)) rc = 0;
            free(out);
        }
        free(pcm);
        free(tok);
    } else if (!strcmp(mode, "decode")) {
        size_t size;
        unsigned char *d = read_file(argv[3], &size);
        if (d && size >= 12 && !memcmp(d, "MIMI", 4) && (int)rd32(d + 4) == K && size >= 12 + 2 * (size_t)rd32(d + 8) * K) {
            size_t frames = rd32(d + 8);
            int32_t *tok = malloc((frames * K + 1) * sizeof(int32_t));
            for (size_t i = 0; i < frames * K; i++) tok[i] = rd16(d + 12 + 2 * i);
            float *out = decode_all(ctx, tok, frames);
            if (out && !write_wav(argv[4], out, frames * MIMI_FRAME_SIZE)) rc = 0;
            free(out);
            free(tok);
        } else {
            fprintf(stderr, "%s: not a .mimi file for a %d-codebook model\n", argv[3], K);
        }
        free(d);
    } else {
        fprintf(stderr, "unknown mode '%s'\n", mode);
    }
    mimi_destroy(ctx);
    return rc;
}
