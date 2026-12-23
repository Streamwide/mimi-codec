/*
 * mimi.h - portable C API for the Kyutai Mimi neural audio codec.
 *
 * Same header and same behaviour on Linux, Android, iOS and WebAssembly.
 *
 *   Audio  : 24 kHz, mono, float32 in [-1, 1]
 *   Frames : 80 ms = MIMI_FRAME_SIZE (1920) samples -> one token per codebook
 *   Tokens : int32 in [0, 2047], laid out frame-major:
 *            tokens[frame * num_codebooks + codebook]
 *
 * Encoding and decoding are *streaming* and stateful: every call continues
 * the stream from the previous one, so you can push audio as it arrives
 * (any number of samples, partial frames are buffered internally) and
 * decode packets one frame at a time. Call mimi_reset() to start a new
 * stream. Encoder and decoder states are independent of each other.
 *
 * Threading: a context must not be used by two threads at the same time
 * for the same direction. mimi_encode() on one thread and mimi_decode() on
 * another (full duplex) is allowed. mimi_reset()/mimi_destroy() must not
 * run concurrently with anything else on the context.
 *
 * Errors: after a MIMI_ERR_RUNTIME the stream state is undefined; call
 * mimi_reset() before continuing.
 */
#ifndef MIMI_H
#define MIMI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  define MIMI_API
#elif defined(__GNUC__) || defined(__clang__)
#  define MIMI_API __attribute__((visibility("default")))
#else
#  define MIMI_API
#endif

#define MIMI_SAMPLE_RATE 24000
#define MIMI_FRAME_SIZE  1920   /* samples per token frame (80 ms) */
#define MIMI_CARDINALITY 2048   /* tokens are in [0, MIMI_CARDINALITY) */

/* Return codes (negative = error). */
#define MIMI_OK                 0
#define MIMI_ERR_INVALID_ARG   -1
#define MIMI_ERR_NOT_LOADED    -2  /* encoder or decoder model not loaded */
#define MIMI_ERR_RUNTIME       -3  /* inference engine failure */
#define MIMI_ERR_NO_MEMORY     -4

typedef struct MimiContext MimiContext;

/*
 * Load a model from a directory containing "encoder_model.onnx" and/or
 * "decoder_model.onnx". Either file may be absent: a decode-only (receiver)
 * or encode-only (sender) context then uses about half the memory.
 * Returns NULL on failure (see mimi_last_error()).
 */
MIMI_API MimiContext *mimi_create(const char *model_dir);

/*
 * Same as mimi_create() from model bytes already in memory (Android assets,
 * iOS bundle data, fetch() in a browser...). Either buffer may be NULL.
 * The buffers are not referenced after the call returns.
 */
MIMI_API MimiContext *mimi_create_from_memory(const void *encoder_model, size_t encoder_size,
                                              const void *decoder_model, size_t decoder_size);

/* Number of codebooks per frame (8 or 16 depending on the exported model). */
MIMI_API int mimi_num_codebooks(const MimiContext *ctx);

/*
 * Push `samples` PCM samples into the encoder.
 * Writes every complete frame now available to `tokens` and returns the
 * number of frames written (may be 0), or a negative MIMI_ERR_* code.
 * `tokens` must hold MIMI_ENCODE_MAX_FRAMES(samples) * num_codebooks ints.
 */
MIMI_API int mimi_encode(MimiContext *ctx, const float *pcm, size_t samples, int32_t *tokens);

/* Upper bound of frames one mimi_encode() call can return: ceil(samples / 1920). */
#define MIMI_ENCODE_MAX_FRAMES(samples) (((samples) + MIMI_FRAME_SIZE - 1) / MIMI_FRAME_SIZE)

/*
 * End of stream: zero-pad the buffered partial frame (if any) and encode it.
 * Returns the number of frames written to `tokens` (0 or 1) or an error.
 * `tokens` must hold num_codebooks ints.
 */
MIMI_API int mimi_encode_flush(MimiContext *ctx, int32_t *tokens);

/*
 * Decode `num_frames` frames (tokens laid out as for mimi_encode()).
 * Writes num_frames * MIMI_FRAME_SIZE samples to `pcm` and returns the
 * number of samples written, or a negative MIMI_ERR_* code.
 */
MIMI_API int mimi_decode(MimiContext *ctx, const int32_t *tokens, size_t num_frames, float *pcm);

/* Forget all streaming state (encoder and decoder); the model stays loaded. */
MIMI_API void mimi_reset(MimiContext *ctx);

MIMI_API void mimi_destroy(MimiContext *ctx);

/* Human readable description of the last error on the calling thread. */
MIMI_API const char *mimi_last_error(void);

#ifdef __cplusplus
}
#endif

#endif /* MIMI_H */
