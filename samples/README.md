# Sample audio

`jfk_24k.wav`: 11 s of speech in the format `mimi_cli` expects
(24 000 Hz, mono, 16-bit PCM).

It's an excerpt of John F. Kennedy's inaugural address (20 January 1961). The
recording is a US federal government work and is in the public domain. Source:
`jfk.wav` from the Hugging Face dataset `Xenova/transformers.js-docs`
(44.1 kHz stereo). It was downmixed to mono and resampled to 24 kHz with a
windowed-sinc filter.

```sh
./build/mimi_cli models encode    samples/jfk_24k.wav jfk.mimi     # 138 frames, 2.2 kB
./build/mimi_cli models decode    jfk.mimi            jfk_dec.wav
./build/mimi_cli models roundtrip samples/jfk_24k.wav jfk_rt.wav
```
