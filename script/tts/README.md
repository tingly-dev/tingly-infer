# llama.cpp TTS demo

Minimal text-to-speech driver for the `libmtmd` audio-generation helper in
llama.cpp b13368. It loads a backbone GGUF and a matching mmproj, samples
semantic tokens from the backbone, and writes the helper's 16-bit PCM WAV.

No Python and no CGO are used at run time. The model must be converted offline
(for example with `convert_hf_to_gguf.py`) when a prebuilt GGUF is not
available.

## Build and run

```sh
task llama:fetch                 # installs lib/b13368/<host>/
CGO_ENABLED=0 go run ./script/tts \
  -lib lib/b13368/linux-amd64-cpu \
  -m .local/tts/Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf \
  -mm .local/tts/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf \
  -speaker benchmark/media/audio-quick-brown-fox.wav \
  -speaker-text "The quick brown fox jumps over the lazy dog." \
  -p "Hello from tingly infer." \
  -o .local/tts.wav
```

`task tts` runs the same command with defaults; set `MODEL`, `MMPROJ`, `TEXT`,
`OUT`, `SPEAKER`, `SPEAKER_TEXT` or pass extra flags through `CLI_ARGS`.

Models used by the reference run:

```sh
mkdir -p .local/tts
curl -L -o .local/tts/Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf \
  https://huggingface.co/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf
curl -L -o .local/tts/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf \
  https://huggingface.co/ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF/resolve/main/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf
```

## Scope and limits

- The prompt is raw text. Models that need a `tts` chat template, a
  pronunciation dictionary or a phonemizer (for example Kokoro or tiny-voca)
  require the caller to render the prompt first. `libmtmd` exposes the C audio
  generation API, not the C++ `common_chat_get_tts_prompt()` helpers.
- `-voice` selects a predefined voice stored in the mmproj. Qwen3-TTS Base has
  none; use `-speaker` with a reference WAV instead.
- `-temp` applies to the backbone token sampler only. `-top-k`/`-top-p` steer
  both the backbone sampler and, when set, the helper's codec predictor; when
  omitted the helper keeps the model defaults (top-k 50, top-p 1.0).
- This is a demo, not the runtime API. See [`.design/tts.md`](../../.design/tts.md)
  for the production design and measured results.
