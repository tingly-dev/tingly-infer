# Parity media fixtures

- `parity.png` is the 32x32 image the `smolvlm-vision` case feeds through
  the mtmd image path.
- `audio-quick-brown-fox.wav` is the speech the `lfm2-audio` case feeds through
  the mtmd audio path: the sentence "the quick brown fox jumps over the lazy
  dog" synthesized with the `flite` filter's `slt` voice, then downmixed to
  16 kHz mono PCM16. It is 94,958 bytes (2.965 s), so it lives in the repository
  and the audio case needs no download or external asset. LFM2-Audio
  transcribes it as "The quick brown fox jumps over the lazy dog."
- The same clip is the sample for Whisper: `go test ./whisper` (with
  `WHISPER_LIB` and `WHISPER_MODEL` set) and
  `task whisper:transcribe MODEL=whisper-small AUDIO=benchmark/media/audio-quick-brown-fox.wav`
  must return that sentence. It is already 16 kHz mono, so the CLI needs no
  resampling for it.

Regenerate it with:

```sh
ffmpeg -f lavfi -i "flite=text='the quick brown fox jumps over the lazy dog':voice=slt" \
  -ar 16000 -ac 1 -sample_fmt s16 audio-quick-brown-fox.wav
```

The fixture is used only by the parity suites. Set `TINGLY_AUDIO_FILE` to run
the case against a different clip; the live audio test keeps its own
`internal/runtime/testdata/audio/newspaper-10s.wav`.
