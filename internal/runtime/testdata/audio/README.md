# Audio live-test fixture

`newspaper-10s.wav` is the first 10 seconds of `test-2.mp3` from
[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/b13171/tools/mtmd/test-2.mp3),
converted to 16 kHz mono PCM16. The clip is a news report about the New York
Times' Apollo 11 front page; the live test asks for the publisher name.

`newspaper-10s.mp3` is the same 10 seconds encoded with ffmpeg's `libmp3lame`
at 48 kbps, 16 kHz mono, with `-write_xing 0` so the decoded frame count is not
trimmed by gapless metadata:

```sh
ffmpeg -i newspaper-10s.wav -ac 1 -ar 16000 -c:a libmp3lame -b:a 48k \
  -write_xing 0 newspaper-10s.mp3
```

llama.cpp is MIT-licensed. The fixtures are used only by `TestAudioLive`, which
is skipped unless a model, projector and library are supplied.
