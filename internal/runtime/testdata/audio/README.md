# Audio live-test fixture

`newspaper-10s.wav` is the first 10 seconds of `test-2.mp3` from
[llama.cpp](https://github.com/ggml-org/llama.cpp/blob/b13171/tools/mtmd/test-2.mp3),
converted to 16 kHz mono PCM16. The clip is a news report about the New York
Times' Apollo 11 front page; the live test asks for the publisher name.

llama.cpp is MIT-licensed. The fixture is used only by `TestAudioLive`, which
is skipped unless a model, projector and library are supplied.
