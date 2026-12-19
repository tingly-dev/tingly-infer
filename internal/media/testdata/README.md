# MP3 decoder fixtures

Both MP3 files were encoded with ffmpeg 8.0.1's `libmp3lame` without a
Xing/LAME gapless header (`-write_xing 0`), so the decoded frame count starts
at sample 0 and matches the committed reference PCM without trimming. The
reference files are the mono s16le output of ffmpeg's own MP3 decoder
(`-f s16le -ac 1`). The decoder differs from ffmpeg only in rounding; the
tests require RMS error ≤ 2 PCM16 LSB and peak error ≤ 4 LSB.

- `fox-16k-mono.mp3` (18,404 bytes, 16 kHz mono MPEG-2 Layer III, 48 kbit/s)
  and `fox-16k-mono.pcm` (97,920 bytes, 48,960 samples) are the sentence
  "the quick brown fox jumps over the lazy dog", encoded from
  `benchmark/media/audio-quick-brown-fox.wav`:

  ```sh
  ffmpeg -i benchmark/media/audio-quick-brown-fox.wav -ac 1 -ar 16000 \
    -c:a libmp3lame -b:a 48k -write_xing 0 internal/media/testdata/fox-16k-mono.mp3
  ffmpeg -i internal/media/testdata/fox-16k-mono.mp3 -f s16le -ac 1 -ar 16000 \
    internal/media/testdata/fox-16k-mono.pcm
  ```

- `stereo-44k.mp3` (4,641 bytes, 44.1 kHz stereo MPEG-1 Layer III,
  128 kbit/s) and `stereo-44k.pcm` (25,344 bytes, 12,672 samples) are a
  0.25 s two-tone test (440 Hz left at 0.5, 660 Hz right at 0.25) for
  stereo downmix and resampling:

  ```sh
  ffmpeg -f lavfi -i "aevalsrc=0.5*sin(2*PI*440*t)|0.25*sin(2*PI*660*t):s=44100:d=0.25" \
    -c:a libmp3lame -b:a 128k -write_xing 0 internal/media/testdata/stereo-44k.mp3
  ffmpeg -i internal/media/testdata/stereo-44k.mp3 -f s16le -ac 1 -ar 44100 \
    internal/media/testdata/stereo-44k.pcm
  ```

- `mpeg25-11025.mp3` (2,551 bytes, 11025 Hz mono MPEG-2.5 Layer III,
  32 kbit/s) is a 0.5 s 440 Hz tone used to verify that MPEG-2.5 is rejected
  with an explicit unsupported-version error:

  ```sh
  ffmpeg -f lavfi -i "aevalsrc=0.5*sin(2*PI*440*t):s=11025:d=0.5" \
    -c:a libmp3lame -b:a 32k -write_xing 0 internal/media/testdata/mpeg25-11025.mp3
  ```

- `mpeg2-22050-16k-padded.mp3` (1,194 bytes, 22050 Hz mono MPEG-2 Layer III,
  16 kbit/s) is a 0.5 s 440 Hz tone whose padded frames (52/53 bytes) hit
  go-mp3 v0.3.4's MPEG-2 frame-size bug; it must be rejected instead of
  decoded to wrong PCM:

  ```sh
  ffmpeg -f lavfi -i "aevalsrc=0.5*sin(2*PI*440*t):s=22050:d=0.5" \
    -c:a libmp3lame -b:a 16k -write_xing 0 internal/media/testdata/mpeg2-22050-16k-padded.mp3
  ```

ffmpeg and LAME are only needed to regenerate the fixtures; unit tests read
the committed bytes and need no external tools.
