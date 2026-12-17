Actual FFmpeg 9.0.2 stream-copy celt-2.mp4 from the workspace Opus fixture.
Encoded packets are unchanged from celt-2.ogg. Movie/media clocks are 48000;
dOps preSkip=120; the one elst edit has media_time=120, duration=11520 and rate1.
13 raw packets carry 12480 frames, so presentation cuts 120 at the beginning and
840 at the end. The source generator, hashes and independent full-channel
libopus references live in tests/fixtures/audio/opus at the workspace root.
