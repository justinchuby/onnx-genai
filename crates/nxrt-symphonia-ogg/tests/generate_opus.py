"""Rebuild small actual coded CELT/Ogg fixtures with independent libopus.

No Cargo or runtime tool dependency. Requires libopus only when regenerating;
normal Rust tests consume checked-in encoded bytes and little-endian f32 PCM.
"""
import array
import ctypes as c
import ctypes.util
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).with_name('fixtures')
lib = c.CDLL(ctypes.util.find_library('opus'))
lib.opus_get_version_string.restype = c.c_char_p
for kind in ['encoder', 'decoder']:
    fn = getattr(lib, f'opus_{kind}_create')
    fn.restype = c.c_void_p
    fn.argtypes = [c.c_int, c.c_int] + ([c.c_int] if kind == 'encoder' else []) + [c.POINTER(c.c_int)]
    getattr(lib, f'opus_{kind}_destroy').argtypes = [c.c_void_p]
lib.opus_encoder_ctl.argtypes = [c.c_void_p, c.c_int]
lib.opus_encode_float.argtypes = [c.c_void_p, c.POINTER(c.c_float), c.c_int, c.POINTER(c.c_ubyte), c.c_int]
lib.opus_decode_float.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.POINTER(c.c_float), c.c_int, c.c_int]
lib.opus_repacketizer_create.restype = c.c_void_p
lib.opus_repacketizer_cat.argtypes = [c.c_void_p, c.c_void_p, c.c_int]
lib.opus_repacketizer_out_range.argtypes = [c.c_void_p, c.c_int, c.c_int, c.POINTER(c.c_ubyte), c.c_int]
lib.opus_repacketizer_destroy.argtypes = [c.c_void_p]
err = c.c_int()
encoder = lib.opus_encoder_create(48000, 1, 2049, c.byref(err))
assert encoder and err.value == 0
for request, value in [(4002, 64000), (4006, 0), (4010, 0), (4008, 1105)]:
    assert lib.opus_encoder_ctl(encoder, request, c.c_int(value)) == 0
packets = []
try:
    for frame in range(80):
        samples = (c.c_float * 120)(*[0.2 * math.sin(2 * math.pi * 440 * (frame * 120 + i) / 48000) for i in range(120)])
        output = (c.c_ubyte * 1275)()
        size = lib.opus_encode_float(encoder, samples, 120, output, len(output))
        assert size > 1
        packets.append(bytes(output[:size]))
finally:
    lib.opus_encoder_destroy(encoder)

def repack(first, end):
    state = lib.opus_repacketizer_create()
    buffers = [c.create_string_buffer(packet) for packet in packets[first:end]]
    try:
        for data, packet in zip(buffers, packets[first:end]):
            assert lib.opus_repacketizer_cat(state, data, len(packet)) == 0
        output = (c.c_ubyte * 1275)()
        size = lib.opus_repacketizer_out_range(state, 0, end-first, output, len(output))
        assert size > 2
        result = bytes(output[:size])
        if end-first > 2:
            assert result[0] & 3 == 3 and result[1] & 63 == end-first
        return result
    finally:
        lib.opus_repacketizer_destroy(state)

def page(serial, seq, flags, granule, encoded):
    laces = bytearray()
    for packet in encoded:
        laces.extend([255] * (len(packet) // 255))
        laces.append(len(packet) % 255)
    assert len(laces) <= 255
    result = bytearray(b'OggS\x00' + bytes([flags]) + struct.pack('<QII', granule, serial, seq) + bytes(4) + bytes([len(laces)]) + laces + b''.join(encoded))
    checksum = 0
    for value in result:
        checksum ^= value << 24
        for _ in range(8):
            checksum = ((checksum << 1) ^ (0x04c11db7 if checksum & 0x80000000 else 0)) & 0xffffffff
    result[22:26] = struct.pack('<I', checksum)
    return result

def oracle(encoded):
    decoder = lib.opus_decoder_create(48000, 1, c.byref(err))
    assert decoder and err.value == 0
    samples = []
    try:
        for packet in encoded:
            output = (c.c_float * 5760)()
            data = c.create_string_buffer(packet)
            size = lib.opus_decode_float(decoder, data, len(packet), output, len(output), 0)
            assert size > 0
            samples.extend(output[:size])
    finally:
        lib.opus_decoder_destroy(decoder)
    return samples

manifest = {'oracle': lib.opus_get_version_string().decode(), 'sample_rate': 48000, 'channels': 1, 'frames_per_coded_frame': 120, 'fixtures': []}

def fixture(name, pre_skip, origin, blocks, trim_end):
    encoded = [repack(first, end) for first, end in blocks]
    raw_counts = [(end-first)*120 for first, end in blocks]
    serial = 0x4e585254
    head = b'OpusHead' + bytes([1,1]) + struct.pack('<HIhB', pre_skip, 48000, 0, 0)
    tags = b'OpusTags' + struct.pack('<II', 0, 0)
    result = page(serial, 0, 2, 0, [head]) + page(serial, 1, 0, 0, [tags])
    total = 0
    for i, (packet, count) in enumerate(zip(encoded, raw_counts)):
        total += count
        final = i == len(encoded)-1
        result += page(serial, i+2, 4 if final else 0, origin+total-(trim_end if final else 0), [packet])
    decoded = oracle(encoded)
    assert len(decoded) == total
    pcm = array.array('f', decoded[pre_skip:total-trim_end])
    if sys.byteorder != 'little': pcm.byteswap()
    (ROOT/(name+'.ogg')).write_bytes(result)
    (ROOT/(name+'.reference.f32')).write_bytes(pcm.tobytes())
    manifest['fixtures'].append({'name':name, 'pre_skip':pre_skip, 'origin':origin, 'packet_frame_counts':[b-a for a,b in blocks], 'raw_frames':total, 'trim_end':trim_end, 'presented_frames':len(pcm), 'ogg_sha256':hashlib.sha256(result).hexdigest(), 'pcm_sha256':hashlib.sha256(pcm.tobytes()).hexdigest()})

for count in [32,40,48]: fixture(f'code3-{count}',0,0,[(0,count)],0)
fixture('nonzero-origin',2500,48000,[(0,32),(32,80)],17)
fixture('nonzero-single-eos',2500,48000,[(0,32)],0)
fixture('cropped',2500,51840,[(32,48),(48,80)],17)
(ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(manifest,indent=2))
