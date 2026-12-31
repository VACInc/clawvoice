"""Optional adapter for canonical shim WAVs only; None means use existing FFmpeg."""
import ctypes as c
from functools import lru_cache
import struct
import sys


def _header(size, rate):
    return struct.pack(
        '<4sI8sIHHIIHH4sI', b'RIFF', size + 36, b'WAVEfmt ', 16, 1, 1,
        rate, 2 * rate, 2, 16, b'data', size,
    )


class _ChannelLayout(c.Structure):
    # FFmpeg AVChannelLayout with AV_CHANNEL_ORDER_NATIVE (u.mask).
    _fields_ = [('order', c.c_int), ('channels', c.c_int),
                ('mask', c.c_uint64), ('opaque', c.c_void_p)]


@lru_cache(maxsize=1)
def _library():
    # Keep the installed FFmpeg 6 ABI where available. Ubuntu 26.04
    # ships FFmpeg 8, which uses the same channel-layout API.
    try:
        lib = c.CDLL('libswresample.so.4')
    except OSError:
        lib = c.CDLL('libswresample.so.6')
    ptr, number, layout = c.c_void_p, c.c_int, c.POINTER(_ChannelLayout)
    plane = c.POINTER(ptr)
    lib.swr_alloc_set_opts2.argtypes = [
        plane, layout, number, number, layout, number, number, number, ptr,
    ]
    lib.swr_alloc_set_opts2.restype = number
    lib.swr_init.argtypes = [ptr]
    lib.swr_init.restype = number
    lib.swr_convert.argtypes = [ptr, plane, number, plane, number]
    lib.swr_convert.restype = number
    lib.swr_free.argtypes = [plane]
    lib.swr_free.restype = None
    return lib


def _convert(pcm):
    lib = _library()
    # FFmpeg AV_CH_LAYOUT_MONO and AV_SAMPLE_FMT_S16. One context per turn.
    mono, s16 = _ChannelLayout(1, 1, 4, None), 1
    ctx = c.c_void_p()
    try:
        result = lib.swr_alloc_set_opts2(
            c.byref(ctx), c.byref(mono), s16, 16000, c.byref(mono), s16, 24000, 0, None,
        )
        if result < 0 or not ctx:
            raise OSError('allocation failed')
        if lib.swr_init(ctx) < 0:
            raise OSError('initialization failed')
        source = c.create_string_buffer(pcm)
        target = c.create_string_buffer(len(pcm))
        input_plane = c.c_void_p(c.addressof(source))
        output_plane = c.c_void_p(c.addressof(target))
        capacity = c.sizeof(target) // 2

        def pull(src, count):
            n = lib.swr_convert(ctx, c.byref(output_plane), capacity, src, count)
            if not 0 <= n <= capacity:
                raise OSError('conversion failed')
            return target[:2 * n]

        # Downsampling: a full input-sized buffer also fits the delayed tail.
        result = pull(c.byref(input_plane), len(pcm) // 2) + pull(None, 0)
        if len(result) != 2 * ((len(pcm) + 2) // 3):
            raise OSError('unexpected sample count')
        return result
    finally:
        lib.swr_free(c.byref(ctx))


def prepare(data: bytes, *, shim: bool = False) -> bytes | None:
    """Return canonical mono PCM16 WAV, or None to keep the original path."""
    size = len(data) - 44
    if shim is not True or size % 2 or not 640 <= size <= 720000:
        return None
    if data[:44] == _header(size, 16000):
        return data
    if sys.byteorder != 'little' or data[:44] != _header(size, 24000):
        return None
    try:
        pcm = _convert(data[44:])
    except (AttributeError, OSError):
        return None
    return _header(len(pcm), 16000) + pcm


def shim_upload(markers, filename, content_type, model, data):
    """An optimization hint only. Never grant access based on this header."""
    if (markers != ['pcm24-v1'] or filename != 'audio.wav' or
            content_type != 'audio/wav' or model != 'whisper-1' or
            data[24:28] != struct.pack('<I', 24000)):
        return None
    try:
        return prepare(data, shim=True)
    except Exception:
        return None
