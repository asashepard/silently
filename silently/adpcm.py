"""Pure-Python IMA-ADPCM decoder (4-bit, high nibble first), bit-exact with CPython audioop.adpcm2lin.

Removes the Python 3.11 dependency (audioop was removed in Python 3.12) so Silently runs on Python 3.10+.
"""

from array import array

_INDEX_TABLE = (-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8)
_STEP_TABLE = (
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73,
    80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494,
    544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499,
    2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487,
    12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
)


def adpcm_decode(data: bytes, state: tuple[int, int]) -> bytes:
    """Decode IMA-ADPCM bytes (4 bits/sample, high nibble first) to little-endian int16 PCM bytes."""
    valpred, index = state
    if index < 0:
        index = 0
    elif index > 88:
        index = 88
    step = _STEP_TABLE[index]
    out = array("h")
    idx_tbl = _INDEX_TABLE
    step_tbl = _STEP_TABLE

    for byte in data:
        for delta in (byte >> 4, byte & 0x0F):
            index += idx_tbl[delta]
            if index < 0:
                index = 0
            elif index > 88:
                index = 88
            sign = delta & 8
            delta &= 7
            vpdiff = step >> 3
            if delta & 4:
                vpdiff += step
            if delta & 2:
                vpdiff += step >> 1
            if delta & 1:
                vpdiff += step >> 2
            valpred = valpred - vpdiff if sign else valpred + vpdiff
            if valpred > 32767:
                valpred = 32767
            elif valpred < -32768:
                valpred = -32768
            step = step_tbl[index]
            out.append(valpred)

    if out.itemsize != 2:
        raise RuntimeError("Unexpected int16 array itemsize")
    return out.tobytes()
