"""Pi05 host mask/RoPE，纯 NumPy，供 AidLite 2.48 与 QNN CLI 2.49 共用。"""
import numpy as np
NUM_ACTION_STEPS = SUFFIX_LEN = 50
IMG_TOKENS = 256
NUM_CAMERAS = 3
PREFIX_LEN = 968
HEAD_DIM = 256
HALF_DIM = 128
ROPE_THETA = 10000.0
BIG_NEG = -1e4

_INV_TIMESCALE = ROPE_THETA ** (-(2.0 / HEAD_DIM) * np.arange(HALF_DIM, dtype=np.float32))


# RoPE 只依赖位置；加载模块时计算一次，逐帧按位置查表。
# 与原 float32 arange * inv_timescale 的运算顺序相同，避免重复 sin/cos。
_ROPE_RADIANS = np.arange(PREFIX_LEN + SUFFIX_LEN, dtype=np.float32)[:, None] * _INV_TIMESCALE[None, :]
_ROPE_SIN = np.sin(_ROPE_RADIANS).astype(np.float32)
_ROPE_COS = np.cos(_ROPE_RADIANS).astype(np.float32)
del _ROPE_RADIANS


def _positions_to_sin_cos(positions):
    """positions: (1,L) → sin/cos: (1,L,1,128)，返回本帧数组。"""
    return _ROPE_SIN[positions][:, :, None, :], _ROPE_COS[positions][:, :, None, :]


def build_host_tensors(lang_mask):
    """融合 backbone / action_expert 需要的 host 侧 mask/RoPE 张量。

    Args:
        lang_mask: (1, 200) float32 0/1 —— 语言 token 有效位
    Returns dict:
        prefix_att_2d [1,1,968,968]  backbone 的 prefix 自注意力加性掩码 (0 / -1e4)
        prefix_sin/cos [1,968,1,128] backbone 的 prefix RoPE
        suffix_sin/cos [1,50,1,128]  action_expert 的 suffix RoPE
        full_att_4d    [1,1,50,1018] action_expert 的加性掩码 (对 prefix+suffix)
        prefix_pad     [1,968]       备用 (本模型不需要, 保留接口一致性)
    """
    lang_mask = np.asarray(lang_mask, dtype=np.float32).reshape(1, -1)
    img_pad = np.ones((1, IMG_TOKENS), dtype=np.float32)
    prefix_pad = np.concatenate([img_pad] * NUM_CAMERAS + [lang_mask], axis=1)   # (1,968)

    allowed = prefix_pad[:, None, :] * prefix_pad[:, :, None]
    prefix_att_2d = ((1.0 - allowed) * BIG_NEG)[:, None, :, :].astype(np.float32)

    prefix_pos = (np.cumsum(prefix_pad, axis=1) - 1).astype(np.int32)
    prefix_sin, prefix_cos = _positions_to_sin_cos(prefix_pos)

    prefix_len = prefix_pad.sum(axis=1, keepdims=True).astype(np.int64)
    suffix_pos = prefix_len + np.arange(NUM_ACTION_STEPS, dtype=np.int64)[None, :]
    suffix_sin, suffix_cos = _positions_to_sin_cos(suffix_pos.astype(np.int32))

    suffix_pad = np.ones((1, SUFFIX_LEN), dtype=np.float32)
    prefix_pad_2d = suffix_pad[:, :, None] * prefix_pad[:, None, :]
    suffix_pad_2d = suffix_pad[:, :, None] * suffix_pad[:, None, :]
    full_2d = np.concatenate([prefix_pad_2d, suffix_pad_2d], axis=2)
    full_att_4d = ((1.0 - full_2d) * BIG_NEG)[:, None, :, :].astype(np.float32)

    return {
        "prefix_att_2d": prefix_att_2d,
        "prefix_sin": prefix_sin,
        "prefix_cos": prefix_cos,
        "suffix_sin": suffix_sin,
        "suffix_cos": suffix_cos,
        "full_att_4d": full_att_4d,
        "prefix_pad": prefix_pad,
    }


