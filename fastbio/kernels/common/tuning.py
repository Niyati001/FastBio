import triton

from fastbio.backend import device_info


def is_hip() -> bool:
    return device_info().is_amd


def configs(blocks, warps=(4, 8), stages=(2, 3, 4)):
    out = []
    hip = is_hip()
    for blk in blocks:
        for w in warps:
            for s in (stages if not hip else (1, 2)):
                kw = {"num_warps": w, "num_stages": s}
                if hip:
                    kw["waves_per_eu"] = 2 if w <= 4 else 1
                    out.append(triton.Config(dict(blk, matrix_instr_nonkdim=16), **kw))
                else:
                    out.append(triton.Config(dict(blk), **kw))
    return out


def attention_configs():
    return configs(
        [
            {"BLOCK_M": 128, "BLOCK_N": 64},
            {"BLOCK_M": 64, "BLOCK_N": 64},
            {"BLOCK_M": 128, "BLOCK_N": 32},
        ],
        warps=(4, 8),
    )


def matmul_configs():
    return configs(
        [
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
            {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
            {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8},
            {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 8},
        ],
        warps=(4, 8),
    )


def next_pow2(x: int) -> int:
    return triton.next_power_of_2(int(x))
