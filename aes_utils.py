# -*- coding: utf-8 -*-
"""
AES-128 侧信道分析基础工具模块 (aes_utils.py)

提供标准 FIPS-197 AES S-Box 查找表、汉明重量 (HW) / 汉明距离 (HD) 计算、
第一轮 SubBytes 中间敏感值计算，以及标准已知向量与 GF(2^8) 代数一致性自检。
"""

from __future__ import annotations

from typing import Union
import numpy as np

ArrayLikeInt = Union[int, np.integer, np.ndarray]

# 标准 FIPS-197 AES-128 正向 S-Box 查找表 (256 字节)
AES_SBOX: np.ndarray = np.array(
    [
        0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5, 0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
        0xCA, 0x82, 0xC9, 0x7D, 0xFA, 0x59, 0x47, 0xF0, 0xAD, 0xD4, 0xA2, 0xAF, 0x9C, 0xA4, 0x72, 0xC0,
        0xB7, 0xFD, 0x93, 0x26, 0x36, 0x3F, 0xF7, 0xCC, 0x34, 0xA5, 0xE5, 0xF1, 0x71, 0xD8, 0x31, 0x15,
        0x04, 0xC7, 0x23, 0xC3, 0x18, 0x96, 0x05, 0x9A, 0x07, 0x12, 0x80, 0xE2, 0xEB, 0x27, 0xB2, 0x75,
        0x09, 0x83, 0x2C, 0x1A, 0x1B, 0x6E, 0x5A, 0xA0, 0x52, 0x3B, 0xD6, 0xB3, 0x29, 0xE3, 0x2F, 0x84,
        0x53, 0xD1, 0x00, 0xED, 0x20, 0xFC, 0xB1, 0x5B, 0x6A, 0xCB, 0xBE, 0x39, 0x4A, 0x4C, 0x58, 0xCF,
        0xD0, 0xEF, 0xAA, 0xFB, 0x43, 0x4D, 0x33, 0x85, 0x45, 0xF9, 0x02, 0x7F, 0x50, 0x3C, 0x9F, 0xA8,
        0x51, 0xA3, 0x40, 0x8F, 0x92, 0x9D, 0x38, 0xF5, 0xBC, 0xB6, 0xDA, 0x21, 0x10, 0xFF, 0xF3, 0xD2,
        0xCD, 0x0C, 0x13, 0xEC, 0x5F, 0x97, 0x44, 0x17, 0xC4, 0xA7, 0x7E, 0x3D, 0x64, 0x5D, 0x19, 0x73,
        0x60, 0x81, 0x4F, 0xDC, 0x22, 0x2A, 0x90, 0x88, 0x46, 0xEE, 0xB8, 0x14, 0xDE, 0x5E, 0x0B, 0xDB,
        0xE0, 0x32, 0x3A, 0x0A, 0x49, 0x06, 0x24, 0x5C, 0xC2, 0xD3, 0xAC, 0x62, 0x91, 0x95, 0xE4, 0x79,
        0xE7, 0xC8, 0x37, 0x6D, 0x8D, 0xD5, 0x4E, 0xA9, 0x6C, 0x56, 0xF4, 0xEA, 0x65, 0x7A, 0xAE, 0x08,
        0xBA, 0x78, 0x25, 0x2E, 0x1C, 0xA6, 0xB4, 0xC6, 0xE8, 0xDD, 0x74, 0x1F, 0x4B, 0xBD, 0x8B, 0x8A,
        0x70, 0x3E, 0xB5, 0x66, 0x48, 0x03, 0xF6, 0x0E, 0x61, 0x35, 0x57, 0xB9, 0x86, 0xC1, 0x1D, 0x9E,
        0xE1, 0xF8, 0x98, 0x11, 0x69, 0xD9, 0x8E, 0x94, 0x9B, 0x1E, 0x87, 0xE9, 0xCE, 0x55, 0x28, 0xDF,
        0x8C, 0xA1, 0x89, 0x0D, 0xBF, 0xE6, 0x42, 0x68, 0x41, 0x99, 0x2D, 0x0F, 0xB0, 0x54, 0xBB, 0x16,
    ],
    dtype=np.uint8,
)

# 0..255 字节汉明重量预计算查找表 (取值范围 0..8，共 9 类)
HW_TABLE: np.ndarray = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)

# 各泄露模型对应的分类类别数
LEAKAGE_NUM_CLASSES = {
    "hw": 9,    # 汉明重量: HW(SBox[p ^ k]) in {0..8}
    "id": 256,  # 恒等值:   SBox[p ^ k] in {0..255}
    "hd": 9,    # 汉明距离: HW(p ^ SBox[p ^ k]) in {0..8}
}


def get_num_classes(leakage: str) -> int:
    """返回指定泄露模型对应的分类类别总数。"""
    key = leakage.lower().strip()
    if key not in LEAKAGE_NUM_CLASSES:
        raise ValueError(f"不支持的泄露模型: {leakage!r}，可选值为 {list(LEAKAGE_NUM_CLASSES.keys())}")
    return LEAKAGE_NUM_CLASSES[key]


def hamming_weight(values: ArrayLikeInt) -> Union[int, np.ndarray]:
    """
    计算 8-bit 字节标量或 NumPy 数组的汉明重量 (0~8)。
    """
    if isinstance(values, (int, np.integer)):
        if not (0 <= int(values) <= 255):
            raise ValueError(f"字节值必须在 0..255 范围内，当前输入: {values}")
        return int(HW_TABLE[int(values)])
    arr = np.asarray(values, dtype=np.uint8)
    return HW_TABLE[arr]


def hamming_distance(a: ArrayLikeInt, b: ArrayLikeInt) -> Union[int, np.ndarray]:
    """
    计算两个 8-bit 字节标量或广播兼容数组之间的汉明距离 HD(a, b) = HW(a ^ b)。
    """
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        return hamming_weight(int(a) ^ int(b))
    arr_a = np.asarray(a, dtype=np.uint8)
    arr_b = np.asarray(b, dtype=np.uint8)
    return HW_TABLE[np.bitwise_xor(arr_a, arr_b)]


def subbytes_first_round(plaintext_byte: ArrayLikeInt, key_byte: ArrayLikeInt) -> Union[int, np.ndarray]:
    """
    计算 AES-128 第一轮 AddRoundKey + SubBytes 后的单字节中间值:
        v = SBox[plaintext_byte ^ key_byte]

    支持标量输入及任意广播兼容形状的 NumPy 数组（例如 (N, 1) 与 (1, 256) 广播生成 (N, 256) 候选矩阵）。
    """
    if isinstance(plaintext_byte, (int, np.integer)) and isinstance(key_byte, (int, np.integer)):
        p = int(plaintext_byte) & 0xFF
        k = int(key_byte) & 0xFF
        return int(AES_SBOX[p ^ k])

    p_arr = np.asarray(plaintext_byte, dtype=np.uint8)
    k_arr = np.asarray(key_byte, dtype=np.uint8)
    return AES_SBOX[np.bitwise_xor(p_arr, k_arr)]


def compute_leakage_target(
    plaintext_byte: ArrayLikeInt,
    key_byte: ArrayLikeInt,
    leakage: str = "hw",
) -> Union[int, np.ndarray]:
    """
    根据泄露模型计算目标分类标签或泄露真值:
      - 'hw': HW(SBox[p ^ k])           -> 0..8 (9 类)
      - 'id': SBox[p ^ k]               -> 0..255 (256 类)
      - 'hd': HW(p ^ SBox[p ^ k])       -> 0..8 (9 类，寄存器覆写汉明距离)
    """
    mode = leakage.lower().strip()
    sbox_out = subbytes_first_round(plaintext_byte, key_byte)
    if mode == "id":
        if isinstance(sbox_out, int):
            return sbox_out
        return sbox_out.astype(np.int64)
    if mode == "hw":
        hw_val = hamming_weight(sbox_out)
        if isinstance(hw_val, int):
            return hw_val
        return hw_val.astype(np.int64)
    if mode == "hd":
        hd_val = hamming_distance(plaintext_byte, sbox_out)
        if isinstance(hd_val, int):
            return hd_val
        return hd_val.astype(np.int64)
    raise ValueError(f"不支持的泄露模型: {leakage!r}，可选值为 {list(LEAKAGE_NUM_CLASSES.keys())}")


def _gf256_mul(a: int, b: int) -> int:
    """GF(2^8) 有限域乘法（不可约多项式 x^8 + x^4 + x^3 + x + 1, 0x11B），仅用于自检验证。"""
    res = 0
    for _ in range(8):
        if b & 1:
            res ^= a
        hi_bit = a & 0x80
        a = (a << 1) & 0xFF
        if hi_bit:
            a ^= 0x1B
        b >>= 1
    return res


def _gf256_sbox_reference(x: int) -> int:
    """基于 GF(2^8) 乘法逆元与仿射变换独立推导 AES S-Box，用于对查找表全部 256 项做代数校验。"""
    # x^(254) 在 GF(2^8) 中等于 x 的乘法逆元（0 映射为 0）
    inv = 0
    if x != 0:
        acc = 1
        base = x
        exp = 254
        while exp > 0:
            if exp & 1:
                acc = _gf256_mul(acc, base)
            base = _gf256_mul(base, base)
            exp >>= 1
        inv = acc

    # FIPS-197 仿射变换
    out = 0x63
    for i in range(8):
        bit = (
            ((inv >> i) & 1)
            ^ ((inv >> ((i + 4) % 8)) & 1)
            ^ ((inv >> ((i + 5) % 8)) & 1)
            ^ ((inv >> ((i + 6) % 8)) & 1)
            ^ ((inv >> ((i + 7) % 8)) & 1)
        )
        out ^= bit << i
    return out


def self_test(verbose: bool = True) -> bool:
    """
    轻量级密码学原语自检函数：
      1. 校验 FIPS-197 标准已知 S-Box 输入输出向量与双射完备性；
      2. 对全部 256 个字节做 GF(2^8) 有限域代数定义逐一核对；
      3. 校验汉明重量分布（二项分布 C(8, k)）与第一轮 SubBytes 向量化广播结果。
    """
    # 1. 标准 FIPS-197 已知测试向量
    known_sbox_vectors = {
        0x00: 0x63,
        0x01: 0x7C,
        0x19: 0xD4,
        0x52: 0x00,
        0x53: 0xED,
        0xFF: 0x16,
    }
    for inp, expected in known_sbox_vectors.items():
        actual = int(AES_SBOX[inp])
        assert actual == expected, f"S-Box 向量校验失败: SBox[0x{inp:02x}] = 0x{actual:02x} != 0x{expected:02x}"

    # 双射检验
    assert AES_SBOX.shape == (256,), "S-Box 长度必须为 256"
    assert len(set(AES_SBOX.tolist())) == 256, "S-Box 必须是 0..255 上的双射置换"

    # 2. GF(2^8) 代数一致性全表校验
    for x in range(256):
        ref = _gf256_sbox_reference(x)
        assert int(AES_SBOX[x]) == ref, f"GF(2^8) 代数校验失败 at 0x{x:02x}"

    # 3. 汉明重量分布校验 (C(8, k): 1, 8, 28, 56, 70, 56, 28, 8, 1)
    expected_hw_counts = [1, 8, 28, 56, 70, 56, 28, 8, 1]
    actual_hw_counts = np.bincount(HW_TABLE, minlength=9).tolist()
    assert actual_hw_counts == expected_hw_counts, f"HW 分布异常: {actual_hw_counts}"
    assert hamming_weight(0x00) == 0 and hamming_weight(0xFF) == 8 and hamming_weight(0x63) == 4

    # 4. FIPS-197 Appendix B 首字节测试: Plaintext=0x32, Key=0x2B -> 0x32 ^ 0x2B = 0x19 -> SBox[0x19] = 0xD4
    v = subbytes_first_round(0x32, 0x2B)
    assert v == 0xD4, f"SubBytes 首轮中间值错误: 0x{v:02x} != 0xD4"
    assert compute_leakage_target(0x32, 0x2B, "id") == 0xD4
    assert compute_leakage_target(0x32, 0x2B, "hw") == bin(0xD4).count("1")  # 0xD4 = 1101_0100 -> HW=4
    assert compute_leakage_target(0x32, 0x2B, "hd") == bin(0x32 ^ 0xD4).count("1")

    # 5. 向量化广播检查: (N, 1) 明文与 (1, 256) 候选密钥 -> (N, 256)
    pts = np.array([0x32, 0x00, 0xFF], dtype=np.uint8)[:, None]
    keys = np.arange(256, dtype=np.uint8)[None, :]
    mat = compute_leakage_target(pts, keys, "hw")
    assert mat.shape == (3, 256) and int(mat[0, 0x2B]) == 4

    if verbose:
        print("[OK] aes_utils 自检全部通过: FIPS-197 S-Box (256/256 GF(2^8) 校验)、HW/HD 与 SubBytes 向量化广播正常。")
    return True


if __name__ == "__main__":
    self_test(verbose=True)
