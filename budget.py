#!/usr/bin/env python3
"""双帧输入、单向光流。只计算 head 的矩阵乘，1 MAC = 2 FLOPs。

运行示例：python3 budget.py --size 512 --src 384 --tgt 384 --baseline 14
导入示例：from budget import estimate
          result = estimate(size=512, src=384, tgt=384, baseline=14)
"""

import argparse
import math


def vit_flops(tokens, width, keys):
    """单方向 ViT 块。keys 是每个查询可见的键数，FFN 扩展倍数为 2。"""
    qkvo = 4 * tokens * width**2
    ffn = 2 * tokens * width * (2 * width)
    qk_av = 2 * tokens * keys * width
    return 2 * (qkvo + ffn + qk_av)


def readout_flops(n, src, tgt):
    """n 个 p16 token，每个产生 4 个 p8 查询位置。返回各项 FLOPs。"""
    m = 4 * n
    heads, d = 2, 64
    return {
        "Q + K": 2 * n * (src * 4 * heads * d + tgt * heads * d),
        "细节编码": 2 * n * (src + tgt) * 16 * 16,
        "目标 V 打包": 2 * n * 16 * 16 * 4,
        "双头 QK + AV": 2 * heads * m * n * (d + d),
        "源端读出": 2 * m * heads * 4 * 16 * 4,
        "融合": 2 * m * 224 * 128,
        "局部 ViT": vit_flops(m, 128, 8 * 8),
        "输出投影": 2 * m * 128 * 264,
    }


def estimate(size=512, src=384, tgt=384, baseline=14.0):
    """返回明细与总量。字典的键后缀标明单位，baseline 以 GFLOPs 输入。"""
    if any(type(x) is not int or x <= 0 for x in (size, src, tgt)):
        raise ValueError("size、src 和 tgt 必须是正整数")
    if size % 128:
        raise ValueError("size 必须是 128 的倍数，以便两个尺度都能整分 8×8 窗口")
    if not math.isfinite(baseline) or baseline < 0:
        raise ValueError("baseline 必须是有限的非负数")

    n = (size // 16) ** 2
    m = 4 * n
    extra = readout_flops(n, src, tgt)
    full = {
        "双帧输入投影": 2 * n * (src + tgt) * 256,
        "2L 双帧局部": 2 * 2 * vit_flops(n, 256, 8 * 8),
        "2X 双向全局": 2 * 2 * vit_flops(n, 256, n),
        "读出头 C=256": sum(readout_flops(n, 256, 256).values()),
    }
    lite = dict(full)
    lite["1X 双向全局"] = lite.pop("2X 双向全局") // 2
    # 单头分块假设各头串行，分数均为 FP16。
    fp16 = 2
    scores = 2 * m * n * fp16
    memory = {
        "scores_bytes": scores,
        "scores_rw_bytes": 2 * scores,
        "one_head_kv_bytes": n * (64 + 64) * fp16,
        "score_tile_bytes": 32 * n * fp16,
        "flow_bytes": size * size * 2 * fp16,
        "one_x_scores_bytes": 2 * 4 * n * n * fp16,
    }
    return {
        "n": n, "m": m,
        "readout_flops": extra,
        "full_head_flops": full,
        "lite_head_flops": lite,
        "readout_gflops": sum(extra.values()) / 1e9,
        "baseline_plus_readout_gflops": baseline + sum(extra.values()) / 1e9,
        "full_head_gflops": sum(full.values()) / 1e9,
        "lite_head_gflops": sum(lite.values()) / 1e9,
        "memory": memory,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=512, help="方图边长，128 的正倍数")
    parser.add_argument("--src", type=int, default=384, help="源帧通道数")
    parser.add_argument("--tgt", type=int, default=384, help="目标帧通道数")
    parser.add_argument("--baseline", type=float, default=14.0, help="已有 head 的 GFLOPs")
    args = parser.parse_args()
    try:
        r = estimate(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))

    print(f"{args.size}×{args.size}  Cs={args.src}  Ct={args.tgt}  N={r['n']}  M={r['m']}")
    print("双帧单向，1 MAC = 2 FLOPs。仅矩阵乘，排除 backbone、Softmax、归一化和逐元素运算。")
    for heading, key in (("在已有 head 后追加", "readout"), ("独立完整 head", "full_head")):
        print(f"\n{heading}（GFLOPs）")
        for name, value in r[key + "_flops"].items():
            print(f"  {value / 1e9:10.6f}  {name}")
        print(f"  {r[key + '_gflops']:10.6f}  合计")
        if key == "readout":
            print(f"  {r['baseline_plus_readout_gflops']:10.6f}  含基线 {args.baseline:g}，未扣除可替换层")

    print(f"\n省去最后一个 X 的 L-X-L 版本 {r['lite_head_gflops']:.6f} GFLOPs")
    mem = r["memory"]
    print("\n读出层 FP16 存储估算")
    print(f"  双头 QK 全分数 {mem['scores_bytes'] / 2**20:.3f} MiB，若写回再读一次共 {mem['scores_rw_bytes'] / 2**20:.3f} MiB")
    print(f"  单头 K+V {mem['one_head_kv_bytes'] / 1024:.1f} KiB，单头 32 行分数 {mem['score_tile_bytes'] / 1024:.1f} KiB")
    print(f"  单向光流输出 {mem['flow_bytes'] / 2**20:.3f} MiB")
    print(f"  每个双向 X 另有 {mem['one_x_scores_bytes'] / 2**20:.3f} MiB 全分数")
    print("仅为理想张量大小，未含 Q、累加器、工作区和双缓冲，不能代替 SRAM 峰值或整网 DDR 实测。")


if __name__ == "__main__":
    main()
