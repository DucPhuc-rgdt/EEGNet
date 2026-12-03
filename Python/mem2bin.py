#!/usr/bin/env python3
"""
Chuyen cac file .mem (hex, moi dong 1 gia tri) thanh du lieu cho code C.

Dau ra:
  weights.h  : static const uint64_t eegnet_weights[280]   (nhung vao ELF)
  labels.h   : static const uint8_t  eegnet_labels[N]      (nhung vao ELF)
  images.bin : int16 little-endian, cac anh noi tiep (30720 byte / anh)
               nap vao DDR bang xsdb: dow -data images.bin 0x10000000

Weight lane:
  RTL coi 4 hex CUOI cua moi dong 64-bit la lane0 (w0 = tap 4k+0).
  File weight_EEGNet_Q88_new.mem co 4 hex DAU la tap 4k+0 (xem finding_weight_lane_order.md)
  -> dung --swap-lanes de dao 4 nhom hex. Neu da dung file *_lanefix.mem thi KHONG them co nay
  (dao 2 lan = sai).
"""
import argparse
import re
import sys
from array import array

PIXELS_PER_IMG = 15360
WEIGHT_WORDS = 280


def read_hex_tokens(path):
    toks = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)       # /* ... */
    for line in text.splitlines():
        line = line.split("//")[0].strip()
        if not line:
            continue
        for tok in line.split():
            if tok.startswith("@"):                           # bo qua dia chi $readmemh
                continue
            toks.append(tok)
    return toks


def conv_weights(path, swap, out_h):
    toks = read_hex_tokens(path)
    if len(toks) < WEIGHT_WORDS:
        sys.exit(f"LOI: {path} chi co {len(toks)} tu, can {WEIGHT_WORDS}")
    toks = toks[:WEIGHT_WORDS]
    words = []
    for i, t in enumerate(toks):
        t = t.zfill(16)
        if len(t) != 16:
            sys.exit(f"LOI: dong {i} cua {path} khong phai 64 bit: {t}")
        if swap:
            groups = [t[k:k + 4] for k in range(0, 16, 4)]
            t = "".join(reversed(groups))
        words.append(int(t, 16))
    with open(out_h, "w") as f:
        f.write("#ifndef WEIGHTS_H\n#define WEIGHTS_H\n#include <stdint.h>\n")
        f.write(f"/* {WEIGHT_WORDS} tu 64 bit, lane0 = bits[15:0] */\n")
        f.write(f"static const uint64_t eegnet_weights[{WEIGHT_WORDS}] = {{\n")
        for i in range(0, WEIGHT_WORDS, 4):
            f.write("    " + ", ".join(f"0x{w:016X}ULL" for w in words[i:i + 4]) + ",\n")
        f.write("};\n#endif\n")
    print(f"weights.h: {WEIGHT_WORDS} tu (swap_lanes={swap})")


def conv_labels(path, out_h):
    toks = read_hex_tokens(path)
    labs = [int(t, 16) & 1 for t in toks]
    with open(out_h, "w") as f:
        f.write("#ifndef LABELS_H\n#define LABELS_H\n#include <stdint.h>\n")
        f.write(f"#define EEGNET_NUM_LABELS {len(labs)}u\n")
        f.write(f"static const uint8_t eegnet_labels[{len(labs)}] = {{\n")
        for i in range(0, len(labs), 32):
            f.write("    " + ",".join(str(v) for v in labs[i:i + 32]) + ",\n")
        f.write("};\n#endif\n")
    print(f"labels.h: {len(labs)} label")
    return len(labs)


def conv_images(path, out_bin):
    toks = read_hex_tokens(path)
    n = len(toks)
    if n % PIXELS_PER_IMG != 0:
        print(f"CANH BAO: {n} pixel khong chia het {PIXELS_PER_IMG}; bo phan du")
    n_img = n // PIXELS_PER_IMG
    arr = array("H", (int(t, 16) & 0xFFFF for t in toks[:n_img * PIXELS_PER_IMG]))
    if sys.byteorder == "big":
        arr.byteswap()
    with open(out_bin, "wb") as f:
        arr.tofile(f)
    print(f"images.bin: {n_img} anh, {n_img * PIXELS_PER_IMG * 2} byte")
    return n_img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weight_EEGNet_Q88.mem")
    ap.add_argument("--images", default="Input_EEGNet_Q88_newscale_total.mem")
    ap.add_argument("--labels", default="Label_EEGNet_total.mem")
    ap.add_argument("--swap-lanes", action="store_true",
                    help="dao 4 nhom hex moi dong weight (dung voi weight_EEGNet_Q88_new.mem)")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()

    conv_weights(a.weights, a.swap_lanes, f"{a.out_dir}/weights.h")
    n_lab = conv_labels(a.labels, f"{a.out_dir}/labels.h")
    n_img = conv_images(a.images, f"{a.out_dir}/images.bin")
    if n_img != n_lab:
        print(f"CANH BAO: so anh ({n_img}) != so label ({n_lab})")
    print("\nNap anh vao DDR (xsdb, sau khi PS da init DDR / chay FSBL):")
    print("  connect; targets -set -nocase -filter {name =~ \"*A53*#0\"}")
    print("  dow -data images.bin 0x10000000")


if __name__ == "__main__":
    main()
