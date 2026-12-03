"""Extract_Input.py - trich xuat mot khoang mau tu test_data_EEGNet.npz.

Sua START_INDEX / END_INDEX de chon khoang mau (lay ca hai dau, tinh tu 0).

Xuat 2 file:
  1) OUTPUT_TXT : du lieu goc trong .npz (so thuc, x_k). Dinh dang: '#LAYER 0 input' + 64 hang,
                  moi hang 240 gia tri. Thu tu doc phang = r*240 + c.
  2) OUTPUT_MEM : so fixed-point Q(DATA_WIDTH-FRAC_BITS).FRAC_BITS, bu 2, hex, 1 gia tri / dong,
                  thu tu r*240 + c (15360 dong / mau) -> $readmemh trong testbench.
                  q = clip(round(x_k * 2^FRAC_BITS), -2^(W-1), 2^(W-1)-1)

Luu y: neu xuat nhieu mau, cac mau noi tiep nhau trong .mem (moi mau 15360 dong, co dong
comment '//' o dau mau). Testbench hien tai chi doc 15360 dong dau (= mau START_INDEX).
"""
import numpy as np

# ----------------------------------------------------------------------
# Cau hinh
# ----------------------------------------------------------------------
START_INDEX = 500
END_INDEX   = 944          # lay ca hai dau

INPUT_FILE  = "test_data_newscale.npz"
OUTPUT_TXT  = "Input_EEGNet_newscale_500to944.txt"
OUTPUT_MEM  = "Input_EEGNet_Q88_newscale_500to944.mem"
OUTPUT_LABEL_MEM = "Label_EEGNet_500to944.mem"

DATA_WIDTH  = 16           # so bit cua 1 gia tri
FRAC_BITS   = 8            # so bit phan thap phan (8 -> Q8.8)

# ----------------------------------------------------------------------
Q_MAX = (1 << (DATA_WIDTH - 1)) - 1
Q_MIN = -(1 << (DATA_WIDTH - 1))
HEX_DIGITS = (DATA_WIDTH + 3) // 4
MASK = (1 << DATA_WIDTH) - 1


def to_fixed(x):
    """float -> int fixed-point (lam tron nua ra xa 0), clip ve [Q_MIN, Q_MAX].
    Tra ve (q, so_phan_tu_bi_clip)."""
    scaled = x * (1 << FRAC_BITS)
    q = np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)
    n_clip = int(((q > Q_MAX) | (q < Q_MIN)).sum())
    return np.clip(q, Q_MIN, Q_MAX).astype(np.int64), n_clip


d = np.load(INPUT_FILE)
X = d["X"]
y = d["y"]
subjects = d["subject"]

if START_INDEX < 0 or END_INDEX < START_INDEX or END_INDEX >= len(X):
    raise ValueError(
        f"Khoang chi so khong hop le: {START_INDEX}..{END_INDEX}; "
        f"file co {len(X)} mau (chi so 0..{len(X) - 1})."
    )

total_clip = 0
max_abs = 0.0

with open(OUTPUT_TXT, "w", encoding="utf-8") as ftxt, \
     open(OUTPUT_MEM, "w", encoding="utf-8") as fmem, \
     open(OUTPUT_LABEL_MEM, "w", encoding="utf-8") as flabel:
    for idx in range(START_INDEX, END_INDEX + 1):
        x = X[idx].astype(np.float64)  # (64, 240)
        assert x.shape == (64, 240)
        max_abs = max(max_abs, float(np.abs(x).max()))

        header = (f"sample_index={idx} label={int(y[idx])} "
                  f"subject={int(subjects[idx])} shape=64x240")

        # ---- .txt: du lieu goc
        if idx > START_INDEX:
            ftxt.write("\n")
        ftxt.write(f"# {header}\n")
        ftxt.write("#LAYER 0 input\n")
        for r in range(64):
            values = " ".join(
                repr(float(v)) if v != int(v) else str(int(v)) for v in x[r]
            )
            ftxt.write(f"{values}\n")

        # ---- .mem: Q fixed-point, thu tu r*240 + c
        q, n_clip = to_fixed(x)
        total_clip += n_clip
        fmem.write(f"// {header}\n")
        for v in q.reshape(-1):
            fmem.write(f"{int(v) & MASK:0{HEX_DIGITS}X}\n")

        # ---- label: mot gia tri (0/1) cho moi sample, cung thu tu voi input
        flabel.write(f"{int(y[idx])}\n")

n_sample = END_INDEX - START_INDEX + 1
print(f"Da ghi {n_sample} mau ({START_INDEX}..{END_INDEX}):")
print(f"  {OUTPUT_TXT} : du lieu goc (so thuc)")
print(f"  {OUTPUT_MEM} : Q{DATA_WIDTH - FRAC_BITS}.{FRAC_BITS} hex, {n_sample * 64 * 240} dong")
print(f"  {OUTPUT_LABEL_MEM} : label cua {n_sample} mau, 1 gia tri / dong")
print(f"  max|x| = {max_abs:.4f}  (gioi han Q: {Q_MAX / (1 << FRAC_BITS):.4f})")
if total_clip:
    print(f"  [WARN] {total_clip} gia tri bi clip -> giam SCALE trong Get_Data_for_EEGNet.py")
else:
    print("  Khong co gia tri nao bi clip.")
