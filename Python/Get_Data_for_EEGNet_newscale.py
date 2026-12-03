"""
Đọc PhysioNet EEG Motor Movement/Imagery (EEGBCI) S1..S109 và xuất ra 2 file npz:
    train_data.npz : S1  - S84  (84 subjects)
    test_data.npz  : S85 - S109, loại {88, 92, 100, 104} (21 subjects)

Mỗi file chứa:
    X       : float32 (N, 64, 240)   [trial x channel x sample] (đơn vị µV nếu SCALE = 1e6)
    y       : int64   (N,)           0 = left fist (T1), 1 = right fist (T2)
    subject : int16   (N,)           số thứ tự subject (1..105), dùng để kiểm tra không rò rỉ giữa train/test

Cách lấy trial:
    - Chỉ dùng các run MOTOR IMAGERY trái/phải: run 4, 8, 12
      (run 6, 10, 14 là imagery hai tay / hai chân -> không dùng)
    - Mỗi annotation T1/T2 -> cắt WINDOW = 240 mẫu (1.5 s @160 Hz) tính từ thời điểm bắt đầu sự kiện
    - T0 (nghỉ) bị bỏ
Yêu cầu: pip install mne numpy
"""

import os
import numpy as np
import mne

# ----------------------------------------------------------------------
# Cấu hình
# ----------------------------------------------------------------------
DATA_DIR = r"..\MI-BMINet\PhysioNet_Dataset\dataset\MNE-eegbci-data\files\eegmmidb\1.0.0"
OUT_DIR  = r"."

EXCLUDE_SUBJECTS = {88, 92, 100, 104}   # loại bỏ (sfreq / annotation bất thường)

TRAIN_SUBJECTS = [s for s in range(1, 85)   if s not in EXCLUDE_SUBJECTS]   # S1  .. S84
TEST_SUBJECTS  = [s for s in range(85, 110) if s not in EXCLUDE_SUBJECTS]   # S85 .. S109 (bỏ 88, 92, 100, 104)

RUNS       = [4, 8, 12]           # motor imagery: left fist vs right fist
LABEL_MAP  = {"T1": 0, "T2": 1}   # T0 (nghỉ) bỏ qua
SFREQ      = 160                  # Hz (chuẩn của dataset)
WINDOW     = 240                  # số mẫu mỗi trial (khớp Input 64 x 240 trong Description.txt)
N_CHANNELS = 64
SCALE      = 1.25e5                # V -> x_k = x_V * K
                                  # Q8.8: x_fixed = round(x_k * 256) = µV * 64  (1 µV = 64 LSB)
                                  # Điều kiện không tràn Q8.8: |x_k| < 128  <=>  |µV| < 512
Q_LIMIT    = 128.0                # giới hạn |x_k| của Q8.8 (2^(16-8-1))


# ----------------------------------------------------------------------
def load_subject(subj):
    """Trả về (X, y) của 1 subject; X: (n, 64, WINDOW), y: (n,)."""
    sdir = os.path.join(DATA_DIR, f"S{subj:03d}")
    X_list, y_list = [], []

    for run in RUNS:
        path = os.path.join(sdir, f"S{subj:03d}R{run:02d}.edf")
        if not os.path.isfile(path):
            print(f"  [WARN] thiếu file: {path}")
            continue

        raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")

        # Một số subject có sfreq khác 160 Hz -> resample về 160 Hz
        if int(round(raw.info["sfreq"])) != SFREQ:
            print(f"  [INFO] S{subj:03d}R{run:02d}: sfreq={raw.info['sfreq']} -> resample {SFREQ}")
            raw.resample(SFREQ, verbose="ERROR")

        if len(raw.ch_names) != N_CHANNELS:
            print(f"  [WARN] {path}: {len(raw.ch_names)} kênh (cần {N_CHANNELS}) -> bỏ run")
            continue

        data = raw.get_data()                       # (64, T), đơn vị Volt
        n_samples = data.shape[1]
        sfreq = raw.info["sfreq"]

        for desc, onset in zip(raw.annotations.description, raw.annotations.onset):
            if desc not in LABEL_MAP:
                continue
            start = int(round(onset * sfreq))
            if start + WINDOW > n_samples:
                continue                            # trial bị cụt cuối file
            X_list.append(data[:, start:start + WINDOW])
            y_list.append(LABEL_MAP[desc])

    if not X_list:
        return np.empty((0, N_CHANNELS, WINDOW), np.float32), np.empty((0,), np.int64)

    X = (np.stack(X_list) * SCALE).astype(np.float32)
    y = np.asarray(y_list, dtype=np.int64)
    return X, y


def build_split(subjects, out_name):
    X_all, y_all, s_all = [], [], []
    for subj in subjects:
        X, y = load_subject(subj)
        print(f"S{subj:03d}: {len(y)} trials")
        if len(y) == 0:
            continue
        X_all.append(X)
        y_all.append(y)
        s_all.append(np.full(len(y), subj, dtype=np.int16))

    X_all = np.concatenate(X_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)
    s_all = np.concatenate(s_all, axis=0)

    # Kiểm tra dải: số mẫu vượt giới hạn Q8.8 (sẽ bị clip khi xuất .mem)
    abs_max = float(np.abs(X_all).max())
    n_over  = int((np.abs(X_all) >= Q_LIMIT).sum())
    print(f"    max|x_k| = {abs_max:.3f} (giới hạn {Q_LIMIT}), "
          f"số mẫu vượt giới hạn = {n_over} / {X_all.size}")
    if n_over > 0:
        print(f"    [WARN] có mẫu vượt dải Q8.8 -> giảm SCALE (vd 1.25e5) hoặc xử lý clip")

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, out_name)
    np.savez(out_path, X=X_all, y=y_all, subject=s_all)
    print(f"==> {out_path}: X{X_all.shape}, y{y_all.shape}, "
          f"class0={int((y_all == 0).sum())}, class1={int((y_all == 1).sum())}, "
          f"subjects={len(np.unique(s_all))}\n")


if __name__ == "__main__":
    build_split(TRAIN_SUBJECTS, "train_data_newscale.npz")
    build_split(TEST_SUBJECTS,  "test_data_newscale.npz")