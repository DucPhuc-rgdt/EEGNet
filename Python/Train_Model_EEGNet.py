# """
# TrainModel.py - Train EEGNet (theo Description.txt) va xuat weight ra weight_EEGNet.txt

# Model (khong bias, khong BatchNorm, khong Dropout):
#   Input        : 64 x 240 x 1
#   L0 Conv2D    : 4 filter (1,40), same,  LeakyReLU(0.6)   -> 64x240x4   (160 params)
#   L1 DepthConv : (64,1), depth_multiplier=2, valid, LeakyReLU(0.5) -> 1x240x8 (512)
#   AvgPool      : (1,3), valid                              -> 1x80x8
#   L2 SepConv   : depthwise (1,16) same + pointwise 1x1 (8->8), LeakyReLU(0.4) -> 1x80x8 (192)
#   AvgPool      : (1,8), valid                              -> 1x10x8
#   Flatten (80) -> Dense 2 (160 params) -> softmax
#   Tong: 1024 params

# Dinh dang file weight_EEGNet.txt (float, moi dong 1 filter / 1 neuron):
#   #LAYER <id> <ten> filters=<so filter> taps=<so tap>
#   f<k>: w0 w1 w2 ...
# Thu tu tap trung voi Controller_Spec.md:
#   L0   : f = filter 0..3,  tap k = 0..39 (cot)
#   L1   : f = e = 2*c + h,  tap k = 0..63 (hang), c = ma tran input 0..3, h = 0..1
#   L2.1 : f = e = kenh 0..7, tap k = 0..15
#   L2.2 : f = e = kernel 0..7, tap c = 0..7 (kenh input)
#   Dense: f = neuron j 0..1, tap = 0..79 theo flatten Keras (idx = p*8 + e)
# """
# import os
# import numpy as np
# import tensorflow as tf
# from tensorflow.keras import layers, models, callbacks

# # ------------------------------------------------------------------
# # Cau hinh
# # ------------------------------------------------------------------
# TRAIN_FILE  = "train_data_EEGNet.npz"
# TEST_FILE   = "test_data_EEGNet.npz"
# WEIGHT_FILE = "./Weight/weight_EEGNet.txt"
# MODEL_FILE  = "./Weight/EEGNet.weights.h5"

# N_CHAN, N_SAMP, N_CLASS = 64, 240, 2
# EPOCHS      = 200
# BATCH_SIZE  = 32
# LR          = 1e-3
# VAL_RATIO   = 0.1
# SEED        = 42

# X_KEYS = ["x", "X", "data", "x_train", "X_train", "x_test", "X_test", "train_data", "test_data"]
# Y_KEYS = ["y", "Y", "labels", "label", "y_train", "Y_train", "y_test", "Y_test", "train_labels", "test_labels"]


# # ------------------------------------------------------------------
# # Doc du lieu
# # ------------------------------------------------------------------
# def _pick(npz, keys, what):
#     for k in keys:
#         if k in npz.files:
#             return npz[k]
#     raise KeyError(f"Khong tim thay key cho {what}. Cac key trong file: {npz.files}. "
#                    f"Hay sua X_KEYS / Y_KEYS trong TrainModel.py")


# def _to_nchw1(x):
#     """Dua x ve shape (N, 64, 240, 1)."""
#     x = np.asarray(x, dtype=np.float32)
#     if x.ndim == 4 and x.shape[-1] == 1 and x.shape[1:3] == (N_CHAN, N_SAMP):
#         return x
#     if x.ndim == 4 and x.shape[1] == 1:                       # (N,1,64,240)
#         x = x[:, 0]
#     if x.ndim == 4 and x.shape[-1] == 1:                      # (N,240,64,1)
#         x = x[..., 0]
#     if x.ndim == 3 and x.shape[1:] == (N_SAMP, N_CHAN):       # (N,240,64) -> (N,64,240)
#         x = np.transpose(x, (0, 2, 1))
#     if x.ndim == 3 and x.shape[1:] == (N_CHAN, N_SAMP):
#         return x[..., None]
#     raise ValueError(f"Shape input {x.shape} khong khop (N,{N_CHAN},{N_SAMP})")


# def _to_label(y):
#     y = np.asarray(y)
#     if y.ndim > 1 and y.shape[-1] > 1:                        # one-hot
#         y = np.argmax(y, axis=-1)
#     y = y.reshape(-1).astype(np.int32)
#     if y.min() == 1 and y.max() == N_CLASS:                   # nhan 1..2 -> 0..1
#         y = y - 1
#     return y


# def load(path):
#     d = np.load(path, allow_pickle=True)
#     x = _to_nchw1(_pick(d, X_KEYS, "du lieu"))
#     y = _to_label(_pick(d, Y_KEYS, "nhan"))
#     assert len(x) == len(y), "So mau x va y khong khop"
#     return x, y


# # ------------------------------------------------------------------
# # Model
# # ------------------------------------------------------------------
# def build_model():
#     inp = layers.Input(shape=(N_CHAN, N_SAMP, 1))

#     x = layers.Conv2D(4, (1, 40), padding="same", use_bias=False, name="conv2d")(inp)
#     x = layers.LeakyReLU(0.6)(x)

#     x = layers.DepthwiseConv2D((N_CHAN, 1), depth_multiplier=2, padding="valid",
#                                use_bias=False, name="depthconv")(x)
#     x = layers.LeakyReLU(0.5)(x)
#     x = layers.AveragePooling2D((1, 3), padding="valid")(x)

#     x = layers.SeparableConv2D(8, (1, 16), padding="same", use_bias=False, name="sepconv")(x)
#     x = layers.LeakyReLU(0.4)(x)
#     x = layers.AveragePooling2D((1, 8), padding="valid")(x)

#     x = layers.Flatten()(x)                                   # idx = p*8 + e
#     out = layers.Dense(N_CLASS, use_bias=False, activation="softmax", name="dense")(x)
#     return models.Model(inp, out, name="EEGNet")


# # ------------------------------------------------------------------
# # Xuat weight
# # ------------------------------------------------------------------
# def _write_layer(f, lid, name, rows):
#     rows = np.asarray(rows, dtype=np.float64)
#     f.write(f"#LAYER {lid} {name} filters={rows.shape[0]} taps={rows.shape[1]}\n")
#     for k, r in enumerate(rows):
#         f.write(f"f{k}: " + " ".join(f"{v:.8f}" for v in r) + "\n")


# def export_weights(model, path):
#     w0 = model.get_layer("conv2d").get_weights()[0]           # (1,40,1,4)
#     w1 = model.get_layer("depthconv").get_weights()[0]        # (64,1,4,2)
#     dw, pw = model.get_layer("sepconv").get_weights()         # (1,16,8,1), (1,1,8,8)
#     wd = model.get_layer("dense").get_weights()[0]            # (80,2)

#     l0 = [w0[0, :, 0, f] for f in range(4)]
#     l1 = [w1[:, 0, e // 2, e % 2] for e in range(8)]          # e = 2*c + h
#     l21 = [dw[0, :, e, 0] for e in range(8)]
#     l22 = [pw[0, 0, :, e] for e in range(8)]                  # kernel e: w_e[c]
#     ld = [wd[:, j] for j in range(2)]

#     with open(path, "w") as f:
#         _write_layer(f, 0, "conv2d", l0)
#         _write_layer(f, 1, "depthconv", l1)
#         _write_layer(f, 2, "sepconv_depthwise", l21)
#         _write_layer(f, 3, "sepconv_pointwise", l22)
#         _write_layer(f, 4, "dense", ld)

#     allw = np.concatenate([np.ravel(a) for a in (l0, l1, l21, l22, ld)])
#     print(f"Da luu weight -> {path}  ({allw.size} weight, tong params = 1024 ?)")
#     print(f"  min = {allw.min():.4f}, max = {allw.max():.4f}  (Q8.8 bieu dien duoc [-128, 127.996])")


# # ------------------------------------------------------------------
# # Main
# # ------------------------------------------------------------------
# def main():
#     tf.keras.utils.set_random_seed(SEED)

#     x_train, y_train = load(TRAIN_FILE)
#     x_test, y_test = load(TEST_FILE)
#     print(f"Train: {x_train.shape}, nhan {np.bincount(y_train)} | Test: {x_test.shape}, nhan {np.bincount(y_test)}")
#     print(f"Khoang gia tri input: [{x_train.min():.3f}, {x_train.max():.3f}] (phai nam trong Q8.8)")

#     # Tach validation tu train
#     idx = np.random.RandomState(SEED).permutation(len(x_train))
#     n_val = int(len(idx) * VAL_RATIO)
#     va, tr = idx[:n_val], idx[n_val:]

#     model = build_model()
#     model.summary()
#     assert model.count_params() == 1024, f"Params = {model.count_params()}, mong doi 1024"

#     model.compile(optimizer=tf.keras.optimizers.Adam(LR),
#                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])

#     cbs = [callbacks.ModelCheckpoint(MODEL_FILE, monitor="val_accuracy", mode="max",
#                                      save_best_only=True, save_weights_only=True)]
#     model.fit(x_train[tr], y_train[tr], validation_data=(x_train[va], y_train[va]),
#               epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cbs, verbose=2)

#     model.load_weights(MODEL_FILE)                            # weight tot nhat theo val_accuracy
#     loss, acc = model.evaluate(x_test, y_test, verbose=0)
#     print(f"Test loss = {loss:.4f}, Test accuracy = {acc*100:.2f}%")

#     export_weights(model, WEIGHT_FILE)


# if __name__ == "__main__":
#     main()

"""
TrainModel.py - Train EEGNet (theo Description.txt), chay NUM_RUNS lan, chon model co test accuracy cao nhat,
xuat weight ra weight_EEGNet.txt va gia tri 2 node Dense (truoc softmax) ra Result_Dense.txt

Model (khong bias, khong BatchNorm, khong Dropout):
  Input        : 64 x 240 x 1
  L0 Conv2D    : 4 filter (1,40), same,  LeakyReLU(0.6)   -> 64x240x4   (160 params)
  L1 DepthConv : (64,1), depth_multiplier=2, valid, LeakyReLU(0.5) -> 1x240x8 (512)
  AvgPool      : (1,3), valid                              -> 1x80x8
  L2 SepConv   : depthwise (1,16) same + pointwise 1x1 (8->8), LeakyReLU(0.4) -> 1x80x8 (192)
  AvgPool      : (1,8), valid                              -> 1x10x8
  Flatten (80) -> Dense 2 (160 params) -> softmax
  Tong: 1024 params

Dinh dang file weight_EEGNet.txt (float, moi dong 1 filter / 1 neuron):
  #LAYER <id> <ten> filters=<so filter> taps=<so tap>
  f<k>: w0 w1 w2 ...
Thu tu filter/tap theo Controller_Spec.md:
  L0   : f = filter 0..3,  tap k = 0..39 (cot)
  L1   : f = e = 2*c + h,  tap k = 0..63 (hang), c = ma tran input 0..3, h = 0..1
  L2.1 : f = e = kenh 0..7, tap k = 0..15
  L2.2 : f = e = kernel 0..7, tap c = 0..7 (kenh input)
  Dense: f = neuron j 0..1, tap = 0..79 theo flatten Keras (idx = p*8 + e)

DAO TAP: trong tung nhom 4 tap lien tiep (1 tu 64 bit) thu tu bi dao: A_B_C_D -> D_C_B_A
  (giong cach doi weight_EEGNet_Q88.mem -> weight_EEGNet_Q88_new.mem). Thu tu cac nhom 4 tap va thu tu
  filter giu nguyen. VD L0 filter 0: tap 3 2 1 0 | 7 6 5 4 | ... | 39 38 37 36
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# ------------------------------------------------------------------
# Cau hinh
# ------------------------------------------------------------------

TRAIN_FILE  = "train_data_newscale.npz"
TEST_FILE   = "test_data_newscale.npz"
WEIGHT_FILE = "./Weight_newscale/weight_EEGNet.txt"
RESULT_FILE = "./Weight_newscale/Result_Dense.txt"          # gia tri 2 node Dense cua tung mau test
MODEL_FILE  = "./Weight_newscale/EEGNet.weights.h5"         # weight cua model tot nhat
TMP_FILE    = "./Weight_newscale/_run_tmp.weights.h5"       # checkpoint tam cua tung lan chay

NUM_RUNS    = 1          # so lan train (moi lan seed khac nhau), chon model co test acc cao nhat

# Dinh dang fixed point Q<INT_BITS>.<FRAC_BITS> (bit dau tinh la bit dau) - mac dinh Q8.8
INT_BITS    = 8
FRAC_BITS   = 8
TOTAL_BITS  = INT_BITS + FRAC_BITS
Q_MIN       = -(1 << (TOTAL_BITS - 1))
Q_MAX       = (1 << (TOTAL_BITS - 1)) - 1
Q_SCALE     = float(1 << FRAC_BITS)

N_CHAN, N_SAMP, N_CLASS = 64, 240, 2
EPOCHS      = 200
BATCH_SIZE  = 32
LR          = 1e-3
VAL_RATIO   = 0.1
SEED        = 58

X_KEYS = ["x", "X", "data", "x_train", "X_train", "x_test", "X_test", "train_data", "test_data"]
Y_KEYS = ["y", "Y", "labels", "label", "y_train", "Y_train", "y_test", "Y_test", "train_labels", "test_labels"]


# ------------------------------------------------------------------
# Doc du lieu
# ------------------------------------------------------------------
def _pick(npz, keys, what):
    for k in keys:
        if k in npz.files:
            return npz[k]
    raise KeyError(f"Khong tim thay key cho {what}. Cac key trong file: {npz.files}. "
                   f"Hay sua X_KEYS / Y_KEYS trong TrainModel.py")


def _to_nchw1(x):
    """Dua x ve shape (N, 64, 240, 1)."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 4 and x.shape[-1] == 1 and x.shape[1:3] == (N_CHAN, N_SAMP):
        return x
    if x.ndim == 4 and x.shape[1] == 1:                       # (N,1,64,240)
        x = x[:, 0]
    if x.ndim == 4 and x.shape[-1] == 1:                      # (N,240,64,1)
        x = x[..., 0]
    if x.ndim == 3 and x.shape[1:] == (N_SAMP, N_CHAN):       # (N,240,64) -> (N,64,240)
        x = np.transpose(x, (0, 2, 1))
    if x.ndim == 3 and x.shape[1:] == (N_CHAN, N_SAMP):
        return x[..., None]
    raise ValueError(f"Shape input {x.shape} khong khop (N,{N_CHAN},{N_SAMP})")


def _to_label(y):
    y = np.asarray(y)
    if y.ndim > 1 and y.shape[-1] > 1:                        # one-hot
        y = np.argmax(y, axis=-1)
    y = y.reshape(-1).astype(np.int32)
    if y.min() == 1 and y.max() == N_CLASS:                   # nhan 1..2 -> 0..1
        y = y - 1
    return y


def load(path):
    d = np.load(path, allow_pickle=True)
    x = _to_nchw1(_pick(d, X_KEYS, "du lieu"))
    y = _to_label(_pick(d, Y_KEYS, "nhan"))
    assert len(x) == len(y), "So mau x va y khong khop"
    return x, y


# ------------------------------------------------------------------
# Model
# ------------------------------------------------------------------
def build_model():
    inp = layers.Input(shape=(N_CHAN, N_SAMP, 1))

    x = layers.Conv2D(4, (1, 40), padding="same", use_bias=False, name="conv2d")(inp)
    x = layers.LeakyReLU(0.6)(x)

    x = layers.DepthwiseConv2D((N_CHAN, 1), depth_multiplier=2, padding="valid",
                               use_bias=False, name="depthconv")(x)
    x = layers.LeakyReLU(0.5)(x)
    x = layers.AveragePooling2D((1, 3), padding="valid")(x)

    x = layers.SeparableConv2D(8, (1, 16), padding="same", use_bias=False, name="sepconv")(x)
    x = layers.LeakyReLU(0.4)(x)
    x = layers.AveragePooling2D((1, 8), padding="valid")(x)

    x = layers.Flatten()(x)                                   # idx = p*8 + e
    logits = layers.Dense(N_CLASS, use_bias=False, name="dense")(x)   # dau ra Dense (truoc softmax)
    out = layers.Softmax(name="softmax")(logits)
    return models.Model(inp, out, name="EEGNet")


# ------------------------------------------------------------------
# Xuat weight
# ------------------------------------------------------------------
def _rev4(row):
    """Dao thu tu trong tung nhom 4 tap lien tiep: A_B_C_D -> D_C_B_A."""
    row = np.asarray(row)
    assert row.size % 4 == 0, f"So tap {row.size} khong chia het cho 4"
    return row.reshape(-1, 4)[:, ::-1].reshape(-1)


def _write_layer(f, lid, name, rows):
    rows = np.asarray([_rev4(r) for r in rows], dtype=np.float64)
    f.write(f"#LAYER {lid} {name} filters={rows.shape[0]} taps={rows.shape[1]}\n")
    for k, r in enumerate(rows):
        f.write(f"f{k}: " + " ".join(f"{v:.8f}" for v in r) + "\n")


def export_weights(model, path):
    w0 = model.get_layer("conv2d").get_weights()[0]           # (1,40,1,4)
    w1 = model.get_layer("depthconv").get_weights()[0]        # (64,1,4,2)
    dw, pw = model.get_layer("sepconv").get_weights()         # (1,16,8,1), (1,1,8,8)
    wd = model.get_layer("dense").get_weights()[0]            # (80,2)

    l0 = [w0[0, :, 0, f] for f in range(4)]
    l1 = [w1[:, 0, e // 2, e % 2] for e in range(8)]          # e = 2*c + h
    l21 = [dw[0, :, e, 0] for e in range(8)]
    l22 = [pw[0, 0, :, e] for e in range(8)]                  # kernel e: w_e[c]
    ld = [wd[:, j] for j in range(2)]

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        _write_layer(f, 0, "conv2d", l0)
        _write_layer(f, 1, "depthconv", l1)
        _write_layer(f, 2, "sepconv_depthwise", l21)
        _write_layer(f, 3, "sepconv_pointwise", l22)
        _write_layer(f, 4, "dense", ld)

    allw = np.concatenate([np.ravel(a) for a in (l0, l1, l21, l22, ld)])
    print(f"Da luu weight -> {path}  ({allw.size} weight, tong params = 1024 ?)")
    print(f"  min = {allw.min():.4f}, max = {allw.max():.4f}  "
          f"(Q{INT_BITS}.{FRAC_BITS} bieu dien duoc [{Q_MIN / Q_SCALE}, {Q_MAX / Q_SCALE:.6f}])")


# ------------------------------------------------------------------
# Xuat gia tri 2 node Dense (truoc softmax) cua test_data, de doi chieu result_sf0 / result_sf1
# ------------------------------------------------------------------
def to_q(v):
    """float -> so nguyen fixed point Q(INT_BITS).(FRAC_BITS), lam tron + bao hoa."""
    return int(min(max(np.rint(v * Q_SCALE), Q_MIN), Q_MAX))


def export_dense_result(model, x, y, path):
    logit_model = models.Model(model.input, model.get_layer("dense").output)
    logits = logit_model.predict(x, batch_size=64, verbose=0)         # (N, 2)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n_ok = 0
    with open(path, "w") as f:
        f.write(f"# Dense output (truoc softmax) cua test_data, dinh dang Q{INT_BITS}.{FRAC_BITS}\n")
        f.write("# label_pred = (dense0 < dense1), giong phan cung: label = result_sf0 < result_sf1\n")
        for i, (l0, l1) in enumerate(logits):
            pred = int(l0 < l1)
            n_ok += int(pred == int(y[i]))
            f.write("======\n")
            f.write(f"Input {i} | label_true = {int(y[i])} | label_pred = {pred}\n")
            f.write(f"dense0 = {l0:.8f} | Q = {to_q(l0)}\n")
            f.write(f"dense1 = {l1:.8f} | Q = {to_q(l1)}\n")
        f.write("======\n")
    print(f"Da luu Dense result -> {path}  ({len(logits)} mau, acc theo logit = {n_ok / len(logits) * 100:.2f}%)")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    x_train, y_train = load(TRAIN_FILE)
    x_test, y_test = load(TEST_FILE)
    print(f"Train: {x_train.shape}, nhan {np.bincount(y_train)} | Test: {x_test.shape}, nhan {np.bincount(y_test)}")
    print(f"Khoang gia tri input: [{x_train.min():.3f}, {x_train.max():.3f}] (phai nam trong Q{INT_BITS}.{FRAC_BITS})")

    os.makedirs(os.path.dirname(MODEL_FILE) or ".", exist_ok=True)

    best_acc, best_run, best_weights = -1.0, -1, None
    accs = []

    for run in range(NUM_RUNS):
        seed = SEED + run
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)

        # Tach validation tu train (moi lan 1 hoan vi khac)
        idx = np.random.RandomState(seed).permutation(len(x_train))
        n_val = int(len(idx) * VAL_RATIO)
        va, tr = idx[:n_val], idx[n_val:]

        model = build_model()
        if run == 0:
            model.summary()
        assert model.count_params() == 1024, f"Params = {model.count_params()}, mong doi 1024"

        model.compile(optimizer=tf.keras.optimizers.Adam(LR),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])

        cbs = [callbacks.ModelCheckpoint(TMP_FILE, monitor="val_accuracy", mode="max",
                                         save_best_only=True, save_weights_only=True)]
        model.fit(x_train[tr], y_train[tr], validation_data=(x_train[va], y_train[va]),
                  epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=cbs, verbose=2)

        model.load_weights(TMP_FILE)                          # weight tot nhat theo val_accuracy cua lan chay nay
        loss, acc = model.evaluate(x_test, y_test, verbose=0)
        accs.append(acc)
        print(f"Run {run + 1}/{NUM_RUNS} (seed {seed}): test loss = {loss:.4f}, test acc = {acc * 100:.2f}%")

        if acc > best_acc:
            best_acc, best_run, best_weights = acc, run, model.get_weights()

    if os.path.exists(TMP_FILE):
        os.remove(TMP_FILE)

    print("-" * 50)
    print("Test acc cac lan chay: " + ", ".join(f"{a * 100:.2f}%" for a in accs))
    print(f"Model tot nhat: Run {best_run + 1} (seed {SEED + best_run}), test acc = {best_acc * 100:.2f}%")

    # Nap lai weight tot nhat roi xuat -> weight_EEGNet.txt va Result_Dense.txt luon tu cung 1 model
    model.set_weights(best_weights)
    model.save_weights(MODEL_FILE)
    export_weights(model, WEIGHT_FILE)
    export_dense_result(model, x_test, y_test, RESULT_FILE)


if __name__ == "__main__":
    main()