"""
CIFAR-10 CNN image classification training script.

Features:
1. Load CIFAR-10 from `keras.datasets` and normalize pixels to [0, 1].
2. Build a configurable CNN with Conv2D, MaxPool, BatchNorm, Dropout, ReLU, and Softmax.
3. Train and report test accuracy, confusion matrix, and classification report.
4. Support optimizer comparison, learning-rate tuning, filter settings, regularization, and augmentation.

Example:
python train.py --epochs 15 --batch-size 64 --optimizer adam --compare-optimizers sgd rmsprop
"""

import argparse
import os
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from sklearn.metrics import classification_report, confusion_matrix


# 闄嶄綆鏃ュ織鍐椾綑
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
tf.get_logger().setLevel("ERROR")
tf.autograph.set_verbosity(0)


SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


# CIFAR-10 甯搁噺
NUM_CLASSES = 10
INPUT_SHAPE = (32, 32, 3)
CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


@dataclass
class TrainConfig:
    epochs: int = 15
    batch_size: int = 64
    learning_rate: float = 1e-3
    optimizer: str = "adam"
    compare_optimizers: Sequence[str] = ()
    dropout: float = 0.5
    filters: Sequence[int] = (32, 64, 128)
    data_augmentation: bool = False
    conv_dropout: float = 0.0
    l2_reg: float = 0.0
    lr_reduce: bool = True


def _is_gpu_copy_error(exc: Exception) -> bool:
    """鍒ゆ柇鏄惁涓?GPU 鎷疯礉鐩稿叧閿欒銆?""
    msg = str(exc).lower()
    keywords = [
        "dst tensor is not initialized",
        "failed copying input tensor",
        "failed to copy from gpu",
        "_eagerconst",
    ]
    return any(k in msg for k in keywords)


def _reset_gpu_state():
    """娓呯悊 Keras 浼氳瘽骞堕噸鏂板紑鍚樉瀛樻寜闇€鍒嗛厤锛屽敖閲忛噴鏀?GPU 鍗犵敤銆?""
    K.clear_session()
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            # 鑻ラ噸缃け璐ワ紝缁х画娴佺▼锛岄伩鍏嶅啀娆′腑鏂?            pass


def load_data():
    """鍔犺浇 CIFAR-10 骞舵爣鍑嗗寲鍒?[0, 1]锛屾墜鍔ㄦ墦涔辫缁?娴嬭瘯闆嗐€?""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    y_train = y_train.reshape(-1)
    y_test = y_test.reshape(-1)

    # 鎵嬪姩鎵撲贡锛岄伩鍏?validation_split 鎴彇椤哄簭鏁版嵁瀵艰嚧鍋忓樊
    train_idx = np.random.permutation(len(x_train))
    test_idx = np.random.permutation(len(x_test))
    x_train, y_train = x_train[train_idx], y_train[train_idx]
    x_test, y_test = x_test[test_idx], y_test[test_idx]
    return (x_train, y_train), (x_test, y_test)


def build_model(
    num_classes: int = NUM_CLASSES,
    input_shape: Sequence[int] = INPUT_SHAPE,
    filters: Sequence[int] = (32, 64, 128),
    dropout: float = 0.5,
    data_augmentation: bool = False,
    conv_dropout: float = 0.0,
    l2_reg: float = 0.0,
) -> tf.keras.Model:
    """鏋勫缓 CIFAR-10 CNN 妯″瀷銆?""
    keras = tf.keras
    model = keras.Sequential(name="cifar10_cnn")

    if data_augmentation:
        model.add(keras.layers.RandomFlip("horizontal"))
        model.add(keras.layers.RandomRotation(0.05))
        model.add(keras.layers.RandomContrast(0.1))

    reg = keras.regularizers.l2(l2_reg) if l2_reg > 0 else None

    for idx, f in enumerate(filters):
        if idx == 0:
            model.add(
                keras.layers.Conv2D(
                    f,
                    (3, 3),
                    padding="same",
                    input_shape=input_shape,
                    kernel_regularizer=reg,
                )
            )
        else:
            model.add(
                keras.layers.Conv2D(
                    f,
                    (3, 3),
                    padding="same",
                    kernel_regularizer=reg,
                )
            )
        model.add(keras.layers.BatchNormalization())
        model.add(keras.layers.ReLU())
        model.add(
            keras.layers.Conv2D(
                f,
                (3, 3),
                padding="same",
                kernel_regularizer=reg,
            )
        )
        model.add(keras.layers.BatchNormalization())
        model.add(keras.layers.ReLU())
        model.add(keras.layers.MaxPooling2D((2, 2)))
        if conv_dropout > 0:
            model.add(keras.layers.Dropout(conv_dropout))

    model.add(keras.layers.Flatten())
    model.add(keras.layers.Dense(256, activation="relu", kernel_regularizer=reg))
    model.add(keras.layers.Dropout(dropout))
    # 杈撳嚭灞備繚鎸?float32锛岄伩鍏嶆贩鍚堢簿搴︿笅绮惧害绱Н闂
    model.add(keras.layers.Dense(num_classes, activation="softmax", dtype="float32"))
    return model


def get_optimizer(name: str, lr: float):
    """鏍规嵁鍚嶇О杩斿洖瀵瑰簲浼樺寲鍣ㄣ€?""
    name = name.lower()
    optimizers = tf.keras.optimizers
    if name == "adam":
        return optimizers.Adam(learning_rate=lr)
    if name == "sgd":
        return optimizers.SGD(learning_rate=lr, momentum=0.9, nesterov=True)
    if name == "rmsprop":
        return optimizers.RMSprop(learning_rate=lr)
    raise ValueError(f"涓嶆敮鎸佺殑浼樺寲鍣?'{name}'銆?)


def compile_model(model: tf.keras.Model, optimizer_name: str, lr: float):
    optimizer = get_optimizer(optimizer_name, lr)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate(
    cfg: TrainConfig, optimizer_name: str, data, validation_split: float = 0.1
):
    """璁粌妯″瀷骞惰繑鍥炶缁冨巻鍙蹭笌璇勪及鎸囨爣銆?""
    (x_train, y_train), (x_test, y_test) = data
    model = build_model(
        filters=cfg.filters,
        dropout=cfg.dropout,
        data_augmentation=cfg.data_augmentation,
        conv_dropout=cfg.conv_dropout,
        l2_reg=cfg.l2_reg,
    )
    compile_model(model, optimizer_name, cfg.learning_rate)

    callbacks = []
    if cfg.lr_reduce:
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=1e-6,
                verbose=1,
            )
        )

    try:
        history = model.fit(
            x_train,
            y_train,
            epochs=cfg.epochs,
            batch_size=cfg.batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=2,
        )
    except tf.errors.InternalError as exc:
        # 鑻ュ嚭鐜?GPU 鎷疯礉閿欒锛堝父瑙佷簬閮ㄥ垎椹卞姩/鏄惧瓨闂锛夛紝娓呯悊 GPU 鍚庡啀鍦?GPU 涓婇噸璇曚竴娆?        if _is_gpu_copy_error(exc):
            print("妫€娴嬪埌 GPU 鎷疯礉閿欒锛屾竻鐞?GPU 璧勬簮鍚庡湪 GPU 涓婇噸璇曚竴娆°€?)
            _reset_gpu_state()
            model = build_model(
                filters=cfg.filters,
                dropout=cfg.dropout,
                data_augmentation=cfg.data_augmentation,
                conv_dropout=cfg.conv_dropout,
                l2_reg=cfg.l2_reg,
            )
            compile_model(model, optimizer_name, cfg.learning_rate)
            history = model.fit(
                x_train,
                y_train,
                epochs=cfg.epochs,
                batch_size=cfg.batch_size,
                validation_split=validation_split,
                callbacks=callbacks,
                verbose=2,
            )
        else:
            raise

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    y_pred = model.predict(x_test, verbose=0)
    y_pred_labels = np.argmax(y_pred, axis=1)

    cm = confusion_matrix(y_test, y_pred_labels, labels=list(range(NUM_CLASSES)))
    report = classification_report(
        y_test,
        y_pred_labels,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    # 浣跨敤楠岃瘉闆嗘寚鏍囪繘琛屾ā鍨嬮€夋嫨锛岄伩鍏嶅湪娴嬭瘯闆嗕笂閫夊瀷
    val_acc = float(max(history.history.get("val_accuracy", [0.0])))

    metrics = {
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "val_acc": val_acc,
        "confusion_matrix": cm,
        "classification_report": report,
        "history": history.history,
    }
    return model, metrics


def print_metrics(optimizer_name: str, metrics: dict):
    print(f"\n=== 浼樺寲鍣細{optimizer_name} ===")
    print(f"娴嬭瘯鍑嗙‘鐜囷細{metrics['test_acc']:.4f}")
    print(f"娴嬭瘯鎹熷け锛? {metrics['test_loss']:.4f}\n")
    print("娣锋穯鐭╅樀锛?)
    print(metrics["confusion_matrix"])
    print("\n鍒嗙被鎶ュ憡锛?)
    print(metrics["classification_report"])


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="CIFAR-10 CNN 鍒嗙被鍣ㄣ€?)
    parser.add_argument("--epochs", type=int, default=15, help="璁粌杞暟銆?)
    parser.add_argument(
        "--batch-size", type=int, default=64, dest="batch_size", help="鎵归噺澶у皬銆?
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        dest="learning_rate",
        help="瀛︿範鐜囥€?,
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adam",
        help="涓讳紭鍖栧櫒锛坅dam, sgd, rmsprop锛夈€?,
    )
    parser.add_argument(
        "--compare-optimizers",
        type=str,
        nargs="*",
        default=(),
        help="锛堝彲閫夛級棰濆瀵规瘮鐨勪紭鍖栧櫒鍒楄〃銆?,
    )
    parser.add_argument(
        "--dropout", type=float, default=0.5, help="鍏ㄨ繛鎺ュ眰鐨?dropout 姣斾緥銆?
    )
    parser.add_argument(
        "--filters",
        type=int,
        nargs="*",
        default=[32, 64, 128],
        help="姣忎釜鍗风Н鍧楃殑鍗风Н鏍告暟閲忋€?,
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="寮€鍚交閲忔暟鎹骞匡紙缈昏浆/鏃嬭浆/瀵规瘮搴︼級銆?,
    )
    parser.add_argument(
        "--conv-dropout",
        type=float,
        default=0.0,
        dest="conv_dropout",
        help="鍗风Н鍧楀悗鐨?dropout 姣斾緥锛堥粯璁?0 鍏抽棴锛夈€?,
    )
    parser.add_argument(
        "--l2-reg",
        type=float,
        default=0.0,
        dest="l2_reg",
        help="L2 姝ｅ垯绯绘暟锛坘ernel_regularizer锛夈€?,
    )
    parser.add_argument(
        "--no-lr-reduce",
        action="store_true",
        help="绂佺敤 ReduceLROnPlateau 鑷€傚簲瀛︿範鐜囪皟搴︺€?,
    )
    args = parser.parse_args()
    return TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        optimizer=args.optimizer,
        compare_optimizers=args.compare_optimizers,
        dropout=args.dropout,
        filters=tuple(args.filters),
        data_augmentation=args.augment,
        conv_dropout=args.conv_dropout,
        l2_reg=args.l2_reg,
        lr_reduce=not args.no_lr_reduce,
    )


def main():
    cfg = parse_args()

    # GPU 鍙敤鏃跺厛寮€鍚樉瀛樻寜闇€鍒嗛厤
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"妫€娴嬪埌 {len(gpus)} 涓?GPU锛屽凡鍚敤鏄惧瓨鎸夐渶鍒嗛厤銆?)
        except Exception as exc:  # noqa: BLE001
            print(f"璁剧疆 GPU 鏄惧瓨绛栫暐澶辫触锛歿exc}")
    else:
        print("鏈娴嬪埌 GPU锛屽皢浣跨敤 CPU 杩愯銆?)

    data = load_data()

    optimizers_to_run: List[str] = [cfg.optimizer]
    if cfg.compare_optimizers:
        optimizers_to_run.extend(cfg.compare_optimizers)

    results = {}
    for opt_name in optimizers_to_run:
        model, metrics = train_and_evaluate(cfg, opt_name, data)
        print_metrics(opt_name, metrics)
        results[opt_name] = {"model": model, "metrics": metrics}

    if len(results) > 1:
        best = max(
            results.items(),
            key=lambda item: item[1]["metrics"].get(
                "val_acc", item[1]["metrics"]["test_acc"]
            ),
        )
        best_name, best_payload = best
        print(
            f"\n鏈€浣充紭鍖栧櫒(鍩轰簬楠岃瘉闆?: {best_name}锛岄獙璇侀泦鍑嗙‘鐜?{best_payload['metrics'].get('val_acc', 0):.4f}锛?
            f"娴嬭瘯闆嗗噯纭巼 {best_payload['metrics']['test_acc']:.4f}"
        )


if __name__ == "__main__":
    main()

