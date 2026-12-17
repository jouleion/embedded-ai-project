"""Step 2, group 24: CIFAR-10 (grayscale) inference on the Kria KV260 ARM CPU, batch size 1.

Based on the course template kria_inference_CPU.py. Two backends, both FP32 on the CPU only:
  --backend keras   the template method: Keras model called in eager mode
  --backend tflite  our optimisation: the same .h5 model converted to TensorFlow Lite (FP32, no quantization)
                    and run with the XNNPACK CPU delegate on --threads cores (default 4)

USAGE (on the board, in a Jupyter terminal):
    source /usr/local/share/tf-venv/bin/activate
    python3 Kria-cpu_only-group_24.py --model cifar10_bw_model_84.h5 --data cifar-10-batches-py --num_images full
    python3 Kria-cpu_only-group_24.py --model cifar10_bw_model_84.h5 --backend keras --num_images full
    deactivate

Preprocessing is identical to all other steps: rgb_to_gray (integer arithmetic), then division by 255.
"""
import argparse
import os
import pickle
from time import time

import numpy as np


def rgb_to_gray(x):
    """uint8 RGB images (..., 32, 32, 3) -> uint8 grayscale (..., 32, 32, 1). Integer arithmetic, so the result is
    bit-identical in every environment (NumPy, TensorFlow, Vitis AI container, PYNQ)."""
    x = x.astype(np.uint32)
    gray = (x[..., 0] * 299 + x[..., 1] * 587 + x[..., 2] * 114 + 500) // 1000
    return gray.astype(np.uint8)[..., np.newaxis]


def load_cifar10_test(directory):
    """Test batch of the CIFAR-10 python version (cifar-10-python.tar.gz -> cifar-10-batches-py/)."""
    with open(os.path.join(directory, "test_batch"), "rb") as f:
        batch = pickle.load(f, encoding="bytes")
    x = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # (N, 32, 32, 3) uint8 RGB
    y = np.array(batch[b"labels"])
    return x, y


parser = argparse.ArgumentParser(description="Group 24: CIFAR-10 inference of a Keras .h5 model on the Kria CPU")
parser.add_argument("--model", default="cifar10_bw_model_84.h5", help="path to the Keras .h5 model")
parser.add_argument("--data", default="cifar-10-batches-py",
                    help="folder with the CIFAR-10 python batches (default: ./cifar-10-batches-py)")
parser.add_argument("--num_images", default="full", help="number of test images, or 'full' for all 10 000")
parser.add_argument("--backend", choices=["tflite", "keras"], default="tflite",
                    help="tflite (FP32 TensorFlow Lite, default) or keras (eager, as in the course template)")
parser.add_argument("--threads", type=int, default=4, help="CPU threads for TensorFlow Lite (KV260: 4 cores)")
args = parser.parse_args()

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # less TensorFlow start-up noise
import tensorflow as tf  # noqa: E402  (imported after the environment variable)

x_test, y_test = load_cifar10_test(args.data)
x_test_norm = rgb_to_gray(x_test).astype("float32") / 255.0
print(f"Test samples: {x_test_norm.shape[0]}, input shape {x_test_norm.shape[1:]}")

model = tf.keras.models.load_model(args.model, compile=False)
weight_dtypes = sorted({w.dtype.name for w in model.weights})
print(f"Model '{args.model}' loaded: {model.count_params():,} parameters, weights {', '.join(weight_dtypes)}.")

num_images = (x_test_norm.shape[0] if args.num_images.lower() == "full"
              else min(int(args.num_images), x_test_norm.shape[0]))

if args.backend == "keras":
    def infer(image):
        return model(image, training=False)
    backend_desc = "Keras eager (course template)"
else:
    # Convert in memory, without quantization: the weights stay FP32.
    tflite_model = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    interpreter = tf.lite.Interpreter(model_content=tflite_model, num_threads=args.threads)
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]

    def infer(image):
        interpreter.set_tensor(input_index, image)
        interpreter.invoke()
        return interpreter.get_tensor(output_index)
    backend_desc = f"TensorFlow Lite FP32, XNNPACK, {args.threads} threads"

# One warm-up inference: the first call allocates buffers / builds the graph and would distort the timing.
infer(x_test_norm[:1])

print(f"Running inference on {num_images} images (batch size 1, {backend_desc})...")
y_pred = np.empty(num_images, dtype=np.int64)
start = time()
for i in range(num_images):
    probs = infer(x_test_norm[i:i + 1])
    y_pred[i] = int(np.argmax(probs))
stop = time()

correct = int(np.sum(y_pred == y_test[:num_images]))
accuracy = 100.0 * correct / num_images
total_time = stop - start

print("\n===== Step 2 metrics, group 24 (Kria KV260, CPU only) =====")
print(f"Backend:              {backend_desc}")
print(f"Accuracy:             {accuracy:.2f}% ({correct}/{num_images})")
print(f"Top-1 error:          {100.0 - accuracy:.2f}%")
print(f"Precision of weights: {'FP32' if weight_dtypes == ['float32'] else ', '.join(weight_dtypes)}")
print(f"Latency:              {1000.0 * total_time / num_images:.2f} ms per image")
print(f"Throughput:           {num_images / total_time:.2f} FPS")
print(f"Total execution time: {total_time:.4f} s")
