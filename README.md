# MNIST CNN on ESP32-S3: float32 vs int8 Quantization

Running a handwritten-digit classifier on a $5 microcontroller, and measuring what int8 quantization and hardware-optimized kernels actually change: **model size, memory, speed, and accuracy**.

**Result:** int8 + ESP-NN runs **~31× faster than float32** on the same chip (24.3 ms vs 751 ms per image), uses a **3.7× smaller model**, and keeps **100/100 accuracy** on the test set.


![Pipeline](results/flow.png)

![ESP32-S3 board running the model](results/img.png)

---

## Why I built this

I had never built a machine learning model and deployed it on a microcontroller before. I wanted to see how inference actually works on a small chip like the ESP32-S3, and what changes when the model is quantized from float32 to int8.

---

## Pipeline

```
Keras CNN (Colab)  →  TFLite float32  →  TFLite int8 (full-integer quantization)
        →  C arrays (.h/.cc)  →  TensorFlow Lite Micro on ESP32-S3
```

1. **Train** a small CNN on MNIST in Google Colab (Keras).
2. **Convert** to TensorFlow Lite: one float32 model, and one full-integer int8 model using a representative dataset (200 training images) to calibrate scales.
3. **Export** both models and 100 test images as C arrays.
4. **Run** both models on the ESP32-S3 with TensorFlow Lite Micro, measuring accuracy, latency per image, and tensor-arena memory.
5. **Compare** int8 with ESP-NN (Espressif's optimized neural-network kernels) turned off and on.

### Model

| Layer | Output |
|---|---|
| Input (784) → Reshape | 28×28×1 |
| Conv2D 32, 3×3, ReLU → MaxPool 2×2 | 13×13×32 |
| Conv2D 64, 3×3, ReLU → MaxPool 2×2 | 5×5×64 |
| Flatten → Dense 64, ReLU | 64 |
| Dense 10, Softmax | 10 |

121,930 parameters. Trained for 5 epochs (Adam, batch 64, 20% validation split). Keras test accuracy: **98.78%**.

---

## Results

Hardware: ESP32-S3-DevKitC-1 N16R8 (240 MHz, 16 MB flash, 8 MB PSRAM). 100 MNIST test images. Tensor arena in internal RAM.

### Model size

| Model | Size                                              |
|---|---------------------------------------------------|
| float32 `.tflite` | ~481 KB                                           |
| int8 `.tflite` | ~129 KB (**~3.7× smaller**) |

### On-device performance

| Setup | float32 latency | int8 latency | int8 accuracy | int8 arena |
|---|---|---|---|---|
| ESP-IDF v6.1.1 + esp-tflite-micro 1.4.4, **ESP-NN off** (ANSI C) | 751 ms | 142.5 ms | 100/100 | 30.4 KB |
| ESP-IDF v6.1.1 + esp-tflite-micro 1.4.4, **ESP-NN on** | 751 ms | **24.3 ms** | 100/100 | 59.3 KB |

float32 accuracy was 100/100 in both setups. float32 arena: 110.9 KB.

### What the numbers show

- **ESP-NN makes int8 ~5.9× faster** (142.5 ms → 24.3 ms), with the same model and the same accuracy.
- **int8 is already ~5.3× faster than float32 without ESP-NN**, and **~31× faster with it**.
- **ESP-NN only accelerates int8.** float32 latency is identical (751 ms) with ESP-NN on or off. The float path still uses the generic reference kernels. So quantization is not only about a smaller model: it is what unlocks the chip's SIMD instructions.
- **Speed costs memory.** ESP-NN needs ~29 KB of extra scratch memory in the tensor arena (30.4 KB → 59.3 KB).
- **No accuracy loss** from quantization on this test set.

<!-- Note: 100 images is a small test set. A next step is evaluating all 10,000 test images. -->

---

## How int8 quantization works (short version)

Each float tensor is mapped to 8-bit integers with a **scale** and a **zero point**:

```
q = round(x / scale) + zero_point        # float → int8
x ≈ (q - zero_point) × scale             # int8 → float
```

For this model's input: `scale = 1/255 ≈ 0.0039216`, `zero_point = -128`, so pixel value 0.0 maps to -128 and 1.0 maps to 127.

The converter picks these values by running a **representative dataset** through the model and recording the range of every tensor. Full-integer quantization means weights, activations, input and output are all int8, so the microcontroller never needs floating-point math during inference.

---

## Repository structure

```
notebooks/
  01_train_mnist.ipynb         # training in Colab
  02_quantize_export.ipynb     # TFLite conversion, evaluation, C export
models/
  mnist_cnn.keras
  model_float32.tflite
  model_int8.tflite
esp-idf/mnist_esp32/           # main project (ESP-IDF)
  CMakeLists.txt
  sdkconfig.defaults
  main/
    main.cc
    CMakeLists.txt
    idf_component.yml
    model_float32.h / .cc
    model_int8.h / .cc
    test_data.h / .cc
results/                       # serial monitor logs and photos
```

---

## How to reproduce

**1. Notebooks:** open them in Google Colab and run all cells. Notebook 02 produces the `.tflite` files and the C arrays.

**2. ESP-IDF project** (tested with ESP-IDF v6.1.1):

```bash
cd esp-idf/mnist_esp32
idf.py set-target esp32s3
idf.py build
idf.py -p <YOUR_PORT> flash monitor
```

`esp-tflite-micro` and `esp-nn` are downloaded automatically by the component manager. Key settings live in `sdkconfig.defaults`: 16 MB flash, large single-app partition, octal PSRAM, CPU at 240 MHz, `-O2`.

**To turn ESP-NN off:** `idf.py menuconfig` → ESP-NN → Optimization for nn functions → ANSI C.

---

## Problems I ran into

- Understanding how a CNN works and choosing a suitable model for this project was hard for me at first.
- At first I didn't have a clear picture of the whole flow, but I worked through it step by step until the project was finished.
- Setting up the board: I had to remove 'build' and 'sdkconfig' because I chose the wrong board (ESP32 instead of ESP32-S3), so I changed to ESP32-S3, and rebuild it again.

---

## What I learned

- How to deploy a machine learning model to a microcontroller (ESP32-S3) with limited resources
- How a CNN works and classifies handwritten digits
- Quantizing a model from float32 to int8 without losing accuracy
- Measuring the speed difference between float32 and int8 when processing an image

---

## Next steps

- Evaluate on all 10,000 MNIST test images.
- Try a smaller model (fewer filters) to see the size / speed / accuracy trade-off.
- Classify digits from the ESP32-S3 camera, and send results to a server over Wi-Fi (webhook).
- Apply the same pipeline to a health-related model, such as the stunting classifier from my internship.

---

## Tools and references

- TensorFlow / Keras, TensorFlow Lite converter
- [TensorFlow Lite for Microcontrollers](https://github.com/tensorflow/tflite-micro)
- [esp-tflite-micro](https://github.com/espressif/esp-tflite-micro) and [ESP-NN](https://github.com/espressif/esp-nn) by Espressif
- ESP-IDF v6.1.1, Espressif-IDE

**AI disclosure:** I used an AI assistant to help me learn the concepts, write parts of the code, and debug build errors. I ran every experiment on my own hardware, collected all the numbers in this README myself, and can explain how each part of the code works.

---

*Author: Daffa*
