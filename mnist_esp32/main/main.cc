#include <cstdio>
#include <cmath>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "sdkconfig.h"

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"


#include "model_int8.h"
#include "model_float32.h"
#include "test_data.h"

constexpr size_t kArenaSize = 160 * 1024;
static uint8_t* tensor_arena = nullptr;

static void runModel(const unsigned char* model_data, bool is_int8, const char* name) {
  printf("\n===== Model %s =====\n", name);

  const tflite::Model* model = tflite::GetModel(model_data);

  tflite::MicroMutableOpResolver<8> resolver;
  resolver.AddConv2D();
  resolver.AddMaxPool2D();
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddReshape();
  resolver.AddShape();
  resolver.AddStridedSlice();
  resolver.AddPack();

  // Versi resmi: tidak perlu ErrorReporter lagi
  tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, kArenaSize);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("AllocateTensors GAGAL -> perbesar kArenaSize\n");
    return;
  }

  TfLiteTensor* input  = interpreter.input(0);
  TfLiteTensor* output = interpreter.output(0);

  int correct = 0;
  int64_t total_us = 0;

  for (int i = 0; i < NUM_TEST_IMAGES; i++) {
    for (int p = 0; p < IMAGE_SIZE; p++) {
      float x = g_test_images[i][p] / 255.0f;
      if (is_int8) {
        int q = (int)roundf(x / INPUT_SCALE) + INPUT_ZERO_POINT;
        if (q < -128) q = -128;
        if (q > 127)  q = 127;
        input->data.int8[p] = (int8_t)q;
      } else {
        input->data.f[p] = x;
      }
    }

    int64_t t0 = esp_timer_get_time();
    interpreter.Invoke();
    total_us += esp_timer_get_time() - t0;
	vTaskDelay(1); 

    int best = 0;
    for (int k = 1; k < 10; k++) {
      bool lebihBesar = is_int8 ? (output->data.int8[k] > output->data.int8[best])
                                : (output->data.f[k]    > output->data.f[best]);
      if (lebihBesar) best = k;
    }
    if (best == g_test_labels[i]) correct++;
    if (i < 5) printf("  gambar %d: label %d, tebakan %d\n", i, g_test_labels[i], best);
  }

  printf("Benar          : %d / %d\n", correct, NUM_TEST_IMAGES);
  printf("Rata-rata waktu: %.2f ms per gambar\n", total_us / 1000.0 / NUM_TEST_IMAGES);
  printf("Memori arena   : %u byte\n", (unsigned)interpreter.arena_used_bytes());
}

extern "C" void app_main(void) {
  vTaskDelay(pdMS_TO_TICKS(1000));
  printf("\n=== MNIST float32 vs int8 di ESP32-S3 (ESP-IDF) ===\n");
#if CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN
  printf("ESP-NN : NYALA\n");
#else
  printf("ESP-NN : MATI\n");
#endif
  printf("CPU    : %d MHz\n", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);

  tensor_arena = (uint8_t*)heap_caps_aligned_alloc(16, kArenaSize, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (tensor_arena) {
    printf("Arena di RAM internal\n");
  } else {
    tensor_arena = (uint8_t*)heap_caps_aligned_alloc(16, kArenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    printf("Arena di PSRAM\n");
  }
  if (!tensor_arena) { printf("Gagal alokasi arena\n"); return; }

  runModel(g_model_float32, false, "float32");
  runModel(g_model_int8,    true,  "int8");
  printf("\nSelesai.\n");
}