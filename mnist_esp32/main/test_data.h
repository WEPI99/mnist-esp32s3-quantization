#pragma once
#include <stdint.h>
#define NUM_TEST_IMAGES 100
#define IMAGE_SIZE 784
#define INPUT_SCALE 0.0039215689f
#define INPUT_ZERO_POINT -128
extern const uint8_t g_test_images[NUM_TEST_IMAGES][IMAGE_SIZE];
extern const uint8_t g_test_labels[NUM_TEST_IMAGES];
