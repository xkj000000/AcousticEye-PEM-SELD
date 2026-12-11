#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#define ACOUSTICEYE_WIFI_PORT 3333
void wifi_stream_init(void);
esp_err_t wifi_stream_configure(const char *ssid, const char *password, const char *token);
bool wifi_stream_connected(void);
bool wifi_stream_send(const uint8_t *data, size_t length);
int wifi_stream_read(uint8_t *data, size_t capacity);
void wifi_stream_ip(char *buffer, size_t capacity);
void wifi_stream_status(char *buffer, size_t capacity);
