#include "wifi_stream.h"
#include <string.h>
#include <stdio.h>
#include <errno.h>
#include <stdatomic.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "freertos/stream_buffer.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_log.h"
#include "nvs.h"
#include "nvs_flash.h"
#include "lwip/sockets.h"

#define SEND_STALL_MS 3000

typedef enum {
    LINK_OPEN,
    LINK_PEER_EOF,
    LINK_READ_ERROR,
    LINK_CONTROL_FULL,
    LINK_SEND_TIMEOUT,
    LINK_SEND_ERROR,
} link_close_t;

static const char *TAG = "wifi_stream";
static SemaphoreHandle_t s_socket_lock;
static StreamBufferHandle_t s_rx;
static esp_netif_t *s_netif;
static _Atomic int s_client = -1;
static bool s_initialized;
static bool s_started;
static _Atomic bool s_configured;
static _Atomic bool s_has_ip;
static char s_token[65];
static char s_ssid[33];
static _Atomic int s_last_reason;
static _Atomic int s_last_wifi_drop;
static _Atomic link_close_t s_close_cause;
static _Atomic link_close_t s_last_close;

static void note_link_close(link_close_t cause, int error)
{
    link_close_t expected = LINK_OPEN;
    if (atomic_compare_exchange_strong(&s_close_cause, &expected, cause)) {
        ESP_LOGW(TAG, "receiver closing cause=%d errno=%d", cause, error);
    }
}

static void network_event(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        s_has_ip = false;
        s_last_reason = ((wifi_event_sta_disconnected_t *)data)->reason;
        s_last_wifi_drop = s_last_reason;
        ESP_LOGW(TAG, "station disconnected reason=%d", s_last_reason);
        if (s_configured) esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = data;
        s_has_ip = true;
        s_last_reason = 0;
        ESP_LOGI(TAG, "ready ip=" IPSTR " port=%d", IP2STR(&event->ip_info.ip), ACOUSTICEYE_WIFI_PORT);
    }
}

static bool authenticate(int socket_fd)
{
    char line[72];
    size_t used = 0;
    while (used < sizeof(line)-1) {
        int read = recv(socket_fd, line+used, 1, 0);
        if (read != 1) return false;
        if (line[used++] == '\n') break;
    }
    line[used] = '\0';
    if (used != 70 || memcmp(line, "AUTH ", 5) != 0 || line[69] != '\n') return false;
    unsigned difference = 0;
    for (int i = 0; i < 64; ++i) difference |= (unsigned char)line[5+i] ^ (unsigned char)s_token[i];
    return s_configured && difference == 0;
}

static void tcp_server(void *argument)
{
    for (;;) {
        int listener = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (listener < 0) { vTaskDelay(pdMS_TO_TICKS(1000)); continue; }
        int yes = 1;
        setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        struct sockaddr_in address = {.sin_family=AF_INET,
            .sin_addr.s_addr=htonl(INADDR_ANY), .sin_port=htons(ACOUSTICEYE_WIFI_PORT)};
        if (bind(listener, (struct sockaddr *)&address, sizeof(address)) || listen(listener, 1)) {
            close(listener); vTaskDelay(pdMS_TO_TICKS(1000)); continue;
        }
        for (;;) {
            int client = accept(listener, NULL, NULL);
            if (client < 0) break;
            struct timeval timeout = {.tv_sec=3, .tv_usec=0};
            setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
            setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
            if (!authenticate(client) || send(client, "OK AE1\n", 7, 0) != 7) {
                close(client); continue;
            }
            timeout.tv_sec = 0; timeout.tv_usec = 100000;
            setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
            timeout.tv_sec = 1; timeout.tv_usec = 0;
            setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
            setsockopt(client, IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes));
            xStreamBufferReset(s_rx);
            xSemaphoreTake(s_socket_lock, portMAX_DELAY);
            s_close_cause = LINK_OPEN;
            s_client = client;
            xSemaphoreGive(s_socket_lock);
            ESP_LOGI(TAG, "authenticated receiver connected");
            uint8_t buffer[128];
            for (;;) {
                int received = recv(client, buffer, sizeof(buffer), 0);
                if (received < 0) {
                    int error = errno;
                    if (error == EAGAIN || error == EWOULDBLOCK || error == EINTR) continue;
                    note_link_close(LINK_READ_ERROR, error);
                    break;
                }
                if (received == 0) {
                    note_link_close(LINK_PEER_EOF, 0);
                    break;
                }
                if (xStreamBufferSend(s_rx, buffer, received, 0) != (size_t)received) {
                    note_link_close(LINK_CONTROL_FULL, 0);
                    break;
                }
            }
            xSemaphoreTake(s_socket_lock, portMAX_DELAY);
            s_last_close = s_close_cause;
            s_client = -1;
            shutdown(client, SHUT_RDWR);
            close(client);
            xSemaphoreGive(s_socket_lock);
            ESP_LOGI(TAG, "receiver disconnected");
        }
        close(listener);
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

static esp_err_t apply_network(const char *ssid, const char *password)
{
    s_has_ip = false;
    s_last_reason = 0;
    s_last_wifi_drop = 0;
    snprintf(s_ssid, sizeof(s_ssid), "%s", ssid);
    wifi_config_t config = {0};
    memcpy(config.sta.ssid, ssid, strlen(ssid));
    memcpy(config.sta.password, password, strlen(password));
    config.sta.threshold.authmode = strlen(password) ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;
    config.sta.sae_pwe_h2e = WPA3_SAE_PWE_BOTH;
    if (s_started) {
        s_configured = false;
        esp_err_t stopped = esp_wifi_stop();
        if (stopped != ESP_OK) return stopped;
    }
    esp_err_t error = esp_wifi_set_config(WIFI_IF_STA, &config);
    if (error != ESP_OK) return error;
    s_configured = true;
    error = esp_wifi_start();
    s_started = error == ESP_OK;
    if (s_started) esp_wifi_set_ps(WIFI_PS_NONE);
    return error;
}

esp_err_t wifi_stream_configure(const char *ssid, const char *password, const char *token)
{
    if (!s_initialized || !strlen(ssid) || strlen(ssid)>32 || strlen(password)>63 ||
        (strlen(password)>0 && strlen(password)<8) || strlen(token)!=64 || wifi_stream_connected())
        return ESP_ERR_INVALID_ARG;
    nvs_handle_t handle;
    esp_err_t error = nvs_open("ae_wifi", NVS_READWRITE, &handle);
    if (error != ESP_OK) return error;
    error = nvs_set_str(handle, "ssid", ssid);
    if (error == ESP_OK) error = nvs_set_str(handle, "password", password);
    if (error == ESP_OK) error = nvs_set_str(handle, "token", token);
    if (error == ESP_OK) error = nvs_commit(handle);
    nvs_close(handle);
    if (error != ESP_OK) return error;
    memcpy(s_token, token, 65);
    return apply_network(ssid, password);
}

void wifi_stream_init(void)
{
    if (s_initialized) return;
    esp_err_t error = nvs_flash_init();
    if (error != ESP_OK) {
        ESP_LOGE(TAG, "NVS unavailable; Wi-Fi disabled (%s)", esp_err_to_name(error));
        return; // Do not erase other project NVS data automatically.
    }
    ESP_ERROR_CHECK(esp_netif_init());
    error = esp_event_loop_create_default();
    if (error != ESP_OK && error != ESP_ERR_INVALID_STATE) ESP_ERROR_CHECK(error);
    s_netif = esp_netif_create_default_wifi_sta();
    wifi_init_config_t config = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&config));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, network_event, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, network_event, NULL));
    s_socket_lock = xSemaphoreCreateMutex();
    s_rx = xStreamBufferCreate(1024, 1);
    configASSERT(s_socket_lock && s_rx);
    s_initialized = true;
    nvs_handle_t handle;
    if (nvs_open("ae_wifi", NVS_READONLY, &handle) == ESP_OK) {
        char ssid[33], password[64];
        size_t a=sizeof(ssid), b=sizeof(password), c=sizeof(s_token);
        bool valid = nvs_get_str(handle, "ssid", ssid, &a)==ESP_OK &&
                     nvs_get_str(handle, "password", password, &b)==ESP_OK &&
                     nvs_get_str(handle, "token", s_token, &c)==ESP_OK && strlen(s_token)==64;
        nvs_close(handle);
        if (valid) {
            error = apply_network(ssid, password);
            if (error != ESP_OK) ESP_LOGE(TAG, "saved Wi-Fi config not applied: %s", esp_err_to_name(error));
        }
    }
    configASSERT(xTaskCreate(tcp_server, "wifi_audio", 4096, NULL, 4, NULL)==pdPASS);
}

bool wifi_stream_connected(void)
{
    return s_client >= 0;
}

bool wifi_stream_send(const uint8_t *data, size_t length)
{
    if (!s_socket_lock) return false;
    xSemaphoreTake(s_socket_lock, portMAX_DELAY);
    int client = s_client;
    size_t sent = 0;
    TickType_t last_progress = xTaskGetTickCount();
    while (client >= 0 && s_close_cause == LINK_OPEN && sent < length) {
        int count = send(client, data+sent, length-sent, 0);
        if (count > 0) {
            sent += count;
            last_progress = xTaskGetTickCount();
            continue;
        }
        int error = count < 0 ? errno : 0;
        bool retryable = error == EINTR || error == EAGAIN || error == EWOULDBLOCK;
        if (retryable && xTaskGetTickCount() - last_progress < pdMS_TO_TICKS(SEND_STALL_MS)) {
            vTaskDelay(1);
            continue;
        }
        note_link_close(retryable ? LINK_SEND_TIMEOUT : LINK_SEND_ERROR, error);
        shutdown(client, SHUT_RDWR);
        break;
    }
    xSemaphoreGive(s_socket_lock);
    return sent == length;
}

int wifi_stream_read(uint8_t *data, size_t capacity)
{
    return s_rx ? (int)xStreamBufferReceive(s_rx, data, capacity, 0) : 0;
}

void wifi_stream_ip(char *buffer, size_t capacity)
{
    esp_netif_ip_info_t info;
    wifi_ap_record_t access_point;
    if (s_has_ip && s_netif && esp_wifi_sta_get_ap_info(&access_point)==ESP_OK &&
        esp_netif_get_ip_info(s_netif, &info)==ESP_OK)
        snprintf(buffer, capacity, IPSTR, IP2STR(&info.ip));
    else snprintf(buffer, capacity, "0.0.0.0");
}

void wifi_stream_status(char *buffer, size_t capacity)
{
    static const char *const close_names[] = {
        [LINK_OPEN] = "none",
        [LINK_PEER_EOF] = "peer_eof",
        [LINK_READ_ERROR] = "read_error",
        [LINK_CONTROL_FULL] = "control_full",
        [LINK_SEND_TIMEOUT] = "send_timeout",
        [LINK_SEND_ERROR] = "send_error",
    };
    wifi_ap_record_t access_point;
    int rssi=esp_wifi_sta_get_ap_info(&access_point)==ESP_OK ? access_point.rssi : -127;
    char hex[65];
    static const char digits[] = "0123456789abcdef";
    size_t length = strlen(s_ssid);
    for (size_t i=0; i<length; ++i) {
        hex[i*2]=digits[(unsigned char)s_ssid[i]>>4];
        hex[i*2+1]=digits[(unsigned char)s_ssid[i]&15];
    }
    hex[length*2]='\0';
    snprintf(buffer, capacity, "configured=%d reason=%d ssid_hex=%s rssi=%d link=%s drop=%d",
             s_configured ? 1 : 0, s_last_reason, length ? hex : "-", rssi,
             close_names[s_last_close], s_last_wifi_drop);
}
