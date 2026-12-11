idf_component_register(
    SRCS "usb_stream.c" "wifi_stream.c"
    INCLUDE_DIRS "."
    REQUIRES driver esp_wifi esp_event esp_netif nvs_flash lwip
)
