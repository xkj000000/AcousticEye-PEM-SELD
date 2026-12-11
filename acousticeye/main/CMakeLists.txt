idf_component_register(SRCS "ws2812.c" "main.c"
                    INCLUDE_DIRS "."
                    REQUIRES calc audio_enhance usb_stream driver)
