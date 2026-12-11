idf_component_register(
    SRCS "calc_direction.c"
    INCLUDE_DIRS "."
    REQUIRES esp-dsp driver espressif__es7210 esp_timer
)
