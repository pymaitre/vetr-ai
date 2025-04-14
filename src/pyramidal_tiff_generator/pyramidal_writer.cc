#include "pyramidal_writer.h"
#include <iostream>

void parse_pixel(uint32_t *input_buffer, uint8_t *output_buffer,
                 uint64_t pixel_number) {
    uint32_t pixel = input_buffer[pixel_number];
    uint8_t a = pixel >> 24;
    uint8_t r, g, b;
    if (a == 255) {
        r = (pixel >> 16) & 0xff;
        g = (pixel >> 8) & 0xff;
        b = pixel & 0xff;
    } else if (a == 0) {
        r = 255;
        g = 255;
        b = 255;
    } else {
        r = 255 * ((pixel >> 16) & 0xff) / a;
        g = 255 * ((pixel >> 8) & 0xff) / a;
        b = 255 * (pixel & 0xff) / a;
    }
    *(output_buffer + pixel_number * 3) = r;
    *(output_buffer + pixel_number * 3 + 1) = g;
    *(output_buffer + pixel_number * 3 + 2) = b;
}

void parse_region(openslide_t *slide, uint32_t *tile_buffer, uint32_t x,
                  uint32_t y, const TIFFLevelWriterSettings &settings,
                  uint8_t *out_buffer) {
    openslide_read_region(slide, tile_buffer, x, y, 0,
                          settings.base_tile_width(),
                          settings.base_tile_height());
    for (uint64_t i = 0; i < settings.base_tile_area();
         i += settings.magnification()) {
        parse_pixel(tile_buffer, out_buffer, i);
    }
}

void write_base_level(TIFF *tif, openslide_t *slide,
                      TIFFLevelWriterSettings settings) {
    settings.set_tiff_fields(tif);
    uint32_t *tile_buffer =
        (uint32_t *)malloc(settings.base_tile_area() * sizeof(uint32_t));
    uint8_t *output_buffer =
        (uint8_t *)malloc(settings.base_tile_area() * sizeof(uint8_t) *
                          settings.color_channels());
    for (uint32_t x = 0; x < settings.base_width();
         x += settings.base_tile_width()) {
        for (uint32_t y = 0; y < settings.base_height();
             y += settings.base_tile_height()) {
            parse_region(slide, tile_buffer, x, y, settings, output_buffer);
            TIFFWriteTile(tif, (uint32_t *)output_buffer, x, y, 0, 0);
        }
    }
    free(tile_buffer);
    free(output_buffer);
}

void write_pyramidal_level(TIFF *tif, openslide_t *slide,
                           TIFFLevelWriterSettings settings,
                           unsigned int magnification_level) {
    settings.set_level(magnification_level);

    std::cout << settings.tile_width() << " " << settings.magnification()
              << std::endl;

    TIFFWriteDirectory(tif);
    settings.set_tiff_fields(tif);

    uint32_t *tile_buffer =
        (uint32_t *)malloc(settings.base_tile_area() * sizeof(uint32_t));
    uint8_t *temp_buffer =
        (uint8_t *)malloc(settings.base_tile_area() * sizeof(uint8_t) *
                          settings.color_channels());
    uint8_t *output_buffer = (uint8_t *)malloc(
        settings.tile_area() * sizeof(uint8_t) * settings.color_channels());
    for (uint32_t x = 0; x < settings.base_width();
         x += settings.base_tile_width()) {
        for (uint32_t y = 0; y < settings.base_height();
             y += settings.base_tile_height()) {
            parse_region(slide, tile_buffer, x, y, settings, temp_buffer);
            for (uint64_t i = 0; i < settings.tile_width(); i++) {
                for (uint64_t j = 0; j < settings.tile_height(); j++) {
                    uint64_t row_index = i * settings.color_channels();
                    uint64_t column_index = j * settings.color_channels();
                    uint64_t pyramidal_cell_index =
                        row_index + column_index * settings.tile_width();
                    uint64_t original_cell_index =
                        row_index * settings.magnification() +
                        column_index * settings.base_tile_width() *
                            settings.magnification();
                    for (int color = 0; color < settings.color_channels();
                         color++) {
                        output_buffer[pyramidal_cell_index + color] =
                            temp_buffer[original_cell_index + color];
                    }
                }
            }
            TIFFWriteTile(tif, (uint32_t *)output_buffer,
                          (uint32_t)(x * settings.inverse_magnification()),
                          (uint32_t)(y * settings.inverse_magnification()), 0,
                          0);
        }
    }
    free(temp_buffer);
    free(tile_buffer);
    free(output_buffer);
}
