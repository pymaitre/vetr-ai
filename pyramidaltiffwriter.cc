#include <iostream>
#include <openslide.h>
#include <tiffio.h>
#include <glib.h>
#include <cmath>
#include <string>
// #include "opencv2/imgproc.hpp"

void parse_pixel(uint32_t* input_buffer, uint8_t* output_buffer, uint64_t pixel_number) {
    uint32_t pixel = input_buffer[pixel_number];
    uint8_t a = pixel >> 24;
    uint8_t r, g, b;
    if (a == 255) {
        r = (pixel >> 16) & 0xff;
        g = (pixel >> 8) & 0xff;
        b = pixel & 0xff;
    }
    else if (a == 0) {
        r = 255;
        g = 255;
        b = 255;
    }
    else {
        r = 255 * ((pixel >> 16) & 0xff) / a;
        g = 255 * ((pixel >> 8) & 0xff) / a;
        b = 255 * (pixel & 0xff) / a;
    }
    *(output_buffer + pixel_number*3) = r;
    *(output_buffer + pixel_number*3 + 1) = g;
    *(output_buffer + pixel_number*3 + 2) = b;
}

struct TIFFWriterSettings {
    uint32_t width;
    uint32_t height;
    uint32_t tile_width;
    uint32_t tile_height;
    int compression;
    int color_mode;
    float x_resolution;
    float y_resolution;
    uint16_t resunit;
};

void write_pyramidal_level(TIFF* tiff_file, unsigned int magnification_level, openslide_t* slide, TIFFWriterSettings settings) {
    int magnification_factor = 4;
    int magnification = pow(magnification_factor, magnification_level);

    uint32_t level_tile_width = settings.tile_width / magnification;
    uint32_t level_tile_height = settings.tile_height / magnification;
    std::cout << level_tile_width << " " << magnification << std::endl;
    TIFFWriteDirectory(tiff_file);
    TIFFSetField(tiff_file, TIFFTAG_IMAGEWIDTH, settings.width / magnification);
    TIFFSetField(tiff_file, TIFFTAG_IMAGELENGTH, settings.height / magnification);
    TIFFSetField(tiff_file, TIFFTAG_BITSPERSAMPLE, 8);
    TIFFSetField(tiff_file, TIFFTAG_COMPRESSION, settings.compression);
    TIFFSetField(tiff_file, TIFFTAG_TILEWIDTH, level_tile_width);
    TIFFSetField(tiff_file, TIFFTAG_TILELENGTH, level_tile_width);
    TIFFSetField(tiff_file, TIFFTAG_PHOTOMETRIC, settings.color_mode);
    TIFFSetField(tiff_file, TIFFTAG_SUBFILETYPE, 1);
    TIFFSetField(tiff_file, TIFFTAG_SAMPLESPERPIXEL, 3);
    TIFFSetField(tiff_file, TIFFTAG_XRESOLUTION, settings.x_resolution / magnification);
    TIFFSetField(tiff_file, TIFFTAG_YRESOLUTION, settings.y_resolution / magnification);
    TIFFSetField(tiff_file, TIFFTAG_RESOLUTIONUNIT, settings.resunit);

    uint32_t* tile_buffer = (uint32_t*)malloc(settings.tile_width * settings.tile_height * sizeof(uint32_t));
    uint8_t* temp_buffer = (uint8_t*)malloc(settings.tile_width * settings.tile_height * sizeof(uint8_t) * 3);
    uint8_t* output_buffer = (uint8_t*)malloc(level_tile_width * level_tile_height * sizeof(uint8_t) * 3);
    for (uint32_t x = 0; x < settings.width; x+=settings.tile_width) {
        std::cout << x << std::endl;
        for (uint32_t y = 0; y < settings.height; y+=settings.tile_height) {
            openslide_read_region(slide, tile_buffer, x, y, 0, settings.tile_width, settings.tile_height);
            for (uint64_t i = 0; i < settings.tile_width * settings.tile_height; i+=magnification){
                parse_pixel(tile_buffer, temp_buffer, i);
            }
            for (uint64_t i = 0; i < level_tile_height * level_tile_width * 3; i++)
                *(output_buffer + i) = 255;
            for (uint64_t i = 0; i < level_tile_width; i++) {
                for (uint64_t j = 0; j < level_tile_height; j++) {
                    uint64_t row_index = i * 3;
                    uint64_t column_index = j * 3;
                    uint64_t pyramidal_cell_index = row_index + column_index * level_tile_width;
                    uint64_t original_cell_index = row_index * magnification + column_index * settings.tile_width * magnification;
                    output_buffer[pyramidal_cell_index] = temp_buffer[original_cell_index];
                    output_buffer[pyramidal_cell_index + 1] = temp_buffer[original_cell_index + 1];
                    output_buffer[pyramidal_cell_index + 2] = temp_buffer[original_cell_index + 2];
                }
            }
            TIFFWriteTile(tiff_file, (uint32_t*)output_buffer, x/magnification, y/magnification, 0, 0);
        }
    }
    free(temp_buffer);
    free(tile_buffer);
    free(output_buffer);
}

int main(){
    const char* file_path = "/media/Ric.FisicaSanitaria/Palazzo/Database/Pat_DB/-_17-8-2023_09-17-47.mrxs";
    // const char* file_path = "/media/Ric.FisicaSanitaria/AAAshared/dataset/tiling_panda/train_images/0a0f8e20b1222b69416301444b117678.tiff";
    const char* output_path = "/home/palazzogabriele/Desktop/cyolo_prediction_new.tiff";
    int slide_level = 0;
    int64_t width;
    int64_t height;
    openslide_t* slide;
    slide = openslide_open(file_path);
    openslide_get_level_dimensions(slide, 0, &width, &height);

    std::string vendor = openslide_get_property_value(slide, "openslide.vendor");

    std::cout << vendor << " " << (vendor == "mirax") << std::endl;
    float x_resolution = 1;
    float y_resolution = 1;
    uint16_t resunit = 0;
    if (vendor == "mirax") {
        x_resolution = atof(openslide_get_property_value(slide, "openslide.mpp-x")) * 10000;
        y_resolution = atof(openslide_get_property_value(slide, "openslide.mpp-y")) * 10000;
        resunit = RESUNIT_CENTIMETER;
    }
    else if (vendor == "generic-tiff") {
        TIFF* tifr = TIFFOpen(file_path, "r");
        TIFFGetField(tifr, TIFFTAG_XRESOLUTION, &x_resolution);
        TIFFGetField(tifr, TIFFTAG_YRESOLUTION, &y_resolution);
        TIFFGetField(tifr, TIFFTAG_RESOLUTIONUNIT, &resunit);
        TIFFClose(tifr);
    }
    std::cout << x_resolution << std::endl;
    std::cout << y_resolution << std::endl;
    std::cout << resunit << std::endl;

    std::cout << "width: " << width << ", height: " << height << std::endl;

    uint32_t tile_width = 8192;
    uint32_t tile_height = 8192;

    TIFFWriterSettings writer_settings;
    writer_settings.width = width;
    writer_settings.height = height;
    writer_settings.tile_width = tile_width;
    writer_settings.tile_height = tile_height;
    writer_settings.compression = COMPRESSION_LZW;
    writer_settings.color_mode = PHOTOMETRIC_RGB;
    writer_settings.color_mode = PHOTOMETRIC_RGB;
    writer_settings.color_mode = PHOTOMETRIC_RGB;
    writer_settings.x_resolution = x_resolution;
    writer_settings.y_resolution = y_resolution;
    writer_settings.resunit = resunit;

    TIFF* tif = TIFFOpen(output_path, "w8");
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, writer_settings.width);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, writer_settings.height);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 8);
    TIFFSetField(tif, TIFFTAG_COMPRESSION, writer_settings.compression);
    TIFFSetField(tif, TIFFTAG_TILEWIDTH, writer_settings.tile_width);
    TIFFSetField(tif, TIFFTAG_TILELENGTH, writer_settings.tile_height);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
    TIFFSetField(tif, TIFFTAG_SUBFILETYPE, 1);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 3);
    TIFFSetField(tif, TIFFTAG_XRESOLUTION, writer_settings.x_resolution);
    TIFFSetField(tif, TIFFTAG_YRESOLUTION, writer_settings.y_resolution);
    TIFFSetField(tif, TIFFTAG_RESOLUTIONUNIT, writer_settings.resunit);

    uint32_t* tile_buffer = (uint32_t*)malloc(tile_width * tile_height * sizeof(uint32_t));
    uint8_t* output_buffer = (uint8_t*)malloc(tile_width * tile_height * sizeof(uint8_t) * 3);
    for (uint32_t x = 0; x < width; x+=tile_width) {
        std::cout << x << std::endl;
        for (uint32_t y = 0; y < height; y+=tile_height) {
            openslide_read_region(slide, tile_buffer, x, y, 0, tile_width, tile_height);
            for (uint64_t i = 0; i < tile_width * tile_height; i++){
                parse_pixel(tile_buffer, output_buffer, i);
            }
            TIFFWriteTile(tif, (uint32_t*)output_buffer, x, y, 0, 0);
        }
    }
    free(tile_buffer);
    free(output_buffer);

    for (int level = 1; level < 5; level++) {
        std::cout << "Writing level " << level << std::endl;
        write_pyramidal_level(tif, level, slide, writer_settings);
    }

    TIFFClose(tif);
    return 0;
}