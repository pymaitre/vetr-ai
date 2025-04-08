#include <iostream>
#include <openslide.h>
#include <tiffio.h>
#include <glib.h>
#include <cmath>
#include <string>
#include <filesystem>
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

struct TIFFWriterBaseSettings {
    uint32_t width;
    uint32_t height;
    uint32_t tile_width;
    uint32_t tile_height;
    int compression;
    int color_mode;
    int color_channels;
    float x_resolution;
    float y_resolution;
    uint16_t resunit;
};


class TIFFLevelWriterSettings {
private:
    int magnification_factor_;
    int magnification_;
    double inverse_magnification_;
    int level_;
    TIFFWriterBaseSettings base_settings_;
public:
    TIFFLevelWriterSettings(TIFFWriterBaseSettings settings, int level) {
        magnification_factor_ = 4;
        base_settings_ = settings;
        set_level(level);
    }

    int magnification() const {return magnification_;}
    double inverse_magnification() const {return inverse_magnification_;}
    void set_level(int level) {
        level_ = level;
        magnification_ = pow(magnification_factor_, level_);
        inverse_magnification_ = 1. / magnification_;
    }
    int level() const {return level_;}
    uint32_t width() const {return base_settings_.width * inverse_magnification();}
    uint32_t height() const {return base_settings_.height * inverse_magnification();}
    uint32_t base_width() const {return base_settings_.width;}
    uint32_t base_height() const {return base_settings_.height;}
    uint32_t tile_width() const {return base_settings_.tile_width * inverse_magnification();}
    uint32_t tile_height() const {return base_settings_.tile_height * inverse_magnification();}
    uint32_t base_tile_width() const {return base_settings_.tile_width;}
    uint32_t base_tile_height() const {return base_settings_.tile_height;}
    float x_resolution() const {return base_settings_.x_resolution * inverse_magnification();}
    float y_resolution() const {return base_settings_.y_resolution * inverse_magnification();}

    // base fields
    int compression() const {return base_settings_.compression;}
    int color_mode() const {return base_settings_.color_mode;}
    int color_channels() const {return base_settings_.color_channels;}
    uint16_t resolution_unit() const {return base_settings_.resunit;}

    void set_tiff_fields(TIFF* tif) {
        // base tiff fields
        TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 8);
        TIFFSetField(tif, TIFFTAG_COMPRESSION, compression());
        TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, color_mode());
        TIFFSetField(tif, TIFFTAG_SUBFILETYPE, 1);
        TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, color_channels());
        TIFFSetField(tif, TIFFTAG_RESOLUTIONUNIT, resolution_unit());
        // level-specific fields
        TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, width());
        TIFFSetField(tif, TIFFTAG_IMAGELENGTH, height());
        TIFFSetField(tif, TIFFTAG_TILEWIDTH, tile_width());
        TIFFSetField(tif, TIFFTAG_TILELENGTH, tile_height());
        TIFFSetField(tif, TIFFTAG_XRESOLUTION, x_resolution());
        TIFFSetField(tif, TIFFTAG_YRESOLUTION, y_resolution());
    }

    int tile_area() const {
        return tile_width() * tile_height();
    }

    int base_tile_area() const {
        return base_tile_width() * base_tile_height();
    }
};

void parse_region(openslide_t* slide, uint32_t* tile_buffer,
const uint32_t x, const uint32_t y, const TIFFLevelWriterSettings settings, uint8_t* out_buffer) {
    openslide_read_region(slide, tile_buffer, x, y, 0, settings.base_tile_width(), settings.base_tile_height());
    for (uint64_t i = 0; i < settings.base_tile_area(); i+=settings.magnification()){
        parse_pixel(tile_buffer, out_buffer, i);
    }
}


void write_base_level(TIFF* tif, openslide_t* slide, TIFFLevelWriterSettings settings) {
    settings.set_tiff_fields(tif);
    uint32_t* tile_buffer = (uint32_t*)malloc(settings.base_tile_area() * sizeof(uint32_t));
    uint8_t* output_buffer = (uint8_t*)malloc(settings.base_tile_area() * sizeof(uint8_t) * settings.color_channels());
    for (uint32_t x = 0; x < settings.base_width(); x+=settings.base_tile_width()) {
        for (uint32_t y = 0; y < settings.base_height(); y+=settings.base_tile_height()) {
            parse_region(slide, tile_buffer, x, y, settings, output_buffer);
            TIFFWriteTile(tif, (uint32_t*)output_buffer, x, y, 0, 0);
        }
    }
    free(tile_buffer);
    free(output_buffer);
}

void write_pyramidal_level(TIFF* tiff_file, openslide_t* slide, TIFFLevelWriterSettings settings, const unsigned int magnification_level) {
    settings.set_level(magnification_level);

    std::cout << settings.tile_width() << " " << settings.magnification() << std::endl;

    TIFFWriteDirectory(tiff_file);
    settings.set_tiff_fields(tiff_file);

    uint32_t* tile_buffer = (uint32_t*)malloc(settings.base_tile_area() * sizeof(uint32_t));
    uint8_t* temp_buffer = (uint8_t*)malloc(settings.base_tile_area() * sizeof(uint8_t) * settings.color_channels());
    uint8_t* output_buffer = (uint8_t*)malloc(settings.tile_area() * sizeof(uint8_t) * settings.color_channels());
    for (uint32_t x = 0; x < settings.base_width(); x+=settings.base_tile_width()) {
        for (uint32_t y = 0; y < settings.base_height(); y+=settings.base_tile_height()) {
            parse_region(slide, tile_buffer, x, y, settings, temp_buffer);
            for (uint64_t i = 0; i < settings.tile_width(); i++) {
                for (uint64_t j = 0; j < settings.tile_height(); j++) {
                    uint64_t row_index = i * settings.color_channels();
                    uint64_t column_index = j * settings.color_channels();
                    uint64_t pyramidal_cell_index = row_index + column_index * settings.tile_width();
                    uint64_t original_cell_index = row_index * settings.magnification() + column_index * settings.base_tile_width() * settings.magnification();
                    for (int color = 0; color < settings.color_channels(); color++) {
                        output_buffer[pyramidal_cell_index + color] = temp_buffer[original_cell_index + color];
                    }
                }
            }
            TIFFWriteTile(tiff_file, (uint32_t*)output_buffer, (uint32_t)(x * settings.inverse_magnification()), (uint32_t)(y * settings.inverse_magnification()), 0, 0);
        }
    }
    free(temp_buffer);
    free(tile_buffer);
    free(output_buffer);
}

int main(){
    // auto file_path = (
    //     std::filesystem::path("/media") /
    //     "Ric.FisicaSanitaria" /
    //     "Palazzo" /
    //     "Database" /
    //     "Pat_DB" /
    //     "-_17-8-2023_09-17-47.mrxs"
    // );
    auto file_path = (
        std::filesystem::path("/media") /
        "Ric.FisicaSanitaria" /
        "AAAshared" /
        "dataset" /
        "tiling_panda" /
        "train_images" /
        "0a0f8e20b1222b69416301444b117678.tiff"
    );
    auto output_path = (
        std::filesystem::path("/home") /
        "palazzogabriele" /
        "Desktop" /
        "cyolo_prediction_new.tiff"
    );

    if (!std::filesystem::exists(file_path)) {
        std::cout << "Specified file path (" <<
        file_path <<
        ") does not exist." << std::endl;
        return 1;
    }
    std::filesystem::create_directories(output_path.parent_path());

    int64_t width;
    int64_t height;
    openslide_t* slide;
    slide = openslide_open(file_path.c_str());
    openslide_get_level_dimensions(slide, 0, &width, &height);

    std::string vendor = openslide_get_property_value(slide, "openslide.vendor");
    std::cout << "Vendor: " << vendor << std::endl;

    float x_resolution = 1;
    float y_resolution = 1;
    uint16_t resunit = 0;
    if (vendor == "mirax") {
        x_resolution = 1. / atof(openslide_get_property_value(slide, "openslide.mpp-x")) * 10000;
        y_resolution = 1. / atof(openslide_get_property_value(slide, "openslide.mpp-y")) * 10000;
        resunit = RESUNIT_CENTIMETER;
    }
    else if (vendor == "generic-tiff") {
        TIFF* tifr = TIFFOpen(file_path.c_str(), "r");
        TIFFGetField(tifr, TIFFTAG_XRESOLUTION, &x_resolution);
        TIFFGetField(tifr, TIFFTAG_YRESOLUTION, &y_resolution);
        TIFFGetField(tifr, TIFFTAG_RESOLUTIONUNIT, &resunit);
        TIFFClose(tifr);
    }
    std::cout << x_resolution << std::endl;
    std::cout << y_resolution << std::endl;
    std::cout << resunit << std::endl;

    std::cout << "width: " << width << ", height: " << height << std::endl;

    const uint32_t tile_width = 4096;
    const uint32_t tile_height = 4096;

    TIFFWriterBaseSettings base_writer_settings;
    base_writer_settings.width = width;
    base_writer_settings.height = height;
    base_writer_settings.tile_width = tile_width;
    base_writer_settings.tile_height = tile_height;
    base_writer_settings.compression = COMPRESSION_LZW;
    base_writer_settings.color_mode = PHOTOMETRIC_RGB;
    base_writer_settings.color_channels = 3;
    base_writer_settings.x_resolution = x_resolution;
    base_writer_settings.y_resolution = y_resolution;
    base_writer_settings.resunit = resunit;

    TIFF* tif = TIFFOpen(output_path.c_str(), "w8");

    TIFFLevelWriterSettings base_level_settings = TIFFLevelWriterSettings(base_writer_settings, 0);
    for (int level = 0; level < 5; level++) {
        std::cout << "Writing level " << level << std::endl;
        if (level == 0) {
            write_base_level(tif, slide, base_level_settings);
        }
        else {
            write_pyramidal_level(tif, slide, base_level_settings, level);
        }
    }

    TIFFClose(tif);
    return 0;
}