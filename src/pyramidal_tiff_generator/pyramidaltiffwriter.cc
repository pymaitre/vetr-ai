#include "pyramidal_settings.h"
#include "pyramidal_writer.h"
#include <cmath>
#include <filesystem>
#include <glib.h>
#include <iostream>
#include <map>
#include <openslide.h>
#include <string>
#include <tiffio.h>

struct SlideResolution {
    double x_resolution = 1;
    double y_resolution = 1;
    uint16_t resunit = 0;
};

SlideResolution get_resolution_from_slide(openslide_t *slide) {
    std::string vendor =
        openslide_get_property_value(slide, "openslide.vendor");
    std::cout << "Vendor: " << vendor << std::endl;

    std::map<std::string, int> tiff_resolution_units{
        {"centimeter", RESUNIT_CENTIMETER}};

    float x_resolution = 1;
    float y_resolution = 1;
    uint16_t resunit = 0;
    if (vendor == "mirax") {
        x_resolution =
            1. / atof(openslide_get_property_value(slide, "openslide.mpp-x")) *
            10000;
        y_resolution =
            1. / atof(openslide_get_property_value(slide, "openslide.mpp-y")) *
            10000;
        resunit = RESUNIT_CENTIMETER;
    } else if (vendor == "generic-tiff") {
        x_resolution =
            atof(openslide_get_property_value(slide, "tiff.XResolution"));
        y_resolution =
            atof(openslide_get_property_value(slide, "tiff.YResolution"));
        const std::string tiff_resolution =
            openslide_get_property_value(slide, "tiff.ResolutionUnit");
        if (tiff_resolution_units.contains(tiff_resolution)) {
            resunit = tiff_resolution_units[tiff_resolution];
        } else {
            throw std::invalid_argument(
                "Unsupported value for tiff_resolution: " + tiff_resolution +
                ". Supported values are \"centimeter\".");
        }
    }
    SlideResolution slide_resolution;
    slide_resolution.x_resolution = x_resolution;
    slide_resolution.y_resolution = y_resolution;
    slide_resolution.resunit = resunit;
    return slide_resolution;
}

int main() {
    // auto file_path = (
    //     std::filesystem::path("/media") /
    //     "Ric.FisicaSanitaria" /
    //     "Palazzo" /
    //     "Database" /
    //     "Pat_DB" /
    //     "-_17-8-2023_09-17-47.mrxs"
    // );
    auto file_path = (std::filesystem::path("/media") / "Ric.FisicaSanitaria" /
                      "AAAshared" / "dataset" / "tiling_panda" /
                      "train_images" / "0a0f8e20b1222b69416301444b117678.tiff");
    auto output_path = (std::filesystem::path("/home") / "palazzogabriele" /
                        "Desktop" / "cyolo_prediction_new.tiff");

    if (!std::filesystem::exists(file_path)) {
        std::cout << "Specified file path (" << file_path << ") does not exist."
                  << std::endl;
        return 1;
    }
    std::filesystem::create_directories(output_path.parent_path());

    int64_t width;
    int64_t height;
    openslide_t *slide;
    slide = openslide_open(file_path.c_str());
    openslide_get_level_dimensions(slide, 0, &width, &height);

    auto resolution = get_resolution_from_slide(slide);
    std::cout << resolution.x_resolution << std::endl;
    std::cout << resolution.y_resolution << std::endl;
    std::cout << resolution.resunit << std::endl;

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
    base_writer_settings.x_resolution = resolution.x_resolution;
    base_writer_settings.y_resolution = resolution.y_resolution;
    base_writer_settings.resunit = resolution.resunit;

    TIFF *tif = TIFFOpen(output_path.c_str(), "w8");

    TIFFLevelWriterSettings base_level_settings =
        TIFFLevelWriterSettings(base_writer_settings, 0);
    for (int level = 0; level < 5; level++) {
        std::cout << "Writing level " << level << std::endl;
        if (level == 0) {
            write_base_level(tif, slide, base_level_settings);
        } else {
            write_pyramidal_level(tif, slide, base_level_settings, level);
        }
    }

    TIFFClose(tif);
    return 0;
}
