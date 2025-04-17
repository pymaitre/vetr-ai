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
#include <yaml-cpp/yaml.h>

struct SlideResolution {
    double x_resolution = 1;
    double y_resolution = 1;
    uint16_t resunit = 0;
};

std::string get_extension(const std::filesystem::path &p) {
    return p.extension().string();
}
const char *get_full_path(const std::filesystem::path &p) { return p.c_str(); }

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

void convert_slide(const std::filesystem::path &slide_path,
                   const std::filesystem::path &output_path) {
    if (!std::filesystem::exists(slide_path)) {
        throw std::filesystem::filesystem_error(
            "Specified file path does not exist.", slide_path,
            std::error_code(1, std::iostream_category()));
    }
    std::filesystem::create_directories(output_path.parent_path());

    int64_t width;
    int64_t height;
    openslide_t *slide;
    slide = openslide_open(slide_path.c_str());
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
}

int main(int argc, char **argv) {
    if (argc != 2) {
        throw std::invalid_argument("Must specify yaml path.");
    }
    auto yaml_path = std::filesystem::path(argv[1]);
    YAML::Node config = YAML::LoadFile(yaml_path);
    auto file_path =
        std::filesystem::path(config["image_path"].as<std::string>());
    auto output_path =
        std::filesystem::path(config["output_file_path"].as<std::string>());

    if (std::filesystem::is_directory(file_path)) {
        auto input_files = std::filesystem::directory_iterator{file_path};

        if (!std::filesystem::is_directory(output_path)) {
            throw std::invalid_argument(std::string("Output path (") +
                                        output_path.string() +
                                        ") must be a directory.");
        }
        for (auto const &image_path : input_files) {
            if (std::filesystem::is_directory(image_path)) {
                continue;
            }
            auto file_output_path =
                output_path / (file_path.stem().string() + ".tiff");
            convert_slide(image_path, output_path);
        }
    } else {
        if (std::filesystem::is_directory(output_path)) {
            std::string original_filename = file_path.stem().c_str();
            output_path = output_path / (original_filename + ".tiff");
        }
        convert_slide(file_path, output_path);
    }
    return 0;
}
