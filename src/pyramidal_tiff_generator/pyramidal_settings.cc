#include "pyramidal_settings.h"
#include <cmath>

TIFFLevelWriterSettings::TIFFLevelWriterSettings(
    TIFFWriterBaseSettings settings, int level) {
    magnification_factor_ = 4;
    base_settings_ = settings;
    set_level(level);
}

int TIFFLevelWriterSettings::magnification() const { return magnification_; }
double TIFFLevelWriterSettings::inverse_magnification() const {
    return inverse_magnification_;
}
void TIFFLevelWriterSettings::set_level(int level) {
    level_ = level;
    magnification_ = pow(magnification_factor_, level_);
    inverse_magnification_ = 1. / magnification_;
}
int TIFFLevelWriterSettings::level() const { return level_; }
uint32_t TIFFLevelWriterSettings::width() const {
    return base_settings_.width * inverse_magnification();
}
uint32_t TIFFLevelWriterSettings::height() const {
    return base_settings_.height * inverse_magnification();
}
uint32_t TIFFLevelWriterSettings::base_width() const {
    return base_settings_.width;
}
uint32_t TIFFLevelWriterSettings::base_height() const {
    return base_settings_.height;
}
uint32_t TIFFLevelWriterSettings::tile_width() const {
    return base_settings_.tile_width * inverse_magnification();
}
uint32_t TIFFLevelWriterSettings::tile_height() const {
    return base_settings_.tile_height * inverse_magnification();
}
uint32_t TIFFLevelWriterSettings::base_tile_width() const {
    return base_settings_.tile_width;
}
uint32_t TIFFLevelWriterSettings::base_tile_height() const {
    return base_settings_.tile_height;
}
float TIFFLevelWriterSettings::x_resolution() const {
    return base_settings_.x_resolution * inverse_magnification();
}
float TIFFLevelWriterSettings::y_resolution() const {
    return base_settings_.y_resolution * inverse_magnification();
}

int TIFFLevelWriterSettings::compression() const {
    return base_settings_.compression;
}
int TIFFLevelWriterSettings::color_mode() const {
    return base_settings_.color_mode;
}
int TIFFLevelWriterSettings::color_channels() const {
    return base_settings_.color_channels;
}
uint16_t TIFFLevelWriterSettings::resolution_unit() const {
    return base_settings_.resunit;
}

void TIFFLevelWriterSettings::set_tiff_fields(TIFF *tif) {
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

int TIFFLevelWriterSettings::tile_area() const {
    return tile_width() * tile_height();
}

int TIFFLevelWriterSettings::base_tile_area() const {
    return base_tile_width() * base_tile_height();
}
