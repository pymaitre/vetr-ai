#ifndef __PYRAMIDAL_SETTINGS_H__
#define __PYRAMIDAL_SETTINGS_H__

#include <tiffio.h>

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
    TIFFLevelWriterSettings(TIFFWriterBaseSettings base_settings, int level);

    int magnification() const;
    double inverse_magnification() const;
    void set_level(int level);
    int level() const;
    uint32_t width() const;
    uint32_t height() const;
    uint32_t base_width() const;
    uint32_t base_height() const;
    uint32_t tile_width() const;
    uint32_t tile_height() const;
    uint32_t base_tile_width() const;
    uint32_t base_tile_height() const;
    float x_resolution() const;
    float y_resolution() const;

    // base fields
    int compression() const;
    int color_mode() const;
    int color_channels() const;
    uint16_t resolution_unit() const;

    void set_tiff_fields(TIFF *tif);

    int tile_area() const;

    int base_tile_area() const;
};

#endif
