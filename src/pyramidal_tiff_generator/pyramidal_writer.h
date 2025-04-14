#ifndef __PYRAMIDAL_WRITER_H__
#define __PYRAMIDAL_WRITER_H__

#include "pyramidal_settings.h"
#include <openslide.h>

void write_base_level(TIFF *tif, openslide_t *slide,
                      TIFFLevelWriterSettings settings);
void write_pyramidal_level(TIFF *tif, openslide_t *slide,
                           TIFFLevelWriterSettings settings,
                           unsigned int magnification_level);

#endif
