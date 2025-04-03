#include <iostream>
#include <openslide.h>
#include <tiffio.h>
#include <glib.h>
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
        // Unusual case.
        r = 255 * ((pixel >> 16) & 0xff) / a;
        g = 255 * ((pixel >> 8) & 0xff) / a;
        b = 255 * (pixel & 0xff) / a;
    }
    // Unusual case.
    *(output_buffer + pixel_number*3) = r;
    *(output_buffer + pixel_number*3 + 1) = g;
    *(output_buffer + pixel_number*3 + 2) = b;
}

int main(){
    // const char* file_path = "/media/Ric.FisicaSanitaria/Palazzo/Database/Pat_DB/-_17-8-2023_09-17-47.mrxs";
    const char* file_path = "/media/Ric.FisicaSanitaria/AAAshared/dataset/tiling_panda/train_images/0a0f8e20b1222b69416301444b117678.tiff";
    const char* output_path = "/home/palazzogabriele/Desktop/cyolo_prediction_new.tiff";
    int slide_level = 0;
    int64_t width;
    int64_t height;
    openslide_t* slide;
    slide = openslide_open(file_path);
    openslide_get_level_dimensions(slide, 0, &width, &height);

    // height = 1024;
    std::cout << "width: " << width << ", height: " << height << std::endl;

    uint32_t tile_width = 1024;//8192;
    uint32_t tile_height = 1024;//8192;
    // width = tile_width;
    // height = tile_height;

    // TIFF* tifr = TIFFOpen(file_path, "r");
    // float mppx = 0;
    // float mppy = 0;
    // uint16_t resunit = 0;
    // TIFFGetField(tifr, TIFFTAG_XRESOLUTION, &mppx);
    // TIFFGetField(tifr, TIFFTAG_YRESOLUTION, &mppy);
    // TIFFGetField(tifr, TIFFTAG_RESOLUTIONUNIT, &resunit);
    // TIFFClose(tifr);

    TIFF* tif = TIFFOpen(output_path, "w8");
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, width);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, height);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 8);
    // TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_JPEG);
    TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_LZW);
    TIFFSetField(tif, TIFFTAG_TILEWIDTH, tile_width);
    TIFFSetField(tif, TIFFTAG_TILELENGTH, tile_height);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
    TIFFSetField(tif, TIFFTAG_SUBFILETYPE, 1);
    // TIFFSetField(tif, TIFFTAG_SUBIFD, 1);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 3);
    // TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    // TIFFSetField(tif, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    // TIFFSetField(tif, TIFFTAG_XRESOLUTION, mppx);
    // TIFFSetField(tif, TIFFTAG_YRESOLUTION, mppy);
    // TIFFSetField(tif, TIFFTAG_RESOLUTIONUNIT, resunit);

    uint32_t* tile_buffer = (uint32_t*)malloc(tile_width * tile_height * sizeof(uint32_t));
    uint8_t* output_buffer = (uint8_t*)malloc(tile_width * tile_height * sizeof(uint8_t) * 3);
    for (uint32_t x = 0; x < width; x+=tile_width) {
        std::cout << x << std::endl;
        for (uint32_t y = 0; y < height; y+=tile_height) {
            // if (x + tile_width >= width)
            //     std::cout << "x fuori" << std::endl;
            // if (y + tile_height >= height)
            //     std::cout << "y fuori" << std::endl;
            openslide_read_region(slide, tile_buffer, x, y, 0, tile_width, tile_height);
            for (uint64_t i = 0; i < tile_width * tile_height; i++){
                parse_pixel(tile_buffer, output_buffer, i);
            }
            TIFFWriteTile(tif, (uint32_t*)output_buffer, x, y, 0, 0);
        }
    }
    free(tile_buffer);
    free(output_buffer);

    int magnification_level = 1;
    int magnification_factor = 4;
    uint32_t level_tile_width = tile_width / magnification_factor;
    uint32_t level_tile_height = tile_width / magnification_factor;
    TIFFWriteDirectory(tif);
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, width / magnification_factor);
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, height / magnification_factor);
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 8);
    // TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_JPEG);
    TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_LZW);
    TIFFSetField(tif, TIFFTAG_TILEWIDTH, level_tile_width);
    TIFFSetField(tif, TIFFTAG_TILELENGTH, level_tile_width);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
    TIFFSetField(tif, TIFFTAG_SUBFILETYPE, 1);
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 3);
    // TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    // TIFFSetField(tif, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    // TIFFSetField(tif, TIFFTAG_XRESOLUTION, mppx / magnification_factor);
    // TIFFSetField(tif, TIFFTAG_YRESOLUTION, mppy / magnification_factor);
    // TIFFSetField(tif, TIFFTAG_RESOLUTIONUNIT, resunit);

    tile_buffer = (uint32_t*)malloc(tile_width * tile_height * sizeof(uint32_t));
    uint8_t* temp_buffer = (uint8_t*)malloc(tile_width * tile_height * sizeof(uint8_t) * 3);
    output_buffer = (uint8_t*)malloc(level_tile_width * level_tile_height * sizeof(uint8_t) * 3);
    for (uint32_t x = 0; x < width; x+=tile_width) {
        std::cout << x << std::endl;
        for (uint32_t y = 0; y < height; y+=tile_height) {
            // if (x + tile_width >= width)
            //     std::cout << "x fuori" << std::endl;
            // if (y + tile_height >= height)
            //     std::cout << "y fuori" << std::endl;
            openslide_read_region(slide, tile_buffer, x, y, 0, tile_width, tile_height);
            for (uint64_t i = 0; i < tile_width * tile_height; i+=magnification_factor){
                parse_pixel(tile_buffer, temp_buffer, i);
            }
            // cv::Mat high_res(level_tile_height, level_tile_width, CV_8UC3, temp_buffer);
            // cv::Mat output_img;
            // pyrDown(high_res, output_img, Size(high_res.cols/magnification_factor, high_res.rows/magnification_factor));
            for (uint64_t i = 0; i < level_tile_height * level_tile_width * 3; i++)
                *(output_buffer + i) = 255;
            for (uint64_t i = 0; i < level_tile_width; i++) {
                for (uint64_t j = 0; j < level_tile_height; j++) {
                    *(output_buffer + i*3 + j*level_tile_width*3) = *(temp_buffer + i*3*magnification_factor + j*level_tile_width*magnification_factor*magnification_factor*3);
                    *(output_buffer + i*3 + j*level_tile_width*3 + 1) = *(temp_buffer + i*3*magnification_factor + j*level_tile_width*magnification_factor*magnification_factor*3 + 1);
                    *(output_buffer + i*3 + j*level_tile_width*3 + 2) = *(temp_buffer + i*3*magnification_factor + j*level_tile_width*magnification_factor*magnification_factor*3 + 2);
                    // *(output_buffer + i*level_tile_height*3 + j*3) = *(temp_buffer + i*3*level_tile_height*magnification_factor + j*magnification_factor*3);
                    // *(output_buffer + i*level_tile_height*3 + j*3 + 1) = *(temp_buffer + i*3*level_tile_height*magnification_factor + j*magnification_factor*3 + 1);
                    // *(output_buffer + i*level_tile_height*3 + j*3 + 2) = *(temp_buffer + i*3*level_tile_height*magnification_factor + j*magnification_factor*3 + 2);
                    // int cell_index = i*3 + 3*level_tile_width;
                    // *(output_buffer + cell_index) = 128;
                    // *(output_buffer + cell_index + 1) = 128;
                    // *(output_buffer + cell_index + 2) = 128;
                    // break;
                }
                // break;
            }
            TIFFWriteTile(tif, (uint32_t*)output_buffer, x/magnification_factor, y/magnification_factor, 0, 0);
        }
    }
    free(temp_buffer);
    free(tile_buffer);
    free(output_buffer);

    // magnification_level = 2;
    // magnification_factor = 4*magnification_level;
    // level_tile_width = tile_width / magnification_factor;
    // level_tile_height = tile_width / magnification_factor;
    // TIFFWriteDirectory(tif);
    // TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, width / magnification_factor);
    // TIFFSetField(tif, TIFFTAG_IMAGELENGTH, height / magnification_factor);
    // TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, 8);
    // TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_JPEG);
    // TIFFSetField(tif, TIFFTAG_TILEWIDTH, level_tile_width);
    // TIFFSetField(tif, TIFFTAG_TILELENGTH, level_tile_height);
    // TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
    // TIFFSetField(tif, TIFFTAG_SUBFILETYPE, 1);
    // TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, 3);
    // // TIFFSetField(tif, TIFFTAG_XRESOLUTION, mppx / magnification_factor);
    // // TIFFSetField(tif, TIFFTAG_YRESOLUTION, mppy / magnification_factor);
    // // TIFFSetField(tif, TIFFTAG_RESOLUTIONUNIT, resunit);

    // tile_buffer = (uint32_t*)malloc(tile_width * tile_height * sizeof(uint32_t));
    // temp_buffer = (uint8_t*)malloc(tile_width * tile_height * sizeof(uint8_t) * 3);
    // output_buffer = (uint8_t*)malloc(level_tile_width * level_tile_height * sizeof(uint8_t) * 3);
    // for (uint32_t x = 0; x < width; x+=tile_width) {
    //     std::cout << x << std::endl;
    //     for (uint32_t y = 0; y < height; y+=tile_height) {
    //         openslide_read_region(slide, tile_buffer, x, y, 0, tile_width, tile_height);
    //         for (uint64_t i = 0; i < tile_width * tile_height; i+=magnification_factor){
    //             parse_pixel(tile_buffer, temp_buffer, i);
    //         }
    //         for (uint64_t i = 0; i < level_tile_width; i++) {
    //             for (uint64_t j = 0; j < level_tile_height; j++) {
    //                 *(output_buffer + i*3 + j*level_tile_width*3) = *(temp_buffer + i*3*magnification_factor + j*level_tile_width*magnification_factor*3);
    //                 *(output_buffer + i*3 + j*level_tile_width*3 + 1) = *(temp_buffer + i*3*magnification_factor + j*level_tile_width*magnification_factor*3 + 1);
    //                 *(output_buffer + i*3 + j*level_tile_width*3 + 2) = *(temp_buffer + i*3*magnification_factor + j*level_tile_width*magnification_factor*3 + 2);
    //             }
    //         }
    //         TIFFWriteTile(tif, (uint32_t*)output_buffer, x/magnification_factor, y/magnification_factor, 0, 0);
    //     }
    // }
    // free(temp_buffer);
    // free(tile_buffer);
    // free(output_buffer);
    TIFFClose(tif);
    return 0;
}