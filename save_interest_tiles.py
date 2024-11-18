import numpy as np
import tifffile as tiff

###########################################################

def save_interest_tiles(orig_tile_dir_name, tiles, level, max_mean=230, min_mean=190, min_std=10,
                    max_slide = 999999,
#                   normalize = False, norm_tile_dir_name = None,
#                   H_tile_dir_name = None, E_tile_dir_name = None
                        ):
    counter = 0
    tiles = tiles
    cols, rows = tiles.level_tiles[level]
    for row in range(rows):
        for col in range(cols):
            tile_name = str(col) + "_" + str(row)
            #tile_name = os.path.join(tile_dir, '%d_%d' % (col, row))
            #print("Now processing tile with title: ", tile_name)
            temp_tile = tiles.get_tile(level, (col, row))
            temp_tile_RGB = temp_tile.convert('RGB')
            temp_tile_np = np.array(temp_tile_RGB)
            #Save original tile
            #tiff.imsave(orig_tile_dir_name+tile_name + "_original.tif", temp_tile_np)
            if counter >= max_slide:
                print(str(max_slide) + " saved! Interrupting code")
                return
            elif temp_tile_np.mean() < max_mean and temp_tile_np.mean() > min_mean and temp_tile_np.std() > min_std:
                print("Processing tile number:", tile_name)
                #temp_tile_np.save(orig_tile_dir_name + "_" + tile_name + ".jpg")
                
                tiff.imsave(orig_tile_dir_name + "_" + tile_name + '.tif', temp_tile_np)
                counter += 1
#                if normalize == True:
#                  norm_img, H_img, E_img = norm_HnE(temp_tile_np, Io=240, alpha=1, beta=0.15)
#                   tiff.imsave(norm_tile_dir_name+tile_name + "_norm.tif", norm_img)
#                   tiff.imsave(H_tile_dir_name+tile_name + "_H.tif", H_img)
#                   tiff.imsave(E_tile_dir_name+tile_name + "_E.tif", E_img)
            else:
                print("NOT PROCESSING TILE:", tile_name)