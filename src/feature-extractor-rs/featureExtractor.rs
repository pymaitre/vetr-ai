use openslide_rs::{OpenSlide, Size, Address, Region};
use image::{DynamicImage, GenericImageView, RgbaImage};
use std::{fs, fs::File, io::Write};
use std::time::Instant;
use rayon::prelude::*;

struct Features {
    mean: [f64; 3],
    variance: [f64; 3],
    skewness: [f64; 3],
}

impl Features {
    fn new() -> Self {
        Self {
            mean: [0.0; 3],
            variance: [0.0; 3],
            skewness: [0.0; 3],
        }
    }
}

fn compute_features(tile: &DynamicImage, mut mean_value: [f64; 3], mut var_value: [f64; 3], mut skewness_value: [f64; 3], num_pixels: u64) -> Features {
    let (width, height) = tile.dimensions();
    let block_size = (width * height) as u64;

    let mut s1 = [0.0; 3]; //accumulator for sum
    let mut s2 = [0.0; 3]; //accumulator for sum of squares
    let mut s3 = [0.0; 3]; //accumulator for sum of cubes
    
    // epsilon to avoid division by zero
    let epsilon = 1e-10;
    let total_pixels = num_pixels + block_size;

    // use a single loop to calculate the accumulators
    for y in 0..height {
        for x in 0..width {
            let pixel = tile.get_pixel(x, y);
            for i in 0..3 {
                let v = pixel.0[i] as f64;
                s1[i] += v; 
                s2[i] += v * v; 
                s3[i] += v * v * v; 
            }
        }
    }
    
    //if no valid pixels, return the current mean, variance and skewness
    if block_size == 0 {
        return Features { mean: mean_value, variance: var_value, skewness: skewness_value };
    }
    
    //compute mean, variance and skewness for the current tile
    for i in 0..3 {
        // compute block-level statistics
        let b_mean = s1[i] / block_size as f64;
        let b_variance = s2[i] / block_size as f64 - b_mean.powf(2.0);
        let m3 = s3[i] / block_size as f64 - 3.0 * b_mean * b_variance - b_mean.powf(3.0);
        let b_skewness = if b_variance > epsilon {
            m3 / b_variance.powf(1.5)
        } else {
            0.0 // avoid division by zero
        };

        // update the accumulated statistics
        if num_pixels == 0 {
            mean_value[i] = b_mean;
            var_value[i] = b_variance;
            skewness_value[i] = b_skewness;
        } else {
            let new_mean = (mean_value[i] * num_pixels as f64 + b_mean * block_size as f64) / total_pixels as f64;
            let delta = b_mean - mean_value[i];
            let new_variance = (var_value[i] * num_pixels as f64 + b_variance * block_size as f64) / total_pixels as f64
                + (delta.powf(2.0) * num_pixels as f64 * block_size as f64) / (total_pixels as f64).powf(2.0);

            let delta_cubed = delta.powf(3.0);
            let term1 = skewness_value[i] * var_value[i].powf(1.5) * num_pixels as f64;
            let term2 = b_skewness * b_variance.powf(1.5) * block_size as f64;
            let term3 = 3.0 * delta * (num_pixels as f64 * var_value[i] * block_size as f64 + mean_value[i] * block_size as f64 * var_value[i]) / total_pixels as f64;
            let term4 = delta_cubed * num_pixels as f64 * block_size as f64 * ((num_pixels as f64) - (block_size as f64)) / (total_pixels as f64).powf(2.0);
            let m3_new = (term1 + term2 + term3 + term4) / total_pixels as f64;
            let new_skewness = if new_variance > epsilon { m3_new / new_variance.powf(1.5) } else { 0.0 };

            mean_value[i] = new_mean;
            var_value[i] = new_variance;
            skewness_value[i] = new_skewness;
        }
    }

    Features { mean: mean_value, variance: var_value, skewness: skewness_value }
}

fn process_slide(wsi_path: &str, level: u32, stride: u32) -> Result<Features, String> {
    let slide = OpenSlide::new(wsi_path)
        .map_err(|e| format!("Failed to open WSI: {}", e))?; //open the WSI file and handle errors
    let dims = slide.get_level_dimensions(level)
        .map_err(|e| format!("Failed to get dimensions: {:?}", e))?;

    // prepare the coordinates for the tiles
    let tile_coords: Vec<(u32, u32)> = (0..(dims.h - stride))
        .step_by(stride as usize)
        .flat_map(|y| {
            (0..(dims.w - stride))
                .step_by(stride as usize)
                .map(move |x| (x, y))
        })
        .collect();

    let fold_identity = || (Features::new(), 0u64); //initial state of the fold

    // fold: each thread computes its own features
    let folded = tile_coords
        .par_iter()
        .try_fold(
            fold_identity,
            |(local_feat, local_pixels), &(x, y)| -> Result<(Features, u64), String> {
                let region = Region {
                    address: Address { x, y },
                    level,
                    size: Size { w: stride, h: stride },
                };
                let tile_data = slide
                    .read_region(&region)
                    .map_err(|e| format!("Failed to read region: {}", e))?;
                let image_data = RgbaImage::from_raw(stride, stride, tile_data)
                    .ok_or("Failed to create image from raw data")?;
                let img = DynamicImage::ImageRgba8(image_data);

                // Compute features for the tile updating the local features
                let updated_feat = compute_features(
                    &img,
                    local_feat.mean,
                    local_feat.variance,
                    local_feat.skewness,
                    local_pixels,
                );
                let updated_pixels = local_pixels + (stride * stride) as u64;
                Ok((updated_feat, updated_pixels))
            }
        );

    let reduce_identity = || (Features::new(), 0u64); //initial state of the reduce

    // merge the features from all threads
    let (global_features, _total_pixels) = folded
        .try_reduce(
            reduce_identity,
            |a, b| -> Result<(Features, u64), String> {
                let (feat1, count1) = a;
                let (feat2, count2) = b;
                let total = count1 + count2;
                let mut merged = Features::new();
                for i in 0..3 {
                    if total == 0 {
                        merged.mean[i] = 0.0;
                        merged.variance[i] = 0.0;
                        merged.skewness[i] = 0.0;
                    } else if count1 == 0 {
                        merged.mean[i] = feat2.mean[i];
                        merged.variance[i] = feat2.variance[i];
                        merged.skewness[i] = feat2.skewness[i];
                    } else if count2 == 0 {
                        merged.mean[i] = feat1.mean[i];
                        merged.variance[i] = feat1.variance[i];
                        merged.skewness[i] = feat1.skewness[i];
                    } else {
                        let total_f = total as f64;
                        let new_mean = (feat1.mean[i] * (count1 as f64) + feat2.mean[i] * (count2 as f64)) / total_f;
                        let delta = feat2.mean[i] - feat1.mean[i];
                        let new_variance = (feat1.variance[i] * (count1 as f64) + feat2.variance[i] * (count2 as f64))
                            / total_f
                            + (delta.powf(2.0) * (count1 as f64) * (count2 as f64)) / total_f.powf(2.0);
                        let new_skewness = (feat1.skewness[i] * (count1 as f64) + feat2.skewness[i] * (count2 as f64)) / total_f;
                        merged.mean[i] = new_mean;
                        merged.variance[i] = new_variance;
                        merged.skewness[i] = new_skewness;
                    }
                }
                Ok((merged, total))
            }
        )?; //return the error if any
    Ok(global_features)
}

fn process_directory(input_dir: &str, output_csv: &str, level: u32, stride: u32) -> Result<(), Box<dyn std::error::Error>> {
    // read and filter the input directory for TIFF files
    let entries: Vec<_> = fs::read_dir(input_dir)?
        .filter_map(|entry| entry.ok())
        .filter(|entry| entry.path().extension().and_then(|ext| ext.to_str()) == Some("tiff"))
        .collect();

    let mut file = File::create(output_csv).expect("Failed to create CSV file"); 
    writeln!(file, "slide,mean_R,mean_G,mean_B,var_R,var_G,var_B,skew_R,skew_G,skew_B").expect("Failed to write CSV header");

    let overall_start = Instant::now();
    for (i, entry) in entries.iter().enumerate() {
        let path = entry.path();
        let slide_name = path.file_stem().unwrap().to_str().unwrap();
        
        let slide_start = Instant::now();
        let features = process_slide(path.to_str().unwrap(), level, stride).map_err(|e| format!("Error processing slide {}: {}", slide_name, e))?;
        let slide_duration = slide_start.elapsed().as_secs_f64();
        println!("Processed: {} in {:.2} s", path.display(), slide_duration);

        writeln!(file, "{},{},{},{},{},{},{},{},{},{}",
            slide_name,
            features.mean[0], features.mean[1], features.mean[2],
            features.variance[0], features.variance[1], features.variance[2],
            features.skewness[0], features.skewness[1], features.skewness[2]
        ).expect("Failed to write CSV row"); //update a single row in the CSV file

        let elapsed_overall = overall_start.elapsed().as_secs_f64();
        let avg_per_slide = elapsed_overall / (i as f64 + 1.0); //mean time per slide
        let remaining_sec = avg_per_slide * ((entries.len() - i - 1) as f64);
        let hours = (remaining_sec as u64) / 3600;
        let minutes = ((remaining_sec as u64) % 3600) / 60;
        println!("Progress: {}/{}. Remaining time: {} h {} min", i + 1, entries.len(), hours, minutes);
    }
    Ok(()) //return Ok if everything is fine
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: {} <input_dir> <output_csv>", args[0]);
        std::process::exit(1);
    }
    let input_dir = &args[1];
    let output_csv = &args[2];

    let level = 0;
    let stride = 512;
    
    process_directory(input_dir, output_csv, level, stride)?;
    println!("Feature extraction completed.");
    Ok(()) 
}