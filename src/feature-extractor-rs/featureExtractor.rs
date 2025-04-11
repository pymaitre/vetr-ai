use openslide_rs::{OpenSlide, Size, Address, Region};
use image::{DynamicImage, GenericImageView, RgbaImage};
use std::{fs, fs::File, io::Write};
use std::time::Instant;
use rayon::prelude::*;
use std::sync::Mutex;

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
    let total_pixels = num_pixels + block_size;

    let mut block_mean = [0.0; 3];
    let mut block_variance = [0.0; 3];
    let mut block_skewness = [0.0; 3];

    for i in 0..3 {
        // Collect all channel data at once
        //let channel_sums = [0.0; 3];
        let mut sum = 0.0;
        
        // First pass: calculate means
        for pixel in tile.pixels() {
            let channels = pixel.2;
            //channel_sums[i] += channels[i] as f64;
            sum += channels[i] as f64;
        }
        
        block_mean[i] = sum / block_size as f64;
        
        // Second pass: calculate variance and skewness
        let mut var_sum = 0.0;
        let mut skew_sum = 0.0;
        
        for pixel in tile.pixels() {
            let channels = pixel.2;
            let diff = channels[i] as f64 - block_mean[i];
            let diff_squared = diff * diff;
            var_sum += diff_squared;
            skew_sum += diff_squared * diff;
        }
        
        block_variance[i] = var_sum / block_size as f64;
        //block_skewness[i] = skew_sum / (block_variance[i].powf(1.5) * block_size as f64);
        let epsilon = 1e-10; // Small value to avoid division by zero
        if block_variance[i] > epsilon {
            block_skewness[i] = skew_sum / (block_variance[i].powf(1.5) * block_size as f64);
        } else {
            block_skewness[i] = 0.0; // Set skewness to 0 if variance is zero
        }

        if num_pixels == 0 {
            mean_value[i] = block_mean[i];
            var_value[i] = block_variance[i];
            skewness_value[i] = block_skewness[i];
        } else {
            let new_mean = (mean_value[i] * num_pixels as f64 + block_mean[i] * block_size as f64) / total_pixels as f64;
            let delta_mean = block_mean[i] - mean_value[i];
            let new_variance = (var_value[i] * num_pixels as f64 + block_variance[i] * block_size as f64) / total_pixels as f64
                + (delta_mean.powf(2.0) * num_pixels as f64 * block_size as f64) / (total_pixels as f64).powf(2.0);

            let delta_mean_cubed = delta_mean.powf(3.0);
            let term1 = skewness_value[i] * (var_value[i].powf(1.5)) * num_pixels as f64;
            let term2 = block_skewness[i] * (block_variance[i].powf(1.5)) * block_size as f64;
            let term3 = 3.0 * delta_mean * (num_pixels as f64 * block_variance[i] * block_size as f64 + mean_value[i] * block_size as f64 * block_variance[i]) / total_pixels as f64;
            let term4 = delta_mean_cubed * num_pixels as f64 * block_size as f64 * (num_pixels as f64 - block_size as f64) / (total_pixels as f64).powf(2.0);

            let m3 = (term1 + term2 + term3 + term4) / total_pixels as f64;
            let new_skewness = if new_variance > 0.0 { m3 / (new_variance.powf(1.5)) } else { 0.0 };

            mean_value[i] = new_mean;
            var_value[i] = new_variance;
            skewness_value[i] = new_skewness;
        }
    }

    Features { mean: mean_value, variance: var_value, skewness: skewness_value }
}

fn process_slide(wsi_path: &str, level: u32, stride: u32) -> Features {
    let slide = OpenSlide::new(wsi_path).expect("Failed to open WSI");
    let dims = slide.get_level_dimensions(level).unwrap();

    // Prepariamo una lista di coordinate (x, y) per tutti i tile
    let tile_coords: Vec<(u32, u32)> = (0..(dims.h - stride))
        .step_by(stride as usize)
        .flat_map(|y| {
            (0..(dims.w - stride))
                .step_by(stride as usize)
                .map(move |x| (x, y))
        })
        .collect();

    // initialize a global value to accumulate features 
    let global = Mutex::new((Features::new(), 0u64)); // (global_features, global_pixels)

    // use rayon to parallelize the processing of tiles
    // each thread will process a tile and update the global accumulator
    // using a mutex to ensure thread safety
    tile_coords.par_iter().for_each(|&(x, y)| {
        let region = Region {
            address: Address { x, y },
            level,
            size: Size { w: stride, h: stride },
        };
        let tile_data = slide.read_region(&region).expect("Failed to read region");
        let img = DynamicImage::ImageRgba8(
            RgbaImage::from_raw(stride, stride, tile_data)
                .expect("Failed to create image from raw data"),
        );

        // compute features for the tile blocking the mutex for thread safety
        let mut guard = global.lock().unwrap();
        let (ref mut acc_features, ref mut acc_pixels) = *guard;
        *acc_features = compute_features(&img,
                                         acc_features.mean,
                                         acc_features.variance,
                                         acc_features.skewness,
                                         *acc_pixels);
        *acc_pixels += (stride * stride) as u64;
    });

    // extract the final features from the global accumulator
    let (global_features, _) = global.into_inner().unwrap();
    global_features
}

fn process_directory(input_dir: &str, output_csv: &str, level: u32, stride: u32) {
    // read and filters the input directory for TIFF files
    let entries: Vec<_> = fs::read_dir(input_dir).expect("Failed to read input directory")
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("tiff") {
                Some(entry)
            } else {
                None
            }
        }).collect();

    let total = entries.len();

    // creates the current csv file
    let mut file = File::create(output_csv).expect("Failed to create CSV file");
    writeln!(file, "slide,mean_R,mean_G,mean_B,var_R,var_G,var_B,skew_R,skew_G,skew_B").expect("Failed to write CSV header");

    let overall_start = Instant::now();
    for (i, entry) in entries.iter().enumerate() {
        let path = entry.path(); // current slide path
        let slide_name = path.file_stem().unwrap().to_str().unwrap(); // slide name without extension
        
        let slide_start = Instant::now(); // start time for the current slide
        let features = process_slide(path.to_str().unwrap(), level, stride);
        let slide_duration = slide_start.elapsed().as_secs_f64(); 
        println!("Processed: {} in {:.2} s", path.display(), slide_duration); //print the duration of processing

        // write the features to the CSV file
        writeln!(file, "{},{},{},{},{},{},{},{},{},{}",
            slide_name,
            features.mean[0], features.mean[1], features.mean[2],
            features.variance[0], features.variance[1], features.variance[2],
            features.skewness[0], features.skewness[1], features.skewness[2]
        ).expect("Failed to write CSV row");

        // compute mean time value and estimates remaining time
        let elapsed_overall = overall_start.elapsed().as_secs_f64();
        let avg_per_slide = elapsed_overall / (i as f64 + 1.0);
        let remaining_sec = avg_per_slide * ((total - i - 1) as f64);
        let hours = (remaining_sec as u64) / 3600;
        let minutes = ((remaining_sec as u64) % 3600) / 60;
        println!("Progress: {}/{}. Remaining time: {} h {} min", i + 1, total, hours, minutes);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: {} <input_dir> <output_csv>", args[0]);
        std::process::exit(1);
    }
    let input_dir = &args[1];
    let output_csv = &args[2];
    
    // set the parameters for the feature extraction
    let level = 0;
    let stride = 512;
    
    process_directory(input_dir, output_csv, level, stride);
    println!("Feature extraction completed.");
}
