use anyhow::{Context, Result};
use fast_image_resize as fir;
use image::{Rgb, RgbImage};
use ndarray::Array4;
use ort::session::Session;
use ort::value::TensorRef;

/// Standard ArcFace 5-point canonical destination landmarks for 112x112 alignment.
pub const ARCFACE_DST: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

#[derive(Debug, Clone)]
pub struct DetectedFace {
    pub box_xywh: [f32; 4],
    pub landmarks: [[f32; 2]; 5],
    pub score: f32,
}

/// Preprocess RGB image into YuNet 640x640 BGR float32 NCHW with right/bottom zero padding.
/// Returns (tensor, scale) where original_coord = model_coord / scale.
pub fn yunet_preprocess(img: &RgbImage, target: u32) -> (Array4<f32>, f32) {
    let (w, h) = img.dimensions();
    let max_dim = w.max(h) as f32;
    let scale = (target as f32) / max_dim;
    let nw = ((w as f32 * scale).round() as u32).clamp(1, target);
    let nh = ((h as f32 * scale).round() as u32).clamp(1, target);

    // Zero-clone view + fast SIMD resize (Nearest is ~5x faster on 3x downscales and keeps YuNet >0.90)
    let src_view = fir::images::ImageRef::new(w, h, img.as_raw(), fir::PixelType::U8x3)
        .expect("fir view");
    let mut dst_img = fir::images::Image::new(nw, nh, fir::PixelType::U8x3);
    let mut resizer = fir::Resizer::new();
    let opts = fir::ResizeOptions::new().resize_alg(fir::ResizeAlg::Nearest);
    resizer.resize(&src_view, &mut dst_img, &opts).expect("fir resize");

    let mut tensor = Array4::<f32>::zeros((1, 3, target as usize, target as usize));
    let plane = (target as usize) * (target as usize);
    let dst_raw = dst_img.buffer();
    let t_slice = tensor.as_slice_mut().unwrap();
    let tw = target as usize;
    let nwu = nw as usize;
    let nhu = nh as usize;
    let (p0, rest) = t_slice.split_at_mut(plane);
    let (p1, p2) = rest.split_at_mut(plane);
    for y in 0..nhu {
        let row_t = y * tw;
        let row_s = y * nwu * 3;
        for x in 0..nwu {
            let si = row_s + x * 3;
            let ti = row_t + x;
            // OpenCV YuNet expects BGR [0..255] float32
            p0[ti] = dst_raw[si + 2] as f32;
            p1[ti] = dst_raw[si + 1] as f32;
            p2[ti] = dst_raw[si] as f32;
        }
    }
    (tensor, scale)
}

fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ax2 = a[0] + a[2];
    let ay2 = a[1] + a[3];
    let bx2 = b[0] + b[2];
    let by2 = b[1] + b[3];
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let union = a[2] * a[3] + b[2] * b[3] - inter;
    if union <= 1e-6 { 0.0 } else { inter / union }
}

pub fn nms(mut faces: Vec<DetectedFace>, iou_thresh: f32, top_k: usize) -> Vec<DetectedFace> {
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<DetectedFace> = Vec::new();
    'outer: for cand in faces {
        for kept in &keep {
            if iou(&cand.box_xywh, &kept.box_xywh) > iou_thresh {
                continue 'outer;
            }
        }
        keep.push(cand);
        if keep.len() >= top_k {
            break;
        }
    }
    keep.sort_by(|a, b| (b.box_xywh[2] * b.box_xywh[3]).total_cmp(&(a.box_xywh[2] * a.box_xywh[3])));
    keep
}

pub fn detect_yunet(
    sess: &mut Session,
    img: &RgbImage,
    score_thresh: f32,
    nms_thresh: f32,
    top_k: usize,
) -> Result<Vec<DetectedFace>> {
    const TARGET: u32 = 640;
    let (input, scale) = yunet_preprocess(img, TARGET);
    let inv = 1.0 / scale;
    let outputs = sess
        .run(ort::inputs!["input" => TensorRef::from_array_view(([1usize, 3, TARGET as usize, TARGET as usize], input.as_slice().unwrap()))?])
        .context("YuNet inference failed")?;

    let mut dets: Vec<DetectedFace> = Vec::new();
    for stride in [8usize, 16, 32] {
        let cols = (TARGET as usize) / stride;
        let rows = (TARGET as usize) / stride;

        let (_, cls) = outputs[format!("cls_{stride}").as_str()].try_extract_tensor::<f32>()?;
        let (_, obj) = outputs[format!("obj_{stride}").as_str()].try_extract_tensor::<f32>()?;
        let (_, bbox) = outputs[format!("bbox_{stride}").as_str()].try_extract_tensor::<f32>()?;
        let (_, kps) = outputs[format!("kps_{stride}").as_str()].try_extract_tensor::<f32>()?;

        let s_f = stride as f32;
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let cv = cls[idx].clamp(0.0, 1.0);
                let ov = obj[idx].clamp(0.0, 1.0);
                let score = (cv * ov).sqrt();
                if score < score_thresh {
                    continue;
                }
                let bo = idx * 4;
                let cx = (c as f32 + bbox[bo]) * s_f;
                let cy = (r as f32 + bbox[bo + 1]) * s_f;
                let bw = bbox[bo + 2].exp() * s_f;
                let bh = bbox[bo + 3].exp() * s_f;
                let x1 = (cx - bw * 0.5) * inv;
                let y1 = (cy - bh * 0.5) * inv;

                let ko = idx * 10;
                let mut lmk = [[0.0f32; 2]; 5];
                for k in 0..5 {
                    lmk[k][0] = (c as f32 + kps[ko + k * 2]) * s_f * inv;
                    lmk[k][1] = (r as f32 + kps[ko + k * 2 + 1]) * s_f * inv;
                }

                dets.push(DetectedFace {
                    box_xywh: [x1, y1, bw * inv, bh * inv],
                    landmarks: lmk,
                    score,
                });
            }
        }
    }

    Ok(nms(dets, nms_thresh, top_k))
}

/// Closed-form 2D similarity transform (src -> dst):
/// dst_x = a*src_x - b*src_y + tx
/// dst_y = b*src_x + a*src_y + ty
/// Returns inverse mapping (dst -> src) for clean bilinear warp.
fn similarity_transform_inv(src: &[[f32; 2]; 5], dst: &[[f32; 2]; 5]) -> (f32, f32, f32, f32) {
    let n = 5.0f32;
    let mut msx = 0.0;
    let mut msy = 0.0;
    let mut mdx = 0.0;
    let mut mdy = 0.0;
    for i in 0..5 {
        msx += src[i][0];
        msy += src[i][1];
        mdx += dst[i][0];
        mdy += dst[i][1];
    }
    msx /= n; msy /= n; mdx /= n; mdy /= n;

    let mut num_a = 0.0;
    let mut num_b = 0.0;
    let mut denom = 0.0;
    for i in 0..5 {
        let sx = src[i][0] - msx;
        let sy = src[i][1] - msy;
        let dx = dst[i][0] - mdx;
        let dy = dst[i][1] - mdy;
        num_a += sx * dx + sy * dy;
        num_b += sx * dy - sy * dx;
        denom += sx * sx + sy * sy;
    }
    let denom = denom.max(1e-6);
    let a = num_a / denom;
    let b = num_b / denom;
    let tx = mdx - (a * msx - b * msy);
    let ty = mdy - (b * msx + a * msy);

    // Invert [[a, -b], [b, a]] -> [[a, b], [-b, a]] / det
    let det = (a * a + b * b).max(1e-6);
    let ia = a / det;
    let ib = b / det;
    let itx = -(ia * tx + ib * ty);
    let ity = -(-ib * tx + ia * ty);
    (ia, ib, itx, ity)
}

pub fn align_face_5pt(img: &RgbImage, landmarks: &[[f32; 2]; 5], out_size: u32) -> RgbImage {
    let scale = out_size as f32 / 112.0;
    let mut dst = ARCFACE_DST;
    for p in &mut dst {
        p[0] *= scale;
        p[1] *= scale;
    }
    let (ia, ib, itx, ity) = similarity_transform_inv(landmarks, &dst);
    let (iw, ih) = img.dimensions();
    let max_x = (iw as f32) - 1.0;
    let max_y = (ih as f32) - 1.0;

    let mut out = RgbImage::new(out_size, out_size);
    for dy in 0..out_size {
        for dx in 0..out_size {
            let x = dx as f32;
            let y = dy as f32;
            let sx = ia * x + ib * y + itx;
            let sy = -ib * x + ia * y + ity;
            if sx < 0.0 || sy < 0.0 || sx >= max_x || sy >= max_y {
                out.put_pixel(dx, dy, Rgb([0, 0, 0]));
                continue;
            }
            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;
            let p00 = img.get_pixel(x0, y0);
            let p10 = img.get_pixel((x0 + 1).min(iw - 1), y0);
            let p01 = img.get_pixel(x0, (y0 + 1).min(ih - 1));
            let p11 = img.get_pixel((x0 + 1).min(iw - 1), (y0 + 1).min(ih - 1));
            let mut rgb = [0u8; 3];
            for c in 0..3 {
                let v = (1.0 - fx) * (1.0 - fy) * p00[c] as f32
                    + fx * (1.0 - fy) * p10[c] as f32
                    + (1.0 - fx) * fy * p01[c] as f32
                    + fx * fy * p11[c] as f32;
                rgb[c] = v.round().clamp(0.0, 255.0) as u8;
            }
            out.put_pixel(dx, dy, Rgb(rgb));
        }
    }
    out
}

pub fn blur_score(aligned: &RgbImage) -> f64 {
    let (w, h) = aligned.dimensions();
    let mut gray = vec![0.0f64; (w * h) as usize];
    for (x, y, px) in aligned.enumerate_pixels() {
        gray[(y * w + x) as usize] = 0.299 * px[0] as f64 + 0.587 * px[1] as f64 + 0.114 * px[2] as f64;
    }
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut cnt = 0.0f64;
    let wu = w as usize;
    for y in 1..(h as usize - 1) {
        for x in 1..(wu - 1) {
            let lap = gray[(y - 1) * wu + x]
                + gray[(y + 1) * wu + x]
                + gray[y * wu + x - 1]
                + gray[y * wu + x + 1]
                - 4.0 * gray[y * wu + x];
            sum += lap;
            sum2 += lap * lap;
            cnt += 1.0;
        }
    }
    if cnt <= 1.0 { return 0.0; }
    let mean = sum / cnt;
    (sum2 / cnt) - mean * mean
}

pub fn black_border_ratio(aligned: &RgbImage) -> f32 {
    let total = (aligned.width() * aligned.height()) as f32;
    let black = aligned
        .pixels()
        .filter(|px| (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32) <= 3.0)
        .count() as f32;
    black / total.max(1.0)
}

pub fn estimate_yaw_ratio(lm: &[[f32; 2]; 5]) -> f32 {
    let dx = lm[1][0] - lm[0][0];
    let dy = lm[1][1] - lm[0][1];
    let eye_dist = (dx * dx + dy * dy).sqrt();
    if eye_dist < 1e-3 {
        return 10.0;
    }
    let mid_x = (lm[0][0] + lm[1][0]) * 0.5;
    let mid_y = (lm[0][1] + lm[1][1]) * 0.5;
    let ax = dx / eye_dist;
    let ay = dy / eye_dist;
    let proj = (lm[2][0] - mid_x) * ax + (lm[2][1] - mid_y) * ay;
    proj.abs() / (eye_dist * 0.5)
}

pub fn check_face_quality(face: &DetectedFace, aligned: &RgbImage, strict_video: bool) -> (bool, String) {
    let min_score = if strict_video { 0.65 } else { 0.50 };
    let min_size = if strict_video { 42.0 } else { 28.0 };
    let min_blur = if strict_video { 20.0 } else { 8.0 };
    let max_black = if strict_video { 0.22 } else { 0.35 };
    let max_yaw = if strict_video { 0.85 } else { 1.45 };

    if face.score < min_score {
        return (false, format!("low_det({:.2})", face.score));
    }
    if face.box_xywh[2].min(face.box_xywh[3]) < min_size {
        return (false, "small".into());
    }
    let br = black_border_ratio(aligned);
    if br > max_black {
        return (false, format!("oob_black({br:.2})"));
    }
    let yr = estimate_yaw_ratio(&face.landmarks);
    if yr > max_yaw {
        return (false, format!("extreme_profile(yaw={yr:.2})"));
    }
    let bs = blur_score(aligned);
    if bs < min_blur {
        return (false, format!("blur({bs:.1})"));
    }
    (true, "ok".into())
}

pub fn draw_rect_rgb(img: &mut RgbImage, x1: i32, y1: i32, x2: i32, y2: i32, color: Rgb<u8>, thickness: i32) {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let x1 = x1.clamp(0, w - 1);
    let y1 = y1.clamp(0, h - 1);
    let x2 = x2.clamp(0, w - 1);
    let y2 = y2.clamp(0, h - 1);
    for t in 0..thickness {
        let yt = (y1 + t).clamp(0, h - 1);
        let yb = (y2 - t).clamp(0, h - 1);
        for x in x1..=x2 {
            img.put_pixel(x as u32, yt as u32, color);
            img.put_pixel(x as u32, yb as u32, color);
        }
        let xl = (x1 + t).clamp(0, w - 1);
        let xr = (x2 - t).clamp(0, w - 1);
        for y in y1..=y2 {
            img.put_pixel(xl as u32, y as u32, color);
            img.put_pixel(xr as u32, y as u32, color);
        }
    }
}
