mod yunet;

use anyhow::{bail, Context, Result};
use axum::{
    extract::{DefaultBodyLimit, Multipart, Path as AxumPath, Query, State},
    http::StatusCode,
    response::{Html, IntoResponse, Json},
    routing::{delete, get, post},
    Router,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use half::f16;
use image::{codecs::jpeg::JpegEncoder, imageops::FilterType, DynamicImage, Rgb, RgbImage};
use ndarray::Array4;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::TensorRef;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;
use uuid::Uuid;

#[derive(Debug, Serialize, Deserialize, Clone)]
struct MetaEntry {
    qid: String,
    name_en: String,
    #[serde(default)]
    name_zh: String,
    category: String,
    #[serde(default)]
    sitelinks: u32,
    #[serde(default)]
    source: String,
}

struct Gallery {
    emb_dim: usize,
    /// Stored as FP16 on disk (exact same file format as Python!)
    embs_fp16: Vec<f16>,
    /// Pre-expanded F32 mirror for SIMD-vectorized search
    embs_f32: Vec<f32>,
    meta: Vec<MetaEntry>,
}

impl Gallery {
    fn load(bin_path: &PathBuf, meta_path: &PathBuf, emb_dim: usize) -> Result<Self> {
        if !bin_path.exists() || !meta_path.exists() {
            return Ok(Self { emb_dim, embs_fp16: vec![], embs_f32: vec![], meta: vec![] });
        }
        let meta: Vec<MetaEntry> = serde_json::from_str(&fs::read_to_string(meta_path)?)?;
        let bytes = fs::read(bin_path)?;
        let expected = meta.len() * emb_dim * 2;
        if bytes.len() != expected {
            bail!("Gallery size mismatch: {} vs expected {}", bytes.len(), expected);
        }
        let mut embs_fp16 = Vec::with_capacity(meta.len() * emb_dim);
        let mut embs_f32 = Vec::with_capacity(meta.len() * emb_dim);
        for c in bytes.chunks_exact(2) {
            let v = f16::from_le_bytes([c[0], c[1]]);
            embs_fp16.push(v);
            embs_f32.push(v.to_f32());
        }
        Ok(Self { emb_dim, embs_fp16, embs_f32, meta })
    }

    fn persist(&self, bin_path: &PathBuf, meta_path: &PathBuf) -> Result<()> {
        let mut bytes = Vec::with_capacity(self.embs_fp16.len() * 2);
        for v in &self.embs_fp16 {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let tmp_bin = bin_path.with_extension("tmp.bin");
        let tmp_meta = meta_path.with_extension("tmp.json");
        fs::write(&tmp_bin, &bytes)?;
        fs::write(&tmp_meta, serde_json::to_vec_pretty(&self.meta)?)?;
        fs::rename(tmp_bin, bin_path)?;
        fs::rename(tmp_meta, meta_path)?;
        Ok(())
    }

    fn search(&self, query: &[f32], top_k: usize) -> Vec<(usize, f32)> {
        let n = self.meta.len();
        if n == 0 {
            return vec![];
        }
        let dim = self.emb_dim;
        let q = query;
        let mut scores: Vec<(usize, f32)> = self
            .embs_f32
            .par_chunks_exact(dim)
            .enumerate()
            .map(|(i, row)| {
                let mut a0 = 0.0f32; let mut a1 = 0.0f32; let mut a2 = 0.0f32; let mut a3 = 0.0f32;
                let mut a4 = 0.0f32; let mut a5 = 0.0f32; let mut a6 = 0.0f32; let mut a7 = 0.0f32;
                let mut j = 0;
                while j + 8 <= dim {
                    a0 += q[j] * row[j];
                    a1 += q[j + 1] * row[j + 1];
                    a2 += q[j + 2] * row[j + 2];
                    a3 += q[j + 3] * row[j + 3];
                    a4 += q[j + 4] * row[j + 4];
                    a5 += q[j + 5] * row[j + 5];
                    a6 += q[j + 6] * row[j + 6];
                    a7 += q[j + 7] * row[j + 7];
                    j += 8;
                }
                (i, (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7))
            })
            .collect();
        let k = top_k.min(n);
        if k > 0 && k < n {
            scores.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            scores.truncate(k);
        }
        scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        scores
    }
}

struct AppState {
    det: Mutex<Session>,
    rec: Mutex<Session>,
    rec_input: String,
    rec_output: String,
    gallery: RwLock<Gallery>,
    bin_path: PathBuf,
    meta_path: PathBuf,
    html_path: PathBuf,
    model_name: String,
    model_size_mb: f64,
    provider: String,
    is_sface: bool,
    emb_dim: usize,
}

fn clean_subname(zh: &str, en: &str) -> String {
    let en = en.trim();
    let zh = zh.trim();
    if en.is_empty() || en == zh {
        return String::new();
    }
    if en.starts_with('Q') && en[1..].chars().all(|c| c.is_ascii_digit()) && en.len() > 1 {
        return String::new();
    }
    en.to_string()
}

fn category_label(cat: &str) -> &'static str {
    match cat {
        "politician" => "政治人物",
        "politician_cn" => "华语政要",
        "celebrity" => "明星/公众人物",
        "celebrity_cn" => "华语明星",
        "business_public" => "商业/科技领袖",
        "business_cn" => "华语企业家",
        "athlete" => "运动员",
        "athlete_cn" => "华语运动员",
        "copyright_vip" => "版权肖像",
        "public_figure_lfw" | "wikidata_plus_lfw" => "公众人物",
        "custom" => "自定义",
        _ => "未分类",
    }
}

fn rss_mb() -> f64 {
    if let Ok(s) = fs::read_to_string("/proc/self/statm") {
        let mut it = s.split_whitespace();
        let _size = it.next();
        if let Some(res_pages) = it.next().and_then(|v| v.parse::<u64>().ok()) {
            return (res_pages * 4096) as f64 / (1024.0 * 1024.0);
        }
    }
    0.0
}

fn encode_jpeg_b64(img: &RgbImage, quality: u8) -> String {
    let mut buf = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut buf, quality);
    let _ = enc.encode_image(&DynamicImage::ImageRgb8(img.clone()));
    format!("data:image/jpeg;base64,{}", B64.encode(&buf))
}


/// Map raw ArcFace/SFace cosine similarity to an intuitive 1.0..=99.9% confidence score
/// using a logistic sigmoid calibrated to empirical 1:13,355 same-race impostor percentiles.
fn cos_to_confidence(sim: f32, is_sface: bool) -> f32 {
    let (s0, k) = if is_sface { (0.46f32, 16.0f32) } else { (0.43f32, 18.0f32) };
    let pct = 100.0 / (1.0 + (-k * (sim - s0)).exp());
    (pct.clamp(1.0, 99.9) * 10.0).round() / 10.0
}

fn l2_norm(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for x in v.iter_mut() {
        *x /= norm;
    }
}

fn embed_aligned(state: &AppState, aligned: &RgbImage, use_flip: bool) -> Result<Vec<f32>> {
    let mut x = Array4::<f32>::zeros((1, 3, 112, 112));
    let plane = 112usize * 112usize;
    let raw = aligned.as_raw();
    let xs = x.as_slice_mut().unwrap();
    if state.is_sface {
        // SFace expects BGR [0..255] float32 NCHW
        for i in 0..plane {
            let si = i * 3;
            xs[i] = raw[si + 2] as f32;
            xs[plane + i] = raw[si + 1] as f32;
            xs[2 * plane + i] = raw[si] as f32;
        }
    } else {
        // ArcFace / AuraFace expects RGB [-1..1] float32 NCHW
        let inv127 = 1.0f32 / 127.5;
        for i in 0..plane {
            let si = i * 3;
            xs[i] = (raw[si] as f32 - 127.5) * inv127;
            xs[plane + i] = (raw[si + 1] as f32 - 127.5) * inv127;
            xs[2 * plane + i] = (raw[si + 2] as f32 - 127.5) * inv127;
        }
    }
    let mut rec = state.rec.lock().unwrap();
    let out1 = rec.run(ort::inputs![state.rec_input.as_str() => TensorRef::from_array_view(([1usize, 3, 112, 112], x.as_slice().unwrap()))?])?;
    let (_, raw1) = out1[state.rec_output.as_str()].try_extract_tensor::<f32>()?;
    let mut e1 = raw1.to_vec();
    drop(out1);
    l2_norm(&mut e1);

    if use_flip {
        let mut xf = Array4::<f32>::zeros((1, 3, 112, 112));
        for y in 0..112 {
            for xi in 0..112 {
                xf[[0, 0, y, xi]] = x[[0, 0, y, 111 - xi]];
                xf[[0, 1, y, xi]] = x[[0, 1, y, 111 - xi]];
                xf[[0, 2, y, xi]] = x[[0, 2, y, 111 - xi]];
            }
        }
        let out2 = rec.run(ort::inputs![state.rec_input.as_str() => TensorRef::from_array_view(([1usize, 3, 112, 112], xf.as_slice().unwrap()))?])?;
        let (_, raw2) = out2[state.rec_output.as_str()].try_extract_tensor::<f32>()?;
        let mut e2 = raw2.to_vec();
        l2_norm(&mut e2);
        for i in 0..e1.len() {
            e1[i] += e2[i];
        }
        l2_norm(&mut e1);
    }
    Ok(e1)
}

fn build_stats_json(state: &AppState) -> serde_json::Value {
    let g = state.gallery.read().unwrap();
    let uniq: HashSet<&str> = g.meta.iter().map(|m| m.qid.as_str()).collect();
    let mut by_cat: HashMap<String, usize> = HashMap::new();
    let mut by_src: HashMap<String, usize> = HashMap::new();
    for m in &g.meta {
        *by_cat.entry(m.category.clone()).or_default() += 1;
        *by_src.entry(m.source.clone()).or_default() += 1;
    }
    serde_json::json!({
        "engine": "Rust (axum + ort)",
        "rss_mb": (rss_mb() * 10.0).round() / 10.0,
        "unique_people": uniq.len(),
        "total_templates": g.meta.len(),
        "gallery_size_mb": ((g.embs_fp16.len() * 2) as f64 / (1024.0 * 1024.0) * 100.0).round() / 100.0,
        "model_name": state.model_name,
        "model_size_mb": state.model_size_mb,
        "emb_dim": state.emb_dim,
        "mode": if state.is_sface { "sface" } else { "arcface" },
        "calib": if state.is_sface { serde_json::json!({"s0": 0.46, "k": 16.0}) } else { serde_json::json!({"s0": 0.43, "k": 18.0}) },
        "provider": state.provider,
        "by_category": by_cat,
        "by_source": by_src,
    })
}

fn recognize_rgb(
    state: &AppState,
    img: &RgbImage,
    threshold: f32,
    review_threshold: f32,
    top_k: usize,
    draw: bool,
    strict_video: bool,
) -> Result<serde_json::Value> {
    let t0 = Instant::now();
    let faces = {
        let mut det = state.det.lock().unwrap();
        yunet::detect_yunet(&mut det, img, 0.50, 0.30, 50)?
    };
    let detect_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut align_ms = 0.0;
    let mut embed_ms = 0.0;
    let mut search_ms = 0.0;

    let mut vis_scale = 1.0f32;
    let mut vis_img = if draw {
        let (w, h) = img.dimensions();
        if w > 1200 {
            vis_scale = 1200.0 / w as f32;
            Some(image::imageops::resize(img, 1200, ((h as f32 * vis_scale).round() as u32).max(1), FilterType::Triangle))
        } else {
            Some(img.clone())
        }
    } else {
        None
    };

    let mut face_results = Vec::new();
    for (idx, f) in faces.iter().enumerate() {
        let ta = Instant::now();
        let aligned = yunet::align_face_5pt(img, &f.landmarks, 112);
        align_ms += ta.elapsed().as_secs_f64() * 1000.0;

        let (q_ok, _q_reason) = yunet::check_face_quality(f, &aligned, strict_video);
        if strict_video && !q_ok {
            continue;
        }
        let bs = yunet::blur_score(&aligned);

        let te = Instant::now();
        let emb = embed_aligned(state, &aligned, false)?;
        embed_ms += te.elapsed().as_secs_f64() * 1000.0;

        let ts = Instant::now();
        let top_matches: Vec<serde_json::Value> = {
            let g = state.gallery.read().unwrap();
            g.search(&emb, top_k)
                .into_iter()
                .map(|(ci, sim)| {
                    let m = &g.meta[ci];
                    let zh = m.name_zh.trim();
                    let en = m.name_en.trim();
                    let display = if !zh.is_empty() { zh } else if !en.is_empty() { en } else { &m.qid };
                    let sub = if zh.is_empty() { String::new() } else { clean_subname(zh, en) };
                    let st = if sim >= threshold { "hit" } else if sim >= review_threshold { "review" } else { "clear" };
                    serde_json::json!({
                        "index": ci,
                        "qid": m.qid,
                        "name_zh": zh,
                        "name_en": sub,
                        "display_name": display,
                        "category": m.category,
                        "category_label": category_label(&m.category),
                        "source": m.source,
                        "similarity": (sim * 10000.0).round() / 10000.0,
                        "confidence": cos_to_confidence(sim, state.is_sface),
                        "status": st,
                        "hit": sim >= threshold,
                    })
                })
                .collect()
        };
        search_ms += ts.elapsed().as_secs_f64() * 1000.0;

        let top1_sim = top_matches.first().and_then(|b| b.get("similarity").and_then(|v| v.as_f64())).unwrap_or(0.0);
        let top2_sim = top_matches.get(1).and_then(|b| b.get("similarity").and_then(|v| v.as_f64())).unwrap_or(0.0);
        let gap = ((top1_sim - top2_sim) * 10000.0).round() / 10000.0;
        let best = top_matches.first().cloned();
        // Require BOTH sim >= threshold AND Top1-Top2 margin >= 0.05 for a hard 'hit' (unless only 1 template exists)
        let status = if top_matches.is_empty() {
            "clear".to_string()
        } else if top1_sim >= threshold as f64 && (top_matches.len() == 1 || gap >= 0.05) {
            "hit".to_string()
        } else if top1_sim >= review_threshold as f64 {
            "review".to_string()
        } else {
            "clear".to_string()
        };

        if let Some(vis) = vis_img.as_mut() {
            let color = match status.as_str() {
                "hit" => Rgb([220, 38, 38]),
                "review" => Rgb([217, 119, 6]),
                _ => Rgb([5, 150, 105]),
            };
            let x1 = (f.box_xywh[0] * vis_scale).round() as i32;
            let y1 = (f.box_xywh[1] * vis_scale).round() as i32;
            let x2 = ((f.box_xywh[0] + f.box_xywh[2]) * vis_scale).round() as i32;
            let y2 = ((f.box_xywh[1] + f.box_xywh[3]) * vis_scale).round() as i32;
            yunet::draw_rect_rgb(vis, x1, y1, x2, y2, color, 3);
        }

        face_results.push(serde_json::json!({
            "face_id": idx + 1,
            "box": [
                (f.box_xywh[0] * 10.0).round() / 10.0,
                (f.box_xywh[1] * 10.0).round() / 10.0,
                (f.box_xywh[2] * 10.0).round() / 10.0,
                (f.box_xywh[3] * 10.0).round() / 10.0,
            ],
            "det_score": ((f.score as f64 * 1000.0).round() / 1000.0),
            "margin_gap": gap,
            "blur": (bs * 10.0).round() / 10.0,
            "status": status,
            "hit": status == "hit",
            "best": best,
            "top_matches": top_matches,
            "face_thumb": encode_jpeg_b64(&aligned, 90),
        }));
    }

    let total_ms = detect_ms + align_ms + embed_ms + search_ms;
    let annotated = vis_img.as_ref().map(|v| encode_jpeg_b64(v, 90)).unwrap_or_default();

    Ok(serde_json::json!({
        "engine": "Rust (axum + ort)",
        "rss_mb": (rss_mb() * 10.0).round() / 10.0,
        "face_count": face_results.len(),
        "faces": face_results,
        "annotated_image": annotated,
        "latency_ms": {
            "detect": (detect_ms * 100.0).round() / 100.0,
            "align": (align_ms * 100.0).round() / 100.0,
            "embed": (embed_ms * 100.0).round() / 100.0,
            "search": (search_ms * 100.0).round() / 100.0,
            "total": (total_ms * 100.0).round() / 100.0,
        },
        "throughput_fps": if total_ms > 0.01 { ((1000.0 / total_ms) * 10.0).round() / 10.0 } else { 0.0 },
    }))
}

fn extract_video_frames_ffmpeg(bytes: &[u8], ext: &str, sample_fps: f32, max_frames: usize) -> Result<Vec<(f32, RgbImage)>> {
    let tmp_path = std::env::temp_dir().join(format!("fg_vid_{}.{}", Uuid::new_v4(), ext.trim_start_matches('.')));
    let mut f = fs::File::create(&tmp_path)?;
    f.write_all(bytes)?;
    drop(f);

    let out_dir = std::env::temp_dir().join(format!("fg_frames_{}", Uuid::new_v4()));
    fs::create_dir_all(&out_dir)?;
    let pattern = out_dir.join("frame_%04d.jpg");

    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel", "error",
            "-i", tmp_path.to_str().unwrap(),
            "-vf", &format!("fps={:.3}", sample_fps.max(0.2)),
            "-frames:v", &max_frames.to_string(),
            "-q:v", "3",
            pattern.to_str().unwrap(),
        ])
        .status()
        .context("Failed to execute ffmpeg")?;

    let mut frames = Vec::new();
    if status.success() {
        let mut entries: Vec<PathBuf> = fs::read_dir(&out_dir)?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("jpg"))
            .collect();
        entries.sort();
        for (i, p) in entries.into_iter().enumerate() {
            if let Ok(img) = image::open(&p) {
                frames.push((i as f32 / sample_fps.max(0.2), img.to_rgb8()));
            }
        }
    }
    let _ = fs::remove_file(&tmp_path);
    let _ = fs::remove_dir_all(&out_dir);
    Ok(frames)
}

async fn handle_index(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match fs::read_to_string(&state.html_path) {
        Ok(h) => Html(h).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

async fn handle_stats(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(build_stats_json(&state))
}

async fn handle_detect(State(state): State<Arc<AppState>>, mut mp: Multipart) -> impl IntoResponse {
    let mut file_bytes: Vec<u8> = vec![];
    let mut filename = String::new();
    let mut threshold = 0.55f32;
    let mut review_threshold = 0.46f32;
    let mut top_k = 5usize;
    let mut sample_fps = 1.0f32;
    let mut max_frames = 24usize;

    while let Ok(Some(field)) = mp.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                filename = field.file_name().unwrap_or("upload").to_string();
                if let Ok(b) = field.bytes().await {
                    file_bytes = b.to_vec();
                }
            }
            "threshold" => {
                if let Ok(s) = field.text().await { threshold = s.parse().unwrap_or(0.55); }
            }
            "review_threshold" => {
                if let Ok(s) = field.text().await { review_threshold = s.parse().unwrap_or(0.46); }
            }
            "top_k" => {
                if let Ok(s) = field.text().await { top_k = s.parse().unwrap_or(5); }
            }
            "sample_fps" => {
                if let Ok(s) = field.text().await { sample_fps = s.parse().unwrap_or(1.0); }
            }
            "max_frames" => {
                if let Ok(s) = field.text().await { max_frames = s.parse().unwrap_or(24); }
            }
            _ => {}
        }
    }

    if file_bytes.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"detail": "未收到文件"}))).into_response();
    }

    let lower = filename.to_lowercase();
    let is_video = [".mp4", ".mov", ".avi", ".mkv", ".webm"].iter().any(|e| lower.ends_with(e));

    if !is_video {
        let img = match image::load_from_memory(&file_bytes) {
            Ok(i) => i.to_rgb8(),
            Err(_) => return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"detail": "无法解析图片"}))).into_response(),
        };
        let state_c = state.clone();
        let res = tokio::task::spawn_blocking(move || {
            recognize_rgb(&state_c, &img, threshold, review_threshold, top_k, true, false)
        })
        .await;
        return match res {
            Ok(Ok(mut val)) => {
                val["type"] = serde_json::json!("image");
                val["threshold"] = serde_json::json!(threshold);
                val["review_threshold"] = serde_json::json!(review_threshold);
                Json(val).into_response()
            }
            Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"detail": e.to_string()}))).into_response(),
            Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"detail": e.to_string()}))).into_response(),
        };
    }

    let ext = std::path::Path::new(&lower).extension().and_then(|s| s.to_str()).unwrap_or("mp4").to_string();
    let state_c = state.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
        let t_all = Instant::now();
        let frames = extract_video_frames_ffmpeg(&file_bytes, &ext, sample_fps, max_frames)?;
        let sampled = frames.len();
        let mut hits = Vec::new();
        let mut summary_map: HashMap<String, serde_json::Value> = HashMap::new();
        let mut sum_det = 0.0;
        let mut sum_emb = 0.0;
        let mut sum_search = 0.0;

        for (idx, (t_sec, fr)) in frames.iter().enumerate() {
            let out = recognize_rgb(&state_c, fr, threshold, review_threshold, 3, false, true)?;
            sum_det += out["latency_ms"]["detect"].as_f64().unwrap_or(0.0);
            sum_emb += out["latency_ms"]["embed"].as_f64().unwrap_or(0.0);
            sum_search += out["latency_ms"]["search"].as_f64().unwrap_or(0.0);
            if let Some(arr) = out["faces"].as_array() {
                for f in arr {
                    let st = f["status"].as_str().unwrap_or("clear");
                    if st == "hit" || st == "review" {
                        let best = &f["best"];
                        let name = best["display_name"].as_str().unwrap_or("").to_string();
                        let sim = best["similarity"].as_f64().unwrap_or(0.0);
                        let cat_lbl = best["category_label"].as_str().unwrap_or("").to_string();
                        let thumb = f["face_thumb"].as_str().unwrap_or("").to_string();
                        hits.push(serde_json::json!({
                            "frame": idx,
                            "time_sec": (*t_sec * 100.0).round() / 100.0,
                            "display_name": name,
                            "category_label": cat_lbl,
                            "status": st,
                            "similarity": sim,
                            "confidence": cos_to_confidence(sim as f32, state_c.is_sface),
                            "face_thumb": thumb,
                        }));
                        summary_map
                            .entry(name.clone())
                            .and_modify(|e| {
                                let cnt = e["hit_count"].as_u64().unwrap_or(0) + 1;
                                e["hit_count"] = serde_json::json!(cnt);
                                if sim > e["max_similarity"].as_f64().unwrap_or(0.0) {
                                    e["max_similarity"] = serde_json::json!(sim);
                                    e["max_confidence"] = serde_json::json!(cos_to_confidence(sim as f32, state_c.is_sface));
                                    e["status"] = serde_json::json!(st);
                                    e["face_thumb"] = serde_json::json!(thumb);
                                }
                            })
                            .or_insert_with(|| serde_json::json!({
                                "display_name": name,
                                "category_label": cat_lbl,
                                "status": st,
                                "max_similarity": sim,
                                "max_confidence": cos_to_confidence(sim as f32, state_c.is_sface),
                                "first_time_sec": (*t_sec * 100.0).round() / 100.0,
                                "hit_count": 1,
                                "face_thumb": thumb,
                            }));
                    }
                }
            }
        }
        let mut summary: Vec<serde_json::Value> = summary_map.into_values().collect();
        summary.sort_by(|a, b| b["max_similarity"].as_f64().unwrap_or(0.0).total_cmp(&a["max_similarity"].as_f64().unwrap_or(0.0)));
        Ok(serde_json::json!({
            "type": "video",
            "engine": "Rust (axum + ort)",
            "rss_mb": (rss_mb() * 10.0).round() / 10.0,
            "threshold": threshold,
            "review_threshold": review_threshold,
            "fps": sample_fps,
            "sampled_frames": sampled,
            "hit_count": hits.len(),
            "summary": summary,
            "hits": hits,
            "latency_ms": {
                "detect": (sum_det * 10.0).round() / 10.0,
                "embed": (sum_emb * 10.0).round() / 10.0,
                "search": (sum_search * 10.0).round() / 10.0,
                "total": (t_all.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
            }
        }))
    })
    .await;

    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"detail": e.to_string()}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"detail": e.to_string()}))).into_response(),
    }
}

async fn handle_enroll(State(state): State<Arc<AppState>>, mut mp: Multipart) -> impl IntoResponse {
    let mut name = String::new();
    let mut name_en = String::new();
    let mut category = "custom".to_string();
    let mut uploads: Vec<(String, Vec<u8>)> = Vec::new();

    while let Ok(Some(field)) = mp.next_field().await {
        let fname = field.name().unwrap_or("").to_string();
        match fname.as_str() {
            "name" => name = field.text().await.unwrap_or_default().trim().to_string(),
            "name_en" => name_en = field.text().await.unwrap_or_default().trim().to_string(),
            "category" => category = field.text().await.unwrap_or_else(|_| "custom".into()).trim().to_string(),
            "files" => {
                let fnm = field.file_name().unwrap_or("upload").to_string();
                if let Ok(b) = field.bytes().await {
                    uploads.push((fnm, b.to_vec()));
                }
            }
            _ => {}
        }
    }

    if name.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"detail": "请输入人物姓名"}))).into_response();
    }

    let state_c = state.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
        let qid = {
            let g = state_c.gallery.read().unwrap();
            g.meta
                .iter()
                .find(|m| m.name_zh == name || (!m.name_en.is_empty() && m.name_en.eq_ignore_ascii_case(&name)))
                .map(|m| m.qid.clone())
                .unwrap_or_else(|| format!("CUSTOM:{}", &Uuid::new_v4().simple().to_string()[..8]))
        };

        let mut added_embs: Vec<f16> = Vec::new();
        let mut added_meta: Vec<MetaEntry> = Vec::new();
        let mut thumbs = Vec::new();
        let mut skipped = Vec::new();

        for (tag, bytes) in uploads {
            let lower = tag.to_lowercase();
            let frames: Vec<(String, RgbImage)> = if [".mp4", ".mov", ".avi", ".mkv", ".webm"].iter().any(|e| lower.ends_with(e)) {
                let ext = std::path::Path::new(&lower).extension().and_then(|s| s.to_str()).unwrap_or("mp4");
                extract_video_frames_ffmpeg(&bytes, ext, 1.0, 6)?
                    .into_iter()
                    .map(|(t, im)| (format!("{tag}@{t:.1}s"), im))
                    .collect()
            } else {
                match image::load_from_memory(&bytes) {
                    Ok(im) => vec![(tag.clone(), im.to_rgb8())],
                    Err(_) => {
                        skipped.push(serde_json::json!({"file": tag, "reason": "无法解析图片"}));
                        continue;
                    }
                }
            };

            for (ftag, img) in frames {
                let faces = {
                    let mut det = state_c.det.lock().unwrap();
                    yunet::detect_yunet(&mut det, &img, 0.50, 0.30, 10)?
                };
                if faces.is_empty() {
                    skipped.push(serde_json::json!({"file": ftag, "reason": "未检测到人脸"}));
                    continue;
                }
                let aligned = yunet::align_face_5pt(&img, &faces[0].landmarks, 112);
                let bs = yunet::blur_score(&aligned);
                if bs < 12.0 {
                    skipped.push(serde_json::json!({"file": ftag, "reason": format!("过模糊({bs:.1})")}));
                    continue;
                }
                let emb = embed_aligned(&state_c, &aligned, true)?;
                for v in emb {
                    added_embs.push(f16::from_f32(v));
                }
                added_meta.push(MetaEntry {
                    qid: qid.clone(),
                    name_en: if name_en.is_empty() { name.clone() } else { name_en.clone() },
                    name_zh: name.clone(),
                    category: category.clone(),
                    sitelinks: 0,
                    source: "web_enroll".into(),
                });
                thumbs.push(serde_json::json!({
                    "file": ftag,
                    "blur": (bs * 10.0).round() / 10.0,
                    "thumb": encode_jpeg_b64(&aligned, 90),
                }));
            }
        }

        if added_meta.is_empty() {
            return Ok(serde_json::json!({"ok": false, "added": 0, "skipped": skipped, "message": "没有提取到合格人脸"}));
        }

        {
            let mut g = state_c.gallery.write().unwrap();
            g.embs_f32.extend(added_embs.iter().map(|v| v.to_f32()));
            g.embs_fp16.extend_from_slice(&added_embs);
            g.meta.extend(added_meta.clone());
            g.persist(&state_c.bin_path, &state_c.meta_path)?;
        }

        Ok(serde_json::json!({
            "ok": true,
            "qid": qid,
            "name": name,
            "added": added_meta.len(),
            "skipped": skipped,
            "thumbs": thumbs,
            "stats": build_stats_json(&state_c),
        }))
    })
    .await;

    match res {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"detail": e.to_string()}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"detail": e.to_string()}))).into_response(),
    }
}

#[derive(Deserialize)]
struct GalleryQuery {
    #[serde(default)]
    q: String,
    #[serde(default)]
    source: String,
    #[serde(default = "default_limit")]
    limit: usize,
}
fn default_limit() -> usize { 60 }

async fn handle_gallery(State(state): State<Arc<AppState>>, Query(params): Query<GalleryQuery>) -> Json<serde_json::Value> {
    let ql = params.q.trim().to_lowercase();
    let src = params.source.trim();
    let g = state.gallery.read().unwrap();
    let mut items = Vec::new();
    for (idx, m) in g.meta.iter().enumerate() {
        if !src.is_empty() && m.source != src {
            continue;
        }
        if !ql.is_empty() {
            let hay = format!("{} {} {} {}", m.name_zh, m.name_en, m.qid, m.category).to_lowercase();
            if !hay.contains(&ql) {
                continue;
            }
        }
        let zh = m.name_zh.trim();
        let en = clean_subname(zh, &m.name_en);
        items.push(serde_json::json!({
            "index": idx,
            "qid": m.qid,
            "name_zh": zh,
            "name_en": if !en.is_empty() || !zh.is_empty() { en } else { m.name_en.clone() },
            "category": m.category,
            "category_label": category_label(&m.category),
            "source": m.source,
            "sitelinks": m.sitelinks,
        }));
    }
    let total = items.len();
    items.truncate(params.limit.clamp(1, 200));
    Json(serde_json::json!({ "total_matched": total, "items": items }))
}

async fn handle_delete(State(state): State<Arc<AppState>>, AxumPath(idx): AxumPath<usize>) -> impl IntoResponse {
    let mut g = state.gallery.write().unwrap();
    if idx >= g.meta.len() {
        return (StatusCode::NOT_FOUND, Json(serde_json::json!({"detail": "条目不存在"}))).into_response();
    }
    let removed = g.meta.remove(idx);
    let dim = g.emb_dim;
    let start = idx * dim;
    g.embs_fp16.drain(start..start + dim);
    g.embs_f32.drain(start..start + dim);
    if let Err(e) = g.persist(&state.bin_path, &state.meta_path) {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"detail": e.to_string()}))).into_response();
    }
    drop(g);
    Json(serde_json::json!({ "ok": true, "removed": removed, "stats": build_stats_json(&state) })).into_response()
}

#[tokio::main]
async fn main() -> Result<()> {
    let det_path = std::env::var("DET_ONNX").unwrap_or_else(|_| "./models/face_detection_yunet_2023mar.onnx".into());
    let rec_path = std::env::var("REC_ONNX").unwrap_or_else(|_| "./models/auraface_glintr100.onnx".into());
    let bin_path = PathBuf::from(std::env::var("GALLERY_BIN").unwrap_or_else(|_| "./data/watchlist_embeddings_fp16.bin".into()));
    let meta_path = PathBuf::from(std::env::var("GALLERY_META").unwrap_or_else(|_| "./data/watchlist_meta.json".into()));
    let html_path = PathBuf::from(std::env::var("INDEX_HTML").unwrap_or_else(|_| "./static/index.html".into()));
    let port: u16 = std::env::var("PORT").unwrap_or_else(|_| "8080".into()).parse().unwrap_or(8080);

    // Initialize ORT with CUDA Execution Provider when available
    let det = match Session::builder()
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_execution_providers([ort::execution_providers::CUDAExecutionProvider::default().build()])
    {
        Ok(b) => b.with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(&det_path)
            .map_err(|e| anyhow::anyhow!("Failed to load YuNet {det_path}: {e}"))?,
        Err(_) => Session::builder()
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(&det_path)
            .map_err(|e| anyhow::anyhow!("Failed to load YuNet {det_path}: {e}"))?,
    };

    let mut provider = "CPUExecutionProvider".to_string();
    let rec = match Session::builder()
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_execution_providers([ort::execution_providers::CUDAExecutionProvider::default().build()])
    {
        Ok(b) => {
            provider = "CUDAExecutionProvider".to_string();
            b.with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .commit_from_file(&rec_path)
                .map_err(|e| anyhow::anyhow!("Failed to load REC {rec_path}: {e}"))?
        }
        Err(_) => Session::builder()
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(&rec_path)
            .map_err(|e| anyhow::anyhow!("Failed to load REC {rec_path}: {e}"))?,
    };

    let rec_input = rec.inputs[0].name.clone();
    let rec_output = rec.outputs[0].name.clone();
    let model_name = PathBuf::from(&rec_path).file_name().unwrap().to_string_lossy().to_string();
    let model_size_mb = (fs::metadata(&rec_path)?.len() as f64 / (1024.0 * 1024.0) * 100.0).round() / 100.0;

    let rec_mode = std::env::var("REC_MODE").unwrap_or_else(|_| {
        if model_name.to_lowercase().contains("sface") { "sface".into() } else { "arcface".into() }
    });
    let is_sface = rec_mode.eq_ignore_ascii_case("sface");

    // Warmup & auto-detect output embedding dimension (128 for SFace, 512 for AuraFace)
    let state = Arc::new(AppState {
        det: Mutex::new(det),
        rec: Mutex::new(rec),
        rec_input,
        rec_output,
        gallery: RwLock::new(Gallery { emb_dim: 0, embs_fp16: vec![], embs_f32: vec![], meta: vec![] }),
        bin_path: bin_path.clone(),
        meta_path: meta_path.clone(),
        html_path,
        model_name: model_name.clone(),
        model_size_mb,
        provider: provider.clone(),
        is_sface,
        emb_dim: 0,
    });
    let probe = embed_aligned(&state, &RgbImage::new(112, 112), false)?;
    let emb_dim = probe.len();
    let gallery = Gallery::load(&bin_path, &meta_path, emb_dim)?;
    println!(
        "[face-guard-rs] Loaded {} templates ({:.2} MB FP16, {}d) | model={} ({:.2} MB, mode={}) | provider={} | RSS={:.1} MB",
        gallery.meta.len(),
        (gallery.embs_fp16.len() * 2) as f64 / (1024.0 * 1024.0),
        emb_dim,
        model_name,
        model_size_mb,
        if is_sface { "sface" } else { "arcface" },
        provider,
        rss_mb(),
    );
    let mut state = Arc::try_unwrap(state).ok().unwrap();
    state.emb_dim = emb_dim;
    state.gallery = RwLock::new(gallery);
    let state = Arc::new(state);
    { let mut d = state.det.lock().unwrap(); let _ = yunet::detect_yunet(&mut d, &RgbImage::new(640, 640), 0.5, 0.3, 1); }
    println!("[face-guard-rs] Warmup done. Listening on http://0.0.0.0:{port}");

    let app = Router::new()
        .route("/", get(handle_index))
        .route("/api/stats", get(handle_stats))
        .route("/api/detect", post(handle_detect))
        .route("/api/enroll", post(handle_enroll))
        .route("/api/gallery", get(handle_gallery))
        .route("/api/gallery/:idx", delete(handle_delete))
        .layer(DefaultBodyLimit::max(512 * 1024 * 1024))
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(format!("0.0.0.0:{port}")).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
