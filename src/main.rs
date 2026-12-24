mod yunet;

use anyhow::{bail, Context, Result};
use axum::{
    extract::{DefaultBodyLimit, Multipart, Path as AxumPath, Query, State},
    http::{header, StatusCode},
    response::{Html, IntoResponse, Json},
    routing::{delete, get, post},
    Router,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use clap::{Parser, Subcommand};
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
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::Instant;
use uuid::Uuid;

// ======================== CLI ========================

#[derive(Parser, Debug)]
#[command(name = "face-guard-rs", version, about = "High-concurrency face compliance engine (API + Web + CLI)")]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Commands>,

    #[arg(long, global = true, env = "PORT", default_value_t = 8080)]
    port: u16,

    #[arg(long, global = true, env = "NUM_WORKERS", default_value_t = 2)]
    workers: usize,

    #[arg(long, global = true, env = "DET_ONNX", default_value = "./models/face_detection_yunet_2023mar.onnx")]
    det_onnx: String,

    #[arg(long, global = true, env = "REC_ONNX", default_value = "./models/auraface_glintr100.onnx")]
    rec_onnx: String,

    #[arg(long, global = true, env = "REC_MODE", default_value = "")]
    rec_mode: String,

    #[arg(long, global = true, env = "GALLERY_BIN", default_value = "./data/watchlist_embeddings_fp16.bin")]
    gallery_bin: PathBuf,

    #[arg(long, global = true, env = "GALLERY_META", default_value = "./data/watchlist_meta.json")]
    gallery_meta: PathBuf,

    #[arg(long, global = true, env = "INDEX_HTML", default_value = "./static/index.html")]
    index_html: PathBuf,

    #[arg(long, global = true, env = "ENABLE_AUTO_TTA", default_value_t = true)]
    enable_auto_tta: bool,

    #[arg(long, global = true, env = "IP_ONNX", default_value = "")]
    ip_onnx: String,

    #[arg(long, global = true, env = "IP_GALLERY_BIN", default_value = "./data/ip_embeddings_fp16.bin")]
    ip_gallery_bin: PathBuf,

    #[arg(long, global = true, env = "IP_GALLERY_META", default_value = "./data/ip_meta.json")]
    ip_gallery_meta: PathBuf,

    #[arg(long, global = true, env = "IP_HIT_SIM", default_value_t = 0.89)]
    ip_hit_sim: f32,

    #[arg(long, global = true, env = "IP_REVIEW_SIM", default_value_t = 0.84)]
    ip_review_sim: f32,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Start high-concurrency HTTP API + web console
    Serve,
    /// Check a local image or video against the gallery
    Check {
        #[arg(long, short)]
        input: PathBuf,
        #[arg(long, default_value_t = 89.5)]
        hit_pct: f32,
        #[arg(long, default_value_t = 63.0)]
        review_pct: f32,
        #[arg(long, default_value_t = 0.05)]
        gap_min: f32,
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        #[arg(long, default_value_t = 1.0)]
        sample_fps: f32,
        #[arg(long, default_value_t = 30)]
        max_frames: usize,
        #[arg(long)]
        mask_identity: bool,
        #[arg(long)]
        json: bool,
    },
    /// Enroll one or more images/videos for a person (zero retraining)
    Enroll {
        #[arg(long)]
        person: String,
        #[arg(long, default_value = "")]
        name_en: String,
        #[arg(long, default_value = "copyright_vip")]
        category: String,
        #[arg(long, required = true)]
        files: Vec<PathBuf>,
    },
    /// Show gallery and model statistics
    Stats,
    /// Run built-in concurrent inference benchmark
    Bench {
        #[arg(long, short)]
        input: PathBuf,
        #[arg(long, short, default_value_t = 8)]
        concurrency: usize,
        #[arg(long, short = 'n', default_value_t = 40)]
        requests: usize,
    },
}

// ======================== Bounded Session Pool ========================

struct SessionPool {
    inner: Mutex<Vec<Session>>,
    cv: Condvar,
}

impl SessionPool {
    fn new(sessions: Vec<Session>) -> Self {
        Self { inner: Mutex::new(sessions), cv: Condvar::new() }
    }

    fn checkout(&self) -> SessionGuard<'_> {
        let mut q = self.inner.lock().unwrap();
        while q.is_empty() {
            q = self.cv.wait(q).unwrap();
        }
        SessionGuard { pool: self, sess: Some(q.pop().unwrap()) }
    }
}

struct SessionGuard<'a> {
    pool: &'a SessionPool,
    sess: Option<Session>,
}

impl<'a> std::ops::Deref for SessionGuard<'a> {
    type Target = Session;
    fn deref(&self) -> &Session { self.sess.as_ref().unwrap() }
}
impl<'a> std::ops::DerefMut for SessionGuard<'a> {
    fn deref_mut(&mut self) -> &mut Session { self.sess.as_mut().unwrap() }
}
impl<'a> Drop for SessionGuard<'a> {
    fn drop(&mut self) {
        if let Some(s) = self.sess.take() {
            let mut q = self.pool.inner.lock().unwrap();
            q.push(s);
            self.pool.cv.notify_one();
        }
    }
}

// ======================== Gallery ========================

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
    embs_fp16: Vec<f16>,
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
            bail!("Gallery size mismatch: {} vs expected {} ({} x {}d fp16)", bytes.len(), expected, meta.len(), emb_dim);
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
        if let Some(p) = bin_path.parent() { fs::create_dir_all(p)?; }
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

struct IpEngine {
    pool: SessionPool,
    input_name: String,
    output_name: String,
    gallery: RwLock<Gallery>,
    bin_path: PathBuf,
    meta_path: PathBuf,
    model_name: String,
    model_size_mb: f64,
    provider: String,
    emb_dim: usize,
    hit_sim: f32,
    review_sim: f32,
}

struct AppState {
    det_pool: SessionPool,
    rec_pool: SessionPool,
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
    workers: usize,
    enable_auto_tta: bool,
    ip: Option<IpEngine>,
}

// ======================== Calibration & Helpers ========================

fn calib_params(is_sface: bool) -> (f32, f32) {
    if is_sface { (0.46f32, 16.0f32) } else { (0.43f32, 18.0f32) }
}

fn cos_to_confidence(sim: f32, is_sface: bool) -> f32 {
    let (s0, k) = calib_params(is_sface);
    let pct = 100.0 / (1.0 + (-k * (sim - s0)).exp());
    (pct.clamp(1.0, 99.9) * 10.0).round() / 10.0
}

fn confidence_to_cos(pct: f32, is_sface: bool) -> f32 {
    let (s0, k) = calib_params(is_sface);
    let p = (pct / 100.0).clamp(0.01, 0.999);
    s0 - ((1.0 / p) - 1.0).ln() / k
}

fn clean_subname(zh: &str, en: &str) -> String {
    let en = en.trim();
    let zh = zh.trim();
    if !zh.is_empty() && !en.is_empty() && en != zh {
        if !(en.starts_with('Q') && en[1..].chars().all(|c| c.is_ascii_digit()) && en.len() > 1) {
            return en.to_string();
        }
    }
    String::new()
}

fn ip_calib_params() -> (f32, f32) {
    (0.82f32, 30.0f32)
}

fn cos_to_ip_confidence(sim: f32) -> f32 {
    let (s0, k) = ip_calib_params();
    let pct = 100.0 / (1.0 + (-k * (sim - s0)).exp());
    (pct.clamp(1.0, 99.9) * 10.0).round() / 10.0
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
        "ip_anime" => "动漫/漫画 IP",
        "ip_game" => "游戏 IP",
        "ip_comic" => "美漫/漫画角色",
        "ip_mascot" => "吉祥物/形象",
        "ip_character" => "影视/动画角色",
        "ip_logo" => "商标/徽标",
        "custom" => "自定义",
        _ => "未分类",
    }
}

fn rss_mb() -> f64 {
    if let Ok(s) = fs::read_to_string("/proc/self/statm") {
        let mut it = s.split_whitespace();
        let _ = it.next();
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

fn l2_norm(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for x in v.iter_mut() { *x /= norm; }
}

fn round_f(v: f32, places: f32) -> f64 {
    ((v as f64) * places as f64).round() / places as f64
}

fn build_face_tensor(aligned: &RgbImage, is_sface: bool) -> Array4<f32> {
    let mut x = Array4::<f32>::zeros((1, 3, 112, 112));
    let plane = 112usize * 112usize;
    let raw = aligned.as_raw();
    let xs = x.as_slice_mut().unwrap();
    if is_sface {
        for i in 0..plane {
            let si = i * 3;
            xs[i] = raw[si + 2] as f32;
            xs[plane + i] = raw[si + 1] as f32;
            xs[2 * plane + i] = raw[si] as f32;
        }
    } else {
        let inv127 = 1.0f32 / 127.5;
        for i in 0..plane {
            let si = i * 3;
            xs[i] = (raw[si] as f32 - 127.5) * inv127;
            xs[plane + i] = (raw[si + 1] as f32 - 127.5) * inv127;
            xs[2 * plane + i] = (raw[si + 2] as f32 - 127.5) * inv127;
        }
    }
    x
}

fn flip_nchw_112(x: &Array4<f32>) -> Array4<f32> {
    let plane = 112usize * 112usize;
    let src = x.as_slice().unwrap();
    let mut xf = Array4::<f32>::zeros((1, 3, 112, 112));
    let xfs = xf.as_slice_mut().unwrap();
    for c in 0..3 {
        for y in 0..112 {
            let row = c * plane + y * 112;
            for xi in 0..112 {
                xfs[row + xi] = src[row + (111 - xi)];
            }
        }
    }
    xf
}

fn run_rec_once(state: &AppState, rec: &mut Session, x: &Array4<f32>) -> Result<Vec<f32>> {
    let out = rec.run(ort::inputs![state.rec_input.as_str() => TensorRef::from_array_view(([1usize, 3, 112, 112], x.as_slice().unwrap()))?])?;
    let (_, raw) = out[state.rec_output.as_str()].try_extract_tensor::<f32>()?;
    let mut e = raw.to_vec();
    drop(out);
    l2_norm(&mut e);
    Ok(e)
}

fn embed_aligned(state: &AppState, aligned: &RgbImage, use_flip: bool) -> Result<Vec<f32>> {
    let x = build_face_tensor(aligned, state.is_sface);
    let mut rec = state.rec_pool.checkout();
    let mut e1 = run_rec_once(state, &mut rec, &x)?;
    if use_flip {
        let xf = flip_nchw_112(&x);
        let e2 = run_rec_once(state, &mut rec, &xf)?;
        for i in 0..e1.len() { e1[i] += e2[i]; }
        l2_norm(&mut e1);
    }
    Ok(e1)
}

fn embed_ip(ip: &IpEngine, img: &RgbImage) -> Result<Vec<f32>> {
    let (w, h) = img.dimensions();
    let resized_buf: Vec<u8>;
    let raw: &[u8] = if (w, h) != (224, 224) {
        let src_view = fast_image_resize::images::ImageRef::new(w, h, img.as_raw(), fast_image_resize::PixelType::U8x3)
            .map_err(|e| anyhow::anyhow!("fir view: {e}"))?;
        let mut dst_img = fast_image_resize::images::Image::new(224, 224, fast_image_resize::PixelType::U8x3);
        let mut resizer = fast_image_resize::Resizer::new();
        let opts = fast_image_resize::ResizeOptions::new()
            .resize_alg(fast_image_resize::ResizeAlg::Convolution(fast_image_resize::FilterType::Bilinear));
        resizer.resize(&src_view, &mut dst_img, &opts)
            .map_err(|e| anyhow::anyhow!("fir resize: {e}"))?;
        resized_buf = dst_img.into_vec();
        &resized_buf
    } else {
        img.as_raw()
    };
    let mut x = Array4::<f32>::zeros((1, 3, 224, 224));
    let plane = 224usize * 224usize;
    let xs = x.as_slice_mut().unwrap();
    let inv127 = 1.0f32 / 127.5;
    for i in 0..plane {
        let si = i * 3;
        xs[i] = (raw[si] as f32 - 127.5) * inv127;
        xs[plane + i] = (raw[si + 1] as f32 - 127.5) * inv127;
        xs[2 * plane + i] = (raw[si + 2] as f32 - 127.5) * inv127;
    }
    let mut sess = ip.pool.checkout();
    let out = sess.run(ort::inputs![ip.input_name.as_str() => TensorRef::from_array_view(([1usize, 3, 224, 224], x.as_slice().unwrap()))?])?;
    let (_, raw_out) = out[ip.output_name.as_str()].try_extract_tensor::<f32>()?;
    let mut emb = raw_out.to_vec();
    drop(out);
    l2_norm(&mut emb);
    Ok(emb)
}

fn check_ip(
    ip: &IpEngine,
    img: &RgbImage,
    top_k: usize,
    mask_identity: bool,
    hit_sim_override: Option<f32>,
    review_sim_override: Option<f32>,
) -> Result<(&'static str, Vec<serde_json::Value>, f64)> {
    let t0 = Instant::now();
    let hit_sim = hit_sim_override.unwrap_or(ip.hit_sim);
    let review_sim = review_sim_override.unwrap_or(ip.review_sim);
    let emb = embed_ip(ip, img)?;
    let matches: Vec<serde_json::Value> = {
        let g = ip.gallery.read().unwrap();
        g.search(&emb, top_k)
            .into_iter()
            .map(|(ci, sim)| {
                let m = &g.meta[ci];
                let zh = m.name_zh.trim();
                let en = m.name_en.trim();
                let display = if !zh.is_empty() { zh } else if !en.is_empty() { en } else { &m.qid };
                let sub = clean_subname(zh, en);
                let st = if sim >= hit_sim { "hit" } else if sim >= review_sim { "review" } else { "clear" };
                if mask_identity {
                    serde_json::json!({
                        "category": m.category,
                        "category_label": category_label(&m.category),
                        "similarity": round_f(sim, 10000.0),
                        "confidence": round_f(cos_to_ip_confidence(sim), 10.0),
                        "status": st,
                        "hit": sim >= hit_sim,
                    })
                } else {
                    serde_json::json!({
                        "index": ci,
                        "qid": m.qid,
                        "name_zh": zh,
                        "name_en": sub,
                        "display_name": display,
                        "category": m.category,
                        "category_label": category_label(&m.category),
                        "source": m.source,
                        "similarity": round_f(sim, 10000.0),
                        "confidence": round_f(cos_to_ip_confidence(sim), 10.0),
                        "status": st,
                        "hit": sim >= hit_sim,
                    })
                }
            })
            .collect()
    };
    let status = matches
        .first()
        .and_then(|m| m["status"].as_str())
        .map(|s| match s { "hit" => "hit", "review" => "review", _ => "clear" })
        .unwrap_or("clear");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((status, matches, ms))
}

#[derive(Clone, Copy)]
struct CheckOpts {
    threshold: f32,
    review_threshold: f32,
    gap_min: f32,
    top_k: usize,
    draw: bool,
    strict_video: bool,
    mask_identity: bool,
    enable_ip: bool,
    force_tta: bool,
    ip_hit_sim: Option<f32>,
    ip_review_sim: Option<f32>,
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
    let (s0, k) = calib_params(state.is_sface);
    let mut stats = serde_json::json!({
        "engine": format!("Rust (axum + ort · {}w)", state.workers),
        "workers": state.workers,
        "rss_mb": (rss_mb() * 10.0).round() / 10.0,
        "unique_people": uniq.len(),
        "total_templates": g.meta.len(),
        "gallery_size_mb": ((g.embs_fp16.len() * 2) as f64 / (1024.0 * 1024.0) * 100.0).round() / 100.0,
        "model_name": state.model_name,
        "model_size_mb": state.model_size_mb,
        "emb_dim": state.emb_dim,
        "mode": if state.is_sface { "sface" } else { "arcface" },
        "calib": { "s0": s0, "k": k },
        "auto_tta": state.enable_auto_tta,
        "provider": state.provider,
        "by_category": by_cat,
        "by_source": by_src,
        "ip_enabled": state.ip.is_some(),
    });
    if let Some(ip) = &state.ip {
        let ig = ip.gallery.read().unwrap();
        let iuniq: HashSet<&str> = ig.meta.iter().map(|m| m.qid.as_str()).collect();
        let (is0, ik) = ip_calib_params();
        stats["ip_model_name"] = serde_json::json!(ip.model_name);
        stats["ip_model_size_mb"] = serde_json::json!(ip.model_size_mb);
        stats["ip_emb_dim"] = serde_json::json!(ip.emb_dim);
        stats["ip_unique_items"] = serde_json::json!(iuniq.len());
        stats["ip_total_templates"] = serde_json::json!(ig.meta.len());
        stats["ip_gallery_size_mb"] = serde_json::json!(((ig.embs_fp16.len() * 2) as f64 / (1024.0 * 1024.0) * 100.0).round() / 100.0);
        stats["ip_provider"] = serde_json::json!(ip.provider);
        stats["ip_hit_sim"] = serde_json::json!(round_f(ip.hit_sim, 10000.0));
        stats["ip_review_sim"] = serde_json::json!(round_f(ip.review_sim, 10000.0));
        stats["ip_calib"] = serde_json::json!({ "s0": is0, "k": ik });
    }
    stats
}

fn recognize_rgb(state: &AppState, img: &RgbImage, opts: CheckOpts) -> Result<serde_json::Value> {
    let wall_t0 = Instant::now();
    let should_run_ip = opts.enable_ip
        && !opts.strict_video
        && state
            .ip
            .as_ref()
            .map(|ip| !ip.gallery.read().unwrap().meta.is_empty())
            .unwrap_or(false);

    // Run Human Face path (YuNet + AuraFace/SFace) and IP path (SigLIP2) IN PARALLEL!
    let (face_pack, ip_payload) = std::thread::scope(|s| {
        let ip_handle = if should_run_ip {
            let ip = state.ip.as_ref().unwrap();
            Some(s.spawn(move || check_ip(ip, img, opts.top_k.max(3), opts.mask_identity, opts.ip_hit_sim, opts.ip_review_sim)))
        } else {
            None
        };

        let face_res = (|| -> Result<(Vec<serde_json::Value>, &'static str, Option<RgbImage>, f64, f64, f64, f64)> {
            let t0 = Instant::now();
            let faces = {
                let mut det = state.det_pool.checkout();
                yunet::detect_yunet(&mut det, img, 0.50, 0.30, 50)?
            };
            let detect_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut align_ms = 0.0;
            let mut embed_ms = 0.0;
            let mut search_ms = 0.0;

            let mut vis_scale = 1.0f32;
            let mut vis_img = if opts.draw {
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
            let mut face_overall = "clear";
            for (idx, f) in faces.iter().enumerate() {
                let ta = Instant::now();
                let aligned = yunet::align_face_5pt(img, &f.landmarks, 112);
                align_ms += ta.elapsed().as_secs_f64() * 1000.0;

                let (q_ok, _) = yunet::check_face_quality(f, &aligned, opts.strict_video);
                if opts.strict_video && !q_ok {
                    continue;
                }
                let bs = yunet::blur_score(&aligned);

                let te = Instant::now();
                let search_fn = |q: &[f32]| -> (Vec<(usize, f32)>, f32, usize) {
                    let g = state.gallery.read().unwrap();
                    let raw_hits = g.search(q, opts.top_k.max(10));
                    let top1_sim = raw_hits.first().map(|x| x.1).unwrap_or(0.0);
                    let top1_qid = raw_hits.first().map(|x| g.meta[x.0].qid.as_str()).unwrap_or("");
                    let next_diff_sim = raw_hits
                        .iter()
                        .skip(1)
                        .find(|(ci, _)| g.meta[*ci].qid != top1_qid)
                        .map(|(_, s)| *s)
                        .unwrap_or(0.0);
                    let computed_gap = if raw_hits.len() <= 1 || (next_diff_sim == 0.0 && raw_hits.iter().all(|(ci, _)| g.meta[*ci].qid == top1_qid)) {
                        1.0f32
                    } else {
                        round_f(top1_sim - next_diff_sim, 10000.0) as f32
                    };
                    let support = if top1_qid.is_empty() {
                        0
                    } else {
                        raw_hits.iter().filter(|(ci, s)| g.meta[*ci].qid == top1_qid && *s >= opts.review_threshold - 0.05).count()
                    };
                    (raw_hits, computed_gap, support)
                };

                let mut tta_used = opts.force_tta;
                let mut best_pass = if opts.force_tta {
                    let emb_tta = embed_aligned(state, &aligned, true)?;
                    search_fn(&emb_tta)
                } else {
                    // Reuse the unflipped embedding & tensor when adaptive Flip-TTA triggers
                    // so TTA runs only 1 extra forward pass (flip only) instead of 2!
                    let x = build_face_tensor(&aligned, state.is_sface);
                    let mut e1 = {
                        let mut rec = state.rec_pool.checkout();
                        run_rec_once(state, &mut rec, &x)?
                    };
                    let mut p = search_fn(&e1);
                    let first_top1 = p.0.first().map(|x| x.1).unwrap_or(0.0);
                    if state.enable_auto_tta && first_top1 >= (opts.review_threshold - 0.12) && first_top1 < opts.threshold {
                        tta_used = true;
                        let xf = flip_nchw_112(&x);
                        let e2_res = {
                            let mut rec = state.rec_pool.checkout();
                            run_rec_once(state, &mut rec, &xf)
                        };
                        if let Ok(e2) = e2_res {
                            for i in 0..e1.len() { e1[i] += e2[i]; }
                            l2_norm(&mut e1);
                            let tta_pass = search_fn(&e1);
                            if tta_pass.0.first().map(|x| x.1).unwrap_or(0.0) >= first_top1 {
                                p = tta_pass;
                            }
                        }
                    }
                    p
                };
                let _ = &mut best_pass;
                embed_ms += te.elapsed().as_secs_f64() * 1000.0;

                let ts = Instant::now();
                let (top_matches, gap, support_count) = {
                    let (raw_hits, computed_gap, support) = best_pass;
                    let g = state.gallery.read().unwrap();
                    let matches: Vec<serde_json::Value> = raw_hits
                        .into_iter()
                        .take(opts.top_k)
                        .map(|(ci, sim)| {
                            let m = &g.meta[ci];
                            let zh = m.name_zh.trim();
                            let en = m.name_en.trim();
                            let display = if !zh.is_empty() { zh } else if !en.is_empty() { en } else { &m.qid };
                            let sub = clean_subname(zh, en);
                            let st = if sim >= opts.threshold { "hit" } else if sim >= opts.review_threshold { "review" } else { "clear" };
                            if opts.mask_identity {
                                serde_json::json!({
                                    "category": m.category,
                                    "category_label": category_label(&m.category),
                                    "similarity": round_f(sim, 10000.0),
                                    "confidence": round_f(cos_to_confidence(sim, state.is_sface), 10.0),
                                    "status": st,
                                    "hit": sim >= opts.threshold,
                                })
                            } else {
                                serde_json::json!({
                                    "index": ci,
                                    "qid": m.qid,
                                    "name_zh": zh,
                                    "name_en": sub,
                                    "display_name": display,
                                    "category": m.category,
                                    "category_label": category_label(&m.category),
                                    "source": m.source,
                                    "similarity": round_f(sim, 10000.0),
                                    "confidence": round_f(cos_to_confidence(sim, state.is_sface), 10.0),
                                    "status": st,
                                    "hit": sim >= opts.threshold,
                                })
                            }
                        })
                        .collect();
                    (matches, computed_gap, support)
                };
                search_ms += ts.elapsed().as_secs_f64() * 1000.0;

                let top1_sim = top_matches.first().and_then(|b| b.get("similarity").and_then(|v| v.as_f64())).unwrap_or(0.0) as f32;
                let best = top_matches.first().cloned();
                // gap is already computed against the next distinct identity (qid) across top>=10,
                // so top_k=1 cannot bypass gap_min!
                let status = if top_matches.is_empty() {
                    "clear"
                } else if top1_sim >= opts.threshold && gap >= opts.gap_min {
                    "hit"
                } else if top1_sim >= opts.review_threshold {
                    "review"
                } else {
                    "clear"
                };
                if status == "hit" {
                    face_overall = "hit";
                } else if status == "review" && face_overall == "clear" {
                    face_overall = "review";
                }

                if let Some(vis) = vis_img.as_mut() {
                    let color = match status {
                        "hit" => Rgb([217, 45, 32]),
                        "review" => Rgb([181, 71, 8]),
                        _ => Rgb([6, 118, 71]),
                    };
                    let x1 = (f.box_xywh[0] * vis_scale).round() as i32;
                    let y1 = (f.box_xywh[1] * vis_scale).round() as i32;
                    let x2 = ((f.box_xywh[0] + f.box_xywh[2]) * vis_scale).round() as i32;
                    let y2 = ((f.box_xywh[1] + f.box_xywh[3]) * vis_scale).round() as i32;
                    yunet::draw_rect_rgb(vis, x1, y1, x2, y2, color, 3);
                }

                let mut obj = serde_json::json!({
                    "face_id": idx + 1,
                    "box": [round_f(f.box_xywh[0], 10.0), round_f(f.box_xywh[1], 10.0), round_f(f.box_xywh[2], 10.0), round_f(f.box_xywh[3], 10.0)],
                    "det_score": round_f(f.score, 1000.0),
                    "blur": (bs * 10.0).round() / 10.0,
                    "margin_gap": round_f(gap, 10000.0),
                    "support_count": support_count,
                    "tta_used": tta_used,
                    "status": status,
                    "hit": status == "hit",
                    "best": best,
                    "top_matches": top_matches,
                });
                if opts.draw {
                    obj["face_thumb"] = serde_json::json!(encode_jpeg_b64(&aligned, 90));
                }
                face_results.push(obj);
            }
            Ok((face_results, face_overall, vis_img, detect_ms, align_ms, embed_ms, search_ms))
        })();

        let ip_res = ip_handle.and_then(|h| h.join().ok()).and_then(|r| r.ok());
        (face_res, ip_res)
    });

    let (face_results, mut overall, vis_img, detect_ms, align_ms, embed_ms, search_ms) = face_pack?;
    let mut ip_ms = 0.0;
    let mut ip_status_val: Option<&'static str> = None;
    let mut ip_matches_val: Option<Vec<serde_json::Value>> = None;
    if let Some((ist, imatches, ims)) = ip_payload {
        ip_ms = ims;
        if ist == "hit" {
            overall = "hit";
        } else if ist == "review" && overall == "clear" {
            overall = "review";
        }
        ip_status_val = Some(ist);
        ip_matches_val = Some(imatches);
    }

    let total_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;
    let decision = match overall {
        "hit" => "block",
        "review" => "review",
        _ => "allow",
    };

    let mut out = serde_json::json!({
        "engine": format!("Rust (axum + ort · {}w)", state.workers),
        "rss_mb": (rss_mb() * 10.0).round() / 10.0,
        "decision": decision,
        "face_count": face_results.len(),
        "faces": face_results,
        "latency_ms": {
            "detect": (detect_ms * 100.0).round() / 100.0,
            "align": (align_ms * 100.0).round() / 100.0,
            "embed": (embed_ms * 100.0).round() / 100.0,
            "search": (search_ms * 100.0).round() / 100.0,
            "ip": (ip_ms * 100.0).round() / 100.0,
            "total": (total_ms * 100.0).round() / 100.0,
        },
        "throughput_fps": if total_ms > 0.01 { ((1000.0 / total_ms) * 10.0).round() / 10.0 } else { 0.0 },
    });
    if let (Some(ist), Some(imatches)) = (ip_status_val, ip_matches_val) {
        out["ip_status"] = serde_json::json!(ist);
        out["ip_matches"] = serde_json::json!(imatches);
    }
    if opts.draw {
        out["annotated_image"] = serde_json::json!(vis_img.as_ref().map(|v| encode_jpeg_b64(v, 90)).unwrap_or_default());
    }
    Ok(out)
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
            "-y", "-loglevel", "error",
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

fn enroll_uploads(
    state: &AppState,
    name: String,
    name_en: String,
    category: String,
    uploads: Vec<(String, Vec<u8>)>,
) -> Result<serde_json::Value> {
    let qid = {
        let g = state.gallery.read().unwrap();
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
                let mut det = state.det_pool.checkout();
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
            let emb = embed_aligned(state, &aligned, true)?;
            for v in emb { added_embs.push(f16::from_f32(v)); }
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
        let mut g = state.gallery.write().unwrap();
        g.embs_f32.extend(added_embs.iter().map(|v| v.to_f32()));
        g.embs_fp16.extend_from_slice(&added_embs);
        g.meta.extend(added_meta.clone());
        g.persist(&state.bin_path, &state.meta_path)?;
    }

    Ok(serde_json::json!({
        "ok": true,
        "qid": qid,
        "name": name,
        "added": added_meta.len(),
        "skipped": skipped,
        "thumbs": thumbs,
        "stats": build_stats_json(state),
    }))
}

// ======================== HTTP Handlers ========================

async fn handle_index(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    match fs::read_to_string(&state.html_path) {
        Ok(h) => Html(h).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    }
}

async fn handle_healthz(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let g = state.gallery.read().unwrap();
    let ip_tpls = state.ip.as_ref().map(|ip| ip.gallery.read().unwrap().meta.len()).unwrap_or(0);
    Json(serde_json::json!({
        "status": "ok",
        "workers": state.workers,
        "templates": g.meta.len(),
        "model": state.model_name,
        "provider": state.provider,
        "ip_enabled": state.ip.is_some(),
        "ip_templates": ip_tpls,
    }))
}

async fn handle_stats(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(build_stats_json(&state))
}

#[derive(Deserialize)]
struct V1CheckQuery {
    #[serde(default = "def_hit_pct")]
    threshold_pct: f32,
    #[serde(default = "def_rev_pct")]
    review_pct: f32,
    #[serde(default = "def_gap")]
    gap_min: f32,
    #[serde(default = "def_topk")]
    top_k: usize,
    #[serde(default)]
    mask_identity: bool,
    #[serde(default = "def_true")]
    enable_ip: bool,
    #[serde(default)]
    tta: bool,
    ip_hit_sim: Option<f32>,
    ip_review_sim: Option<f32>,
}

#[derive(Deserialize)]
struct V1CheckJson {
    image_base64: String,
    #[serde(default = "def_hit_pct")]
    threshold_pct: f32,
    #[serde(default = "def_rev_pct")]
    review_pct: f32,
    #[serde(default = "def_gap")]
    gap_min: f32,
    #[serde(default = "def_topk")]
    top_k: usize,
    #[serde(default)]
    mask_identity: bool,
    #[serde(default = "def_true")]
    enable_ip: bool,
    #[serde(default)]
    tta: bool,
    ip_hit_sim: Option<f32>,
    ip_review_sim: Option<f32>,
}
fn def_hit_pct() -> f32 { 89.5 }
fn def_rev_pct() -> f32 { 63.0 }
fn def_gap() -> f32 { 0.05 }
fn def_topk() -> usize { 5 }
fn def_true() -> bool { true }

/// Production high-concurrency API endpoint.
/// Supports three Content-Types:
/// 1. `image/*` or `application/octet-stream` (recommended, zero base64 overhead; params via query string)
/// 2. `multipart/form-data` (field `file`, optional params as form fields or query string)
/// 3. `application/json` (field `image_base64`, for legacy callers)
/// Returns `decision`: "block" | "review" | "allow", confidence %, category, gap, and latency_ms.
async fn handle_v1_check(
    State(state): State<Arc<AppState>>,
    Query(q): Query<V1CheckQuery>,
    req: axum::extract::Request,
) -> impl IntoResponse {
    let ct = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_lowercase();

    let (img_bytes, threshold_pct, review_pct, gap_min, top_k, mask_identity, enable_ip, force_tta, ip_hit_sim, ip_review_sim) =
        if ct.starts_with("image/") || ct.contains("application/octet-stream") {
            match axum::body::to_bytes(req.into_body(), 64 * 1024 * 1024).await {
                Ok(b) if !b.is_empty() => (b.to_vec(), q.threshold_pct, q.review_pct, q.gap_min, q.top_k, q.mask_identity, q.enable_ip, q.tta, q.ip_hit_sim, q.ip_review_sim),
                Ok(_) => return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"detail": "请求体为空"}))).into_response(),
                Err(e) => return (StatusCode::PAYLOAD_TOO_LARGE, Json(serde_json::json!({"detail": format!("读取请求体失败: {e}")}))).into_response(),
            }
        } else if ct.starts_with("multipart/form-data") {
            let mut mp = match <Multipart as axum::extract::FromRequest<Arc<AppState>>>::from_request(req, &state).await {
                Ok(m) => m,
                Err(e) => return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"detail": format!("multipart 解析失败: {e}")}))).into_response(),
            };
            let mut bytes = Vec::new();
            let (mut hp, mut rp, mut gm, mut tk, mut mi) = (q.threshold_pct, q.review_pct, q.gap_min, q.top_k, q.mask_identity);
            let (mut eip, mut ftta, mut ih, mut ir) = (q.enable_ip, q.tta, q.ip_hit_sim, q.ip_review_sim);
            while let Ok(Some(field)) = mp.next_field().await {
                match field.name().unwrap_or("") {
                    "file" | "image" => { if let Ok(b) = field.bytes().await { bytes = b.to_vec(); } }
                    "threshold_pct" => { if let Ok(s) = field.text().await { hp = s.parse().unwrap_or(hp); } }
                    "review_pct" => { if let Ok(s) = field.text().await { rp = s.parse().unwrap_or(rp); } }
                    "gap_min" => { if let Ok(s) = field.text().await { gm = s.parse().unwrap_or(gm); } }
                    "top_k" => { if let Ok(s) = field.text().await { tk = s.parse().unwrap_or(tk); } }
                    "mask_identity" => { if let Ok(s) = field.text().await { mi = s == "true" || s == "1"; } }
                    "enable_ip" => { if let Ok(s) = field.text().await { eip = s != "false" && s != "0"; } }
                    "tta" => { if let Ok(s) = field.text().await { ftta = s == "true" || s == "1"; } }
                    "ip_hit_sim" => { if let Ok(s) = field.text().await { ih = s.parse().ok(); } }
                    "ip_review_sim" => { if let Ok(s) = field.text().await { ir = s.parse().ok(); } }
                    _ => {}
                }
            }
            if bytes.is_empty() {
                return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"detail": "multipart 缺少 file 字段"}))).into_response();
            }
            (bytes, hp, rp, gm, tk, mi, eip, ftta, ih, ir)
        } else if ct.contains("application/json") {
            let body = match axum::body::to_bytes(req.into_body(), 64 * 1024 * 1024).await {
                Ok(b) => b,
                Err(e) => return (StatusCode::PAYLOAD_TOO_LARGE, Json(serde_json::json!({"detail": format!("读取请求体失败: {e}")}))).into_response(),
            };
            let parsed: V1CheckJson = match serde_json::from_slice(&body) {
                Ok(r) => r,
                Err(e) => return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"detail": format!("JSON 解析失败: {e}")}))).into_response(),
            };
            let b64_str = parsed.image_base64.split(',').last().unwrap_or(&parsed.image_base64).trim();
            let decoded = match B64.decode(b64_str) {
                Ok(b) => b,
                Err(_) => return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"detail": "image_base64 解码失败"}))).into_response(),
            };
            (decoded, parsed.threshold_pct, parsed.review_pct, parsed.gap_min, parsed.top_k, parsed.mask_identity, parsed.enable_ip, parsed.tta, parsed.ip_hit_sim, parsed.ip_review_sim)
        } else {
            return (
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                Json(serde_json::json!({"detail": "支持 Content-Type: image/*、application/octet-stream、multipart/form-data 或 application/json"})),
            ).into_response();
        };

    let opts = CheckOpts {
        threshold: confidence_to_cos(threshold_pct, state.is_sface),
        review_threshold: confidence_to_cos(review_pct, state.is_sface),
        gap_min,
        top_k: top_k.clamp(1, 20),
        draw: false,
        strict_video: false,
        mask_identity,
        enable_ip,
        force_tta,
        ip_hit_sim,
        ip_review_sim,
    };
    let sc = state.clone();
    let res = tokio::task::spawn_blocking(move || {
        let img = image::load_from_memory(&img_bytes)
            .map_err(|_| anyhow::anyhow!("无法解析图片"))?
            .to_rgb8();
        recognize_rgb(&sc, &img, opts)
    })
    .await;
    match res {
        Ok(Ok(val)) => Json(val).into_response(),
        Ok(Err(e)) if e.to_string() == "无法解析图片" => (StatusCode::BAD_REQUEST, Json(serde_json::json!({"detail": e.to_string()}))).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"detail": e.to_string()}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"detail": e.to_string()}))).into_response(),
    }
}

async fn handle_detect(State(state): State<Arc<AppState>>, mut mp: Multipart) -> impl IntoResponse {
    let mut file_bytes: Vec<u8> = vec![];
    let mut filename = String::new();
    let mut threshold = 0.55f32;
    let mut review_threshold = 0.46f32;
    let mut gap_min = 0.05f32;
    let mut top_k = 5usize;
    let mut sample_fps = 1.0f32;
    let mut max_frames = 24usize;
    let mut mask_identity = false;
    let mut enable_ip = true;
    let mut force_tta = false;
    let mut ip_hit_sim: Option<f32> = None;
    let mut ip_review_sim: Option<f32> = None;

    while let Ok(Some(field)) = mp.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                filename = field.file_name().unwrap_or("upload").to_string();
                if let Ok(b) = field.bytes().await { file_bytes = b.to_vec(); }
            }
            "threshold" => { if let Ok(s) = field.text().await { threshold = s.parse().unwrap_or(0.55); } }
            "review_threshold" => { if let Ok(s) = field.text().await { review_threshold = s.parse().unwrap_or(0.46); } }
            "gap_min" => { if let Ok(s) = field.text().await { gap_min = s.parse().unwrap_or(0.05); } }
            "top_k" => { if let Ok(s) = field.text().await { top_k = s.parse().unwrap_or(5); } }
            "sample_fps" => { if let Ok(s) = field.text().await { sample_fps = s.parse().unwrap_or(1.0); } }
            "max_frames" => { if let Ok(s) = field.text().await { max_frames = s.parse().unwrap_or(24); } }
            "mask_identity" => { if let Ok(s) = field.text().await { mask_identity = s == "true" || s == "1"; } }
            "enable_ip" => { if let Ok(s) = field.text().await { enable_ip = s != "false" && s != "0"; } }
            "tta" => { if let Ok(s) = field.text().await { force_tta = s == "true" || s == "1"; } }
            "ip_hit_sim" => { if let Ok(s) = field.text().await { ip_hit_sim = s.parse().ok(); } }
            "ip_review_sim" => { if let Ok(s) = field.text().await { ip_review_sim = s.parse().ok(); } }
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
        let opts = CheckOpts {
            threshold,
            review_threshold,
            gap_min,
            top_k: top_k.clamp(1, 20),
            draw: true,
            strict_video: false,
            mask_identity,
            enable_ip,
            force_tta,
            ip_hit_sim,
            ip_review_sim,
        };
        let sc = state.clone();
        let res = tokio::task::spawn_blocking(move || recognize_rgb(&sc, &img, opts)).await;
        return match res {
            Ok(Ok(mut val)) => {
                val["type"] = serde_json::json!("image");
                val["threshold"] = serde_json::json!(round_f(threshold, 10000.0));
                val["review_threshold"] = serde_json::json!(round_f(review_threshold, 10000.0));
                Json(val).into_response()
            }
            Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"detail": e.to_string()}))).into_response(),
            Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"detail": e.to_string()}))).into_response(),
        };
    }

    let ext = std::path::Path::new(&lower).extension().and_then(|s| s.to_str()).unwrap_or("mp4").to_string();
    let sc = state.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
        let t_all = Instant::now();
        let frames = extract_video_frames_ffmpeg(&file_bytes, &ext, sample_fps, max_frames)?;
        let sampled = frames.len();
        let mut hits = Vec::new();
        let mut summary_map: HashMap<String, serde_json::Value> = HashMap::new();
        let (mut sum_det, mut sum_emb, mut sum_search) = (0.0, 0.0, 0.0);

        let vopts = CheckOpts {
            threshold,
            review_threshold,
            gap_min,
            top_k: 3,
            draw: true,
            strict_video: true,
            mask_identity,
            enable_ip: false,
            force_tta,
            ip_hit_sim: None,
            ip_review_sim: None,
        };
        for (idx, (t_sec, fr)) in frames.iter().enumerate() {
            let out = recognize_rgb(&sc, fr, vopts)?;
            sum_det += out["latency_ms"]["detect"].as_f64().unwrap_or(0.0);
            sum_emb += out["latency_ms"]["embed"].as_f64().unwrap_or(0.0);
            sum_search += out["latency_ms"]["search"].as_f64().unwrap_or(0.0);
            if let Some(arr) = out["faces"].as_array() {
                for f in arr {
                    let st = f["status"].as_str().unwrap_or("clear");
                    if st == "hit" || st == "review" {
                        let best = &f["best"];
                        let name = best["display_name"].as_str().unwrap_or(best["category_label"].as_str().unwrap_or("unknown")).to_string();
                        let sim = best["similarity"].as_f64().unwrap_or(0.0);
                        let conf = best["confidence"].as_f64().unwrap_or(0.0);
                        let cat_lbl = best["category_label"].as_str().unwrap_or("").to_string();
                        let thumb = f["face_thumb"].as_str().unwrap_or("").to_string();
                        hits.push(serde_json::json!({
                            "frame": idx,
                            "time_sec": (*t_sec * 100.0).round() / 100.0,
                            "display_name": name,
                            "category_label": cat_lbl,
                            "status": st,
                            "similarity": sim,
                            "confidence": conf,
                            "face_thumb": thumb,
                        }));
                        summary_map
                            .entry(name.clone())
                            .and_modify(|e| {
                                let cnt = e["hit_count"].as_u64().unwrap_or(0) + 1;
                                e["hit_count"] = serde_json::json!(cnt);
                                if sim > e["max_similarity"].as_f64().unwrap_or(0.0) {
                                    e["max_similarity"] = serde_json::json!(sim);
                                    e["max_confidence"] = serde_json::json!(conf);
                                    e["status"] = serde_json::json!(st);
                                    e["face_thumb"] = serde_json::json!(thumb);
                                }
                            })
                            .or_insert_with(|| serde_json::json!({
                                "display_name": name,
                                "category_label": cat_lbl,
                                "status": st,
                                "max_similarity": sim,
                                "max_confidence": conf,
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
            "engine": format!("Rust (axum + ort · {}w)", sc.workers),
            "rss_mb": (rss_mb() * 10.0).round() / 10.0,
            "threshold": round_f(threshold, 10000.0),
            "review_threshold": round_f(review_threshold, 10000.0),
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
                if let Ok(b) = field.bytes().await { uploads.push((fnm, b.to_vec())); }
            }
            _ => {}
        }
    }
    if name.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"detail": "请输入人物姓名"}))).into_response();
    }
    let sc = state.clone();
    match tokio::task::spawn_blocking(move || enroll_uploads(&sc, name, name_en, category, uploads)).await {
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
        if !src.is_empty() && m.source != src { continue; }
        if !ql.is_empty() {
            let hay = format!("{} {} {} {}", m.name_zh, m.name_en, m.qid, m.category).to_lowercase();
            if !hay.contains(&ql) { continue; }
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

async fn handle_ip_enroll(State(state): State<Arc<AppState>>, mut mp: Multipart) -> impl IntoResponse {
    let Some(ip) = state.ip.as_ref() else {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"detail": "IP 检测引擎未启用（请配置 IP_ONNX）"}))).into_response();
    };
    let mut name = String::new();
    let mut name_en = String::new();
    let mut category = "ip_anime".to_string();
    let mut uploads: Vec<(String, Vec<u8>)> = Vec::new();
    while let Ok(Some(field)) = mp.next_field().await {
        match field.name().unwrap_or("") {
            "name" => name = field.text().await.unwrap_or_default().trim().to_string(),
            "name_en" => name_en = field.text().await.unwrap_or_default().trim().to_string(),
            "category" => category = field.text().await.unwrap_or_else(|_| "ip_anime".into()).trim().to_string(),
            "files" | "file" => {
                let fnm = field.file_name().unwrap_or("upload").to_string();
                if let Ok(b) = field.bytes().await { uploads.push((fnm, b.to_vec())); }
            }
            _ => {}
        }
    }
    if name.is_empty() || uploads.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"detail": "请提供 name 和至少一张参考图 files"}))).into_response();
    }
    let _ = ip;
    let sc = state.clone();
    match tokio::task::spawn_blocking(move || -> Result<serde_json::Value> {
        let ip = sc.ip.as_ref().unwrap();
        let qid = {
            let g = ip.gallery.read().unwrap();
            g.meta
                .iter()
                .find(|m| m.name_zh == name || (!m.name_en.is_empty() && m.name_en.eq_ignore_ascii_case(&name)))
                .map(|m| m.qid.clone())
                .unwrap_or_else(|| format!("IP:{}", &Uuid::new_v4().simple().to_string()[..8]))
        };
        let mut added_embs: Vec<f16> = Vec::new();
        let mut added_meta: Vec<MetaEntry> = Vec::new();
        let mut skipped = Vec::new();
        for (tag, bytes) in uploads {
            let img = match image::load_from_memory(&bytes) {
                Ok(im) => im.to_rgb8(),
                Err(_) => {
                    skipped.push(serde_json::json!({"file": tag, "reason": "无法解析图片"}));
                    continue;
                }
            };
            let emb = embed_ip(ip, &img)?;
            for v in emb { added_embs.push(f16::from_f32(v)); }
            added_meta.push(MetaEntry {
                qid: qid.clone(),
                name_en: if name_en.is_empty() { name.clone() } else { name_en.clone() },
                name_zh: name.clone(),
                category: category.clone(),
                sitelinks: 0,
                source: "ip_enroll".into(),
            });
        }
        if added_meta.is_empty() {
            return Ok(serde_json::json!({"ok": false, "added": 0, "skipped": skipped}));
        }
        {
            let mut g = ip.gallery.write().unwrap();
            g.embs_f32.extend(added_embs.iter().map(|v| v.to_f32()));
            g.embs_fp16.extend_from_slice(&added_embs);
            g.meta.extend(added_meta.clone());
            g.persist(&ip.bin_path, &ip.meta_path)?;
        }
        Ok(serde_json::json!({
            "ok": true,
            "qid": qid,
            "name": name,
            "category": category,
            "added": added_meta.len(),
            "skipped": skipped,
            "stats": build_stats_json(&sc),
        }))
    }).await {
        Ok(Ok(v)) => Json(v).into_response(),
        Ok(Err(e)) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"detail": e.to_string()}))).into_response(),
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"detail": e.to_string()}))).into_response(),
    }
}

async fn handle_ip_gallery(State(state): State<Arc<AppState>>, Query(params): Query<GalleryQuery>) -> impl IntoResponse {
    let Some(ip) = state.ip.as_ref() else {
        return Json(serde_json::json!({ "enabled": false, "total_matched": 0, "items": [] })).into_response();
    };
    let ql = params.q.trim().to_lowercase();
    let src = params.source.trim();
    let g = ip.gallery.read().unwrap();
    let mut items = Vec::new();
    for (idx, m) in g.meta.iter().enumerate() {
        if !src.is_empty() && m.source != src && m.category != src { continue; }
        if !ql.is_empty() {
            let hay = format!("{} {} {} {}", m.name_zh, m.name_en, m.qid, m.category).to_lowercase();
            if !hay.contains(&ql) { continue; }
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
    Json(serde_json::json!({ "enabled": true, "total_matched": total, "items": items })).into_response()
}

async fn handle_ip_delete(State(state): State<Arc<AppState>>, AxumPath(idx): AxumPath<usize>) -> impl IntoResponse {
    let Some(ip) = state.ip.as_ref() else {
        return (StatusCode::BAD_REQUEST, Json(serde_json::json!({"detail": "IP 检测引擎未启用"}))).into_response();
    };
    let mut g = ip.gallery.write().unwrap();
    if idx >= g.meta.len() {
        return (StatusCode::NOT_FOUND, Json(serde_json::json!({"detail": "条目不存在"}))).into_response();
    }
    let removed = g.meta.remove(idx);
    let dim = g.emb_dim;
    let start = idx * dim;
    g.embs_fp16.drain(start..start + dim);
    g.embs_f32.drain(start..start + dim);
    if let Err(e) = g.persist(&ip.bin_path, &ip.meta_path) {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"detail": e.to_string()}))).into_response();
    }
    drop(g);
    Json(serde_json::json!({ "ok": true, "removed": removed, "stats": build_stats_json(&state) })).into_response()
}

// ======================== Initialization ========================

fn build_session(path: &str, use_cuda: bool) -> Result<(Session, &'static str)> {
    if use_cuda {
        if let Ok(b) = Session::builder()
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_execution_providers([ort::execution_providers::CUDAExecutionProvider::default().build()])
        {
            if let Ok(s) = b
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| anyhow::anyhow!("{e}"))?
                .commit_from_file(path)
            {
                return Ok((s, "CUDAExecutionProvider"));
            }
        }
    }
    let s = Session::builder()
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .with_intra_threads(4)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .commit_from_file(path)
        .map_err(|e| anyhow::anyhow!("Failed to load {path}: {e}"))?;
    Ok((s, "CPUExecutionProvider"))
}

fn init_state(cli: &Cli, workers_override: Option<usize>) -> Result<Arc<AppState>> {
    let workers = workers_override.unwrap_or(cli.workers).max(1);
    let mut det_sessions = Vec::with_capacity(workers);
    let mut rec_sessions = Vec::with_capacity(workers);
    let mut provider = "CPUExecutionProvider".to_string();

    for i in 0..workers {
        let (ds, _) = build_session(&cli.det_onnx, true)?;
        let (rs, prov) = build_session(&cli.rec_onnx, true)?;
        if i == 0 { provider = prov.to_string(); }
        det_sessions.push(ds);
        rec_sessions.push(rs);
    }

    let rec_input = rec_sessions[0].inputs[0].name.clone();
    let rec_output = rec_sessions[0].outputs[0].name.clone();
    let model_name = PathBuf::from(&cli.rec_onnx).file_name().unwrap().to_string_lossy().to_string();
    let model_size_mb = (fs::metadata(&cli.rec_onnx)?.len() as f64 / (1024.0 * 1024.0) * 100.0).round() / 100.0;
    let mode_str = if !cli.rec_mode.is_empty() {
        cli.rec_mode.clone()
    } else if model_name.to_lowercase().contains("sface") {
        "sface".into()
    } else {
        "arcface".into()
    };
    let is_sface = mode_str.eq_ignore_ascii_case("sface");

    let mut state = AppState {
        det_pool: SessionPool::new(det_sessions),
        rec_pool: SessionPool::new(rec_sessions),
        rec_input,
        rec_output,
        gallery: RwLock::new(Gallery { emb_dim: 0, embs_fp16: vec![], embs_f32: vec![], meta: vec![] }),
        bin_path: cli.gallery_bin.clone(),
        meta_path: cli.gallery_meta.clone(),
        html_path: cli.index_html.clone(),
        model_name,
        model_size_mb,
        provider,
        is_sface,
        emb_dim: 0,
        workers,
        enable_auto_tta: cli.enable_auto_tta,
        ip: None,
    };

    // Warmup all worker slots & detect output dim
    let mut emb_dim = 0usize;
    for _ in 0..workers {
        let p = embed_aligned(&state, &RgbImage::new(112, 112), false)?;
        emb_dim = p.len();
    }
    for _ in 0..workers {
        let mut d = state.det_pool.checkout();
        let _ = yunet::detect_yunet(&mut d, &RgbImage::new(640, 640), 0.5, 0.3, 1);
    }

    let gallery = Gallery::load(&cli.gallery_bin, &cli.gallery_meta, emb_dim)?;
    println!(
        "[face-guard-rs] {}w pool | {} templates ({:.2} MB FP16, {}d) | model={} ({:.2} MB, {}) | {} | RSS={:.1} MB",
        workers,
        gallery.meta.len(),
        (gallery.embs_fp16.len() * 2) as f64 / (1024.0 * 1024.0),
        emb_dim,
        state.model_name,
        state.model_size_mb,
        if is_sface { "sface" } else { "arcface" },
        state.provider,
        rss_mb(),
    );

    // Optional SigLIP2 IP Guard engine
    let ip_engine = if !cli.ip_onnx.is_empty() && PathBuf::from(&cli.ip_onnx).exists() {
        let mut ip_sessions = Vec::with_capacity(workers);
        let mut ip_prov = "CPUExecutionProvider".to_string();
        for i in 0..workers {
            let (s, prov) = build_session(&cli.ip_onnx, true)?;
            if i == 0 { ip_prov = prov.to_string(); }
            ip_sessions.push(s);
        }
        let ip_input = ip_sessions[0].inputs[0].name.clone();
        let ip_output = ip_sessions[0]
            .outputs
            .iter()
            .find(|o| o.name.contains("pool"))
            .unwrap_or_else(|| ip_sessions[0].outputs.last().unwrap())
            .name
            .clone();
        let ip_model_name = PathBuf::from(&cli.ip_onnx).file_name().unwrap().to_string_lossy().to_string();
        let ip_model_size_mb = (fs::metadata(&cli.ip_onnx)?.len() as f64 / (1024.0 * 1024.0) * 100.0).round() / 100.0;
        let mut ip = IpEngine {
            pool: SessionPool::new(ip_sessions),
            input_name: ip_input,
            output_name: ip_output,
            gallery: RwLock::new(Gallery { emb_dim: 0, embs_fp16: vec![], embs_f32: vec![], meta: vec![] }),
            bin_path: cli.ip_gallery_bin.clone(),
            meta_path: cli.ip_gallery_meta.clone(),
            model_name: ip_model_name,
            model_size_mb: ip_model_size_mb,
            provider: ip_prov,
            emb_dim: 0,
            hit_sim: cli.ip_hit_sim,
            review_sim: cli.ip_review_sim,
        };
        let mut ip_dim = 0usize;
        for _ in 0..workers {
            ip_dim = embed_ip(&ip, &RgbImage::new(224, 224))?.len();
        }
        let ip_gal = Gallery::load(&cli.ip_gallery_bin, &cli.ip_gallery_meta, ip_dim)?;
        println!(
            "[face-guard-rs] IP engine enabled | {} templates ({:.2} MB FP16, {}d) | model={} ({:.2} MB) | {} | hit>={:.2} rev>={:.2}",
            ip_gal.meta.len(),
            (ip_gal.embs_fp16.len() * 2) as f64 / (1024.0 * 1024.0),
            ip_dim,
            ip.model_name,
            ip.model_size_mb,
            ip.provider,
            ip.hit_sim,
            ip.review_sim,
        );
        ip.emb_dim = ip_dim;
        ip.gallery = RwLock::new(ip_gal);
        Some(ip)
    } else {
        None
    };

    state.emb_dim = emb_dim;
    state.gallery = RwLock::new(gallery);
    state.ip = ip_engine;
    Ok(Arc::new(state))
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match &cli.cmd {
        Some(Commands::Stats) => {
            let state = init_state(&cli, Some(1))?;
            println!("{}", serde_json::to_string_pretty(&build_stats_json(&state))?);
            Ok(())
        }
        Some(Commands::Check { input, hit_pct, review_pct, gap_min, top_k, sample_fps, max_frames, mask_identity, json }) => {
            let state = init_state(&cli, Some(1))?;
            let th = confidence_to_cos(*hit_pct, state.is_sface);
            let rev = confidence_to_cos(*review_pct, state.is_sface);
            let ext = input.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
            let is_video = ["mp4", "mov", "avi", "mkv", "webm"].contains(&ext.as_str());
            let out = if is_video {
                let bytes = fs::read(input)?;
                let frames = extract_video_frames_ffmpeg(&bytes, &ext, *sample_fps, *max_frames)?;
                let mut results = Vec::new();
                let vopts = CheckOpts {
                    threshold: th, review_threshold: rev, gap_min: *gap_min, top_k: *top_k,
                    draw: false, strict_video: true, mask_identity: *mask_identity,
                    enable_ip: false, force_tta: false, ip_hit_sim: None, ip_review_sim: None,
                };
                for (i, (t, fr)) in frames.iter().enumerate() {
                    let r = recognize_rgb(&state, fr, vopts)?;
                    if r["decision"] != "allow" {
                        results.push(serde_json::json!({"frame": i, "time_sec": (*t * 100.0).round() / 100.0, "decision": r["decision"], "faces": r["faces"]}));
                    }
                }
                serde_json::json!({"input": input, "type": "video", "sampled_frames": frames.len(), "flagged_frames": results})
            } else {
                let img = image::open(input)?.to_rgb8();
                let opts = CheckOpts {
                    threshold: th, review_threshold: rev, gap_min: *gap_min, top_k: *top_k,
                    draw: false, strict_video: false, mask_identity: *mask_identity,
                    enable_ip: true, force_tta: false, ip_hit_sim: None, ip_review_sim: None,
                };
                recognize_rgb(&state, &img, opts)?
            };
            if *json {
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else if is_video {
                let sampled = out["sampled_frames"].as_u64().unwrap_or(0);
                let flagged = out["flagged_frames"].as_array().map(|a| a.len()).unwrap_or(0);
                println!("Video: {} | Sampled frames: {} | Flagged frames: {}", input.display(), sampled, flagged);
                if let Some(arr) = out["flagged_frames"].as_array() {
                    for fr in arr {
                        println!("  t={}s [{}]", fr["time_sec"], fr["decision"].as_str().unwrap_or(""));
                        if let Some(faces) = fr["faces"].as_array() {
                            for f in faces {
                                if f["status"] == "clear" { continue; }
                                let b = &f["best"];
                                println!("    #{} [{}] {} ({:.1}%, cos {:.4}, gap {:.3})",
                                    f["face_id"], f["status"].as_str().unwrap_or(""),
                                    b["display_name"].as_str().unwrap_or(b["category_label"].as_str().unwrap_or("-")),
                                    b["confidence"].as_f64().unwrap_or(0.0),
                                    b["similarity"].as_f64().unwrap_or(0.0),
                                    f["margin_gap"].as_f64().unwrap_or(0.0));
                            }
                        }
                    }
                }
            } else {
                println!("Decision: {} | Faces: {} | Latency: {} ms",
                    out["decision"].as_str().unwrap_or("-"),
                    out["face_count"].as_u64().unwrap_or(0),
                    out["latency_ms"]["total"].as_f64().unwrap_or(0.0));
                if let Some(faces) = out["faces"].as_array() {
                    for f in faces {
                        let b = &f["best"];
                        let tta = if f["tta_used"].as_bool().unwrap_or(false) { " TTA" } else { "" };
                        let sup = f["support_count"].as_u64().unwrap_or(0);
                        println!("  #{} [{}{}] {} ({:.1}%, cos {:.4}, gap {:.3}, support x{})",
                            f["face_id"], f["status"].as_str().unwrap_or(""), tta,
                            b["display_name"].as_str().unwrap_or(b["category_label"].as_str().unwrap_or("-")),
                            b["confidence"].as_f64().unwrap_or(0.0),
                            b["similarity"].as_f64().unwrap_or(0.0),
                            f["margin_gap"].as_f64().unwrap_or(0.0), sup);
                    }
                }
                if let Some(ips) = out["ip_matches"].as_array() {
                    if let Some(b) = ips.first() {
                        println!("  IP [{}] {} ({:.1}%, cos {:.4}, {})",
                            out["ip_status"].as_str().unwrap_or("clear"),
                            b["display_name"].as_str().unwrap_or(b["category_label"].as_str().unwrap_or("-")),
                            b["confidence"].as_f64().unwrap_or(0.0),
                            b["similarity"].as_f64().unwrap_or(0.0),
                            b["category_label"].as_str().unwrap_or(""));
                    }
                }
            }
            Ok(())
        }
        Some(Commands::Enroll { person, name_en, category, files }) => {
            let state = init_state(&cli, Some(1))?;
            let mut uploads = Vec::new();
            for p in files {
                uploads.push((p.file_name().unwrap_or_default().to_string_lossy().to_string(), fs::read(p)?));
            }
            let res = enroll_uploads(&state, person.clone(), name_en.clone(), category.clone(), uploads)?;
            println!("{}", serde_json::to_string_pretty(&res)?);
            Ok(())
        }
        Some(Commands::Bench { input, concurrency, requests }) => {
            let state = init_state(&cli, None)?;
            let img = Arc::new(image::open(input)?.to_rgb8());
            let bopts = CheckOpts {
                threshold: 0.55, review_threshold: 0.46, gap_min: 0.05, top_k: 5,
                draw: false, strict_video: false, mask_identity: false,
                enable_ip: true, force_tta: false, ip_hit_sim: None, ip_review_sim: None,
            };
            // Warmup on actual image
            for _ in 0..2 {
                let _ = recognize_rgb(&state, &img, bopts);
            }
            let total = (*requests).max(1);
            let conc = (*concurrency).max(1);
            let done = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let lats = Arc::new(Mutex::new(Vec::<f64>::with_capacity(total)));

            let t0 = Instant::now();
            let mut handles = Vec::with_capacity(conc);
            for _ in 0..conc {
                let sc = state.clone();
                let ic = img.clone();
                let dc = done.clone();
                let lc = lats.clone();
                handles.push(tokio::task::spawn_blocking(move || {
                    loop {
                        let i = dc.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= total { break; }
                        let ts = Instant::now();
                        let _ = recognize_rgb(&sc, &ic, bopts);
                        lc.lock().unwrap().push(ts.elapsed().as_secs_f64() * 1000.0);
                    }
                }));
            }
            for h in handles { let _ = h.await; }
            let elapsed = t0.elapsed().as_secs_f64();
            let mut v = lats.lock().unwrap().clone();
            v.sort_by(|a, b| a.total_cmp(b));
            let p = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
            println!(
                "Bench: workers={} concurrency={} requests={} elapsed={:.2}s | QPS={:.1} | P50={:.2}ms P95={:.2}ms P99={:.2}ms | RSS={:.1}MB",
                state.workers, conc, v.len(), elapsed, v.len() as f64 / elapsed,
                p(0.50), p(0.95), p(0.99), rss_mb()
            );
            Ok(())
        }
        Some(Commands::Serve) | None => {
            let state = init_state(&cli, None)?;
            run_server(state, cli.port).await
        }
    }
}

async fn run_server(state: Arc<AppState>, port: u16) -> Result<()> {
    println!("[face-guard-rs] Listening on http://0.0.0.0:{port}");
    let app = Router::new()
        .route("/", get(handle_index))
        .route("/healthz", get(handle_healthz))
        .route("/api/stats", get(handle_stats))
        .route("/api/v1/check", post(handle_v1_check))
        .route("/api/detect", post(handle_detect))
        .route("/api/enroll", post(handle_enroll))
        .route("/api/gallery", get(handle_gallery))
        .route("/api/gallery/:idx", delete(handle_delete))
        .route("/api/ip/enroll", post(handle_ip_enroll))
        .route("/api/ip/gallery", get(handle_ip_gallery))
        .route("/api/ip/gallery/:idx", delete(handle_ip_delete))
        .layer(DefaultBodyLimit::max(512 * 1024 * 1024))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(format!("0.0.0.0:{port}")).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
