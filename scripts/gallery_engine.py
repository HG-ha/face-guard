import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from align import YuNetDetector, align_face_5pt, blur_score


class FaceGuardEngine:
    """Lightweight face watchlist engine: YuNet (228KB) + MobileFaceNet ONNX + dynamic .npz gallery."""

    def __init__(self, det_onnx: str, rec_onnx: str, providers=None):
        self.det = YuNetDetector(det_onnx, score_thresh=0.7)
        if providers is None:
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.rec = ort.InferenceSession(rec_onnx, providers=providers)
        self.input_name = self.rec.get_inputs()[0].name

    def embed_aligned_bgr(self, aligned_bgr: np.ndarray, use_flip: bool = False) -> np.ndarray:
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = np.transpose((rgb - 127.5) / 127.5, (2, 0, 1))[None, ...]
        emb = self.rec.run(None, {self.input_name: x})[0][0]
        emb = emb / (np.linalg.norm(emb) + 1e-12)
        if use_flip:
            xf = np.ascontiguousarray(x[:, :, :, ::-1])
            embf = self.rec.run(None, {self.input_name: xf})[0][0]
            embf = embf / (np.linalg.norm(embf) + 1e-12)
            emb = emb + embf
            emb = emb / (np.linalg.norm(emb) + 1e-12)
        return emb.astype(np.float32)

    def extract_faces(self, img_bgr: np.ndarray, min_face_px: int = 40, min_blur: float = 20.0, use_flip: bool = False):
        faces = self.det.detect(img_bgr)
        out = []
        for f in faces:
            x, y, w, h = f['box']
            if min(w, h) < min_face_px:
                continue
            aligned = align_face_5pt(img_bgr, f['landmarks'], out_size=112)
            bs = blur_score(aligned)
            if bs < min_blur:
                continue
            emb = self.embed_aligned_bgr(aligned, use_flip=use_flip)
            out.append({
                'box': [float(x), float(y), float(w), float(h)],
                'score': float(f['score']),
                'blur': bs,
                'embedding': emb,
            })
        return out


def load_gallery(path: str):
    p = Path(path)
    if not p.exists():
        return np.zeros((0, 512), dtype=np.float32), []
    d = np.load(p, allow_pickle=True)
    return d['embeddings'].astype(np.float32), list(d['names'])


def save_gallery(path: str, embeddings: np.ndarray, names: list):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, embeddings=embeddings.astype(np.float32), names=np.array(names, dtype=object))


def cmd_enroll(args):
    engine = FaceGuardEngine(args.det, args.rec)
    old_embs, old_names = load_gallery(args.gallery)
    new_embs, new_names = [], []

    for img_path in args.images:
        bgr = cv2.imread(img_path)
        if bgr is None:
            print(f'[Skip] Cannot read {img_path}')
            continue
        faces = engine.extract_faces(bgr, min_face_px=args.min_face, min_blur=args.min_blur, use_flip=True)
        if not faces:
            print(f'[Skip] No valid face in {img_path}')
            continue
        # Enroll the largest face in each reference image
        new_embs.append(faces[0]['embedding'])
        new_names.append(args.person)
        print(f'[Enroll] {args.person} <- {img_path} (blur={faces[0]["blur"]:.1f})')

    if args.video:
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(fps / args.sample_fps))
        idx = 0
        added = 0
        while cap.isOpened() and added < args.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                faces = engine.extract_faces(frame, min_face_px=args.min_face, min_blur=args.min_blur, use_flip=True)
                if faces:
                    new_embs.append(faces[0]['embedding'])
                    new_names.append(args.person)
                    added += 1
            idx += 1
        cap.release()
        print(f'[Enroll] {args.person} <- {args.video} ({added} frames added)')

    if not new_embs:
        print('[Enroll] Nothing added.')
        return
    new_arr = np.stack(new_embs, axis=0)
    if len(old_embs) == 0:
        all_embs = new_arr
    else:
        all_embs = np.concatenate([old_embs, new_arr], axis=0)
    all_names = old_names + new_names
    save_gallery(args.gallery, all_embs, all_names)
    print(f'[Gallery] Saved {args.gallery}: total templates={len(all_names)}, unique people={len(set(all_names))}')


def cmd_check(args):
    engine = FaceGuardEngine(args.det, args.rec)
    embs, names = load_gallery(args.gallery)
    if len(names) == 0:
        print('[Error] Gallery is empty. Run enroll first.')
        return

    def match_frame(bgr, meta):
        faces = engine.extract_faces(bgr, min_face_px=args.min_face, min_blur=args.min_blur)
        hits = []
        for f in faces:
            sims = embs @ f['embedding']
            best_idx = int(np.argmax(sims))
            best_sim = float(sims[best_idx])
            if best_sim >= args.threshold:
                hits.append({
                    **meta,
                    'person': str(names[best_idx]),
                    'similarity': round(best_sim, 4),
                    'box': [round(v, 1) for v in f['box']],
                })
        return hits

    inp = Path(args.input)
    hits = []
    if inp.suffix.lower() in ('.mp4', '.mov', '.avi', '.mkv', '.webm'):
        cap = cv2.VideoCapture(str(inp))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(fps / args.sample_fps))
        idx = 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                hits.extend(match_frame(frame, {'frame': idx, 'time_sec': round(idx / fps, 2)}))
            idx += 1
        cap.release()
    else:
        bgr = cv2.imread(str(inp))
        if bgr is None:
            raise FileNotFoundError(f'Cannot read {inp}')
        hits = match_frame(bgr, {'file': str(inp)})

    print(json.dumps({'input': str(inp), 'threshold': args.threshold, 'hits': hits}, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description='Dynamic face gallery enroll & check (zero retraining)')
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_en = sub.add_parser('enroll')
    p_en.add_argument('--det', default='/workspace/models/face_detection_yunet_2023mar.onnx')
    p_en.add_argument('--rec', default='/workspace/outputs/mobilefacenet_512.onnx')
    p_en.add_argument('--gallery', default='/workspace/outputs/gallery.npz')
    p_en.add_argument('--person', required=True)
    p_en.add_argument('--images', nargs='*', default=[])
    p_en.add_argument('--video', default='')
    p_en.add_argument('--sample-fps', type=float, default=1.0)
    p_en.add_argument('--max-frames', type=int, default=10)
    p_en.add_argument('--min-face', type=int, default=40)
    p_en.add_argument('--min-blur', type=float, default=15.0)
    p_en.set_defaults(func=cmd_enroll)

    p_ch = sub.add_parser('check')
    p_ch.add_argument('--det', default='/workspace/models/face_detection_yunet_2023mar.onnx')
    p_ch.add_argument('--rec', default='/workspace/outputs/mobilefacenet_512.onnx')
    p_ch.add_argument('--gallery', default='/workspace/outputs/gallery.npz')
    p_ch.add_argument('--input', required=True)
    p_ch.add_argument('--threshold', type=float, default=0.50)
    p_ch.add_argument('--sample-fps', type=float, default=1.0)
    p_ch.add_argument('--min-face', type=int, default=40)
    p_ch.add_argument('--min-blur', type=float, default=15.0)
    p_ch.set_defaults(func=cmd_check)

    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
