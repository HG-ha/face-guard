import argparse
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from align import YuNetDetector, align_face_5pt, blur_score

USER_AGENT = 'FaceGuardModerationTool/1.0 (https://github.com/face-guard-project; ops@faceguard-local.invalid) python-urllib'

CATEGORY_QIDS = {
    'politician': ['Q82955', 'Q372436', 'Q48352', 'Q2285706'],  # politician, statesperson, head of state/gov
    'celebrity': ['Q33999', 'Q177220', 'Q639669', 'Q947873'],   # actor, singer, musician, TV presenter
}


def wikimedia_thumb_url(commons_url: str, width: int = 400) -> str:
    """Convert Special:FilePath URL into a fast resized Wikimedia thumbnail URL."""
    fname = urllib.parse.unquote(commons_url.split('/Special:FilePath/')[-1].split('?')[0])
    fname = fname.replace(' ', '_')
    # Direct Special:FilePath?width=400 works reliably without computing md5 path edge cases
    return f'https://commons.wikimedia.org/wiki/Special:FilePath/{urllib.parse.quote(fname)}?width={width}'


def query_wikidata(category: str, qid: str, limit: int, offset: int = 0, min_sitelinks: int = 10):
    sparql = f'''
SELECT DISTINCT ?person ?personLabel ?personLabelZh ?image ?sitelinks WHERE {{
  ?person wdt:P31 wd:Q5 ;
          wdt:P106 wd:{qid} ;
          wdt:P18 ?image ;
          wikibase:sitelinks ?sitelinks .
  FILTER(?sitelinks >= {min_sitelinks})
  OPTIONAL {{ ?person rdfs:label ?personLabelZh . FILTER(LANG(?personLabelZh) = "zh") }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,zh,fr,de,es,ja,ko". }}
}}
ORDER BY DESC(?sitelinks)
LIMIT {limit}
OFFSET {offset}
'''
    url = 'https://query.wikidata.org/sparql?' + urllib.parse.urlencode({'format': 'json', 'query': sparql})
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    rows = []
    for b in data.get('results', {}).get('bindings', []):
        uri = b['person']['value']
        entity_id = uri.rsplit('/', 1)[-1]
        img = b.get('image', {}).get('value', '')
        if not img:
            continue
        rows.append({
            'qid': entity_id,
            'name_en': b.get('personLabel', {}).get('value', entity_id),
            'name_zh': b.get('personLabelZh', {}).get('value', ''),
            'category': category,
            'sitelinks': int(b.get('sitelinks', {}).get('value', 0)),
            'image_url': wikimedia_thumb_url(img, width=400),
        })
    return rows


def fetch_entities(out_dir: Path, limit_per_cat: int, min_sitelinks: int):
    meta_file = out_dir / 'entities.jsonl'
    existing = {}
    if meta_file.exists():
        with open(meta_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    existing[rec['qid']] = rec
    print(f'[Wikidata] Existing cached entities: {len(existing)}')

    added = 0
    for cat, qids in CATEGORY_QIDS.items():
        # Fetch evenly across sub-types and deduplicate by QID
        per_q = max(50, limit_per_cat // len(qids) + 200)
        cat_found = {}
        for qid in qids:
            try:
                rows = query_wikidata(cat, qid, limit=per_q, min_sitelinks=min_sitelinks)
                print(f'  [{cat}/{qid}] got {len(rows)} rows')
                for r in rows:
                    if r['qid'] not in cat_found:
                        cat_found[r['qid']] = r
            except Exception as e:
                print(f'  [{cat}/{qid}] WARN: {e}')
            time.sleep(1.0)
        # Keep top limit_per_cat by sitelinks
        top_rows = sorted(cat_found.values(), key=lambda r: r['sitelinks'], reverse=True)[:limit_per_cat]
        for r in top_rows:
            if r['qid'] not in existing:
                existing[r['qid']] = r
                added += 1

    with open(meta_file, 'w', encoding='utf-8') as f:
        for rec in sorted(existing.values(), key=lambda r: r['sitelinks'], reverse=True):
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print(f'[Wikidata] Total entities saved: {len(existing)} (+{added} new)')
    return list(existing.values())


def download_one(rec: dict, img_dir: Path):
    out_path = img_dir / f"{rec['qid']}.jpg"
    if out_path.exists() and out_path.stat().st_size > 1000:
        return rec['qid'], str(out_path), 'cached'
    url = rec['image_url']
    try:
        req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        if len(data) < 1000:
            return rec['qid'], '', 'too_small'
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return rec['qid'], '', 'decode_fail'
        cv2.imwrite(str(out_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        return rec['qid'], str(out_path), 'ok'
    except Exception as e:
        return rec['qid'], '', f'err:{type(e).__name__}'


def cmd_fetch(args):
    out_dir = Path(args.out_dir)
    img_dir = out_dir / 'raw'
    aligned_dir = out_dir / 'aligned_112'
    img_dir.mkdir(parents=True, exist_ok=True)
    aligned_dir.mkdir(parents=True, exist_ok=True)

    entities = fetch_entities(out_dir, args.limit_per_cat, args.min_sitelinks)
    entities = sorted(entities, key=lambda r: r['sitelinks'], reverse=True)

    # Download portraits politely with small concurrency
    stats = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(download_one, r, img_dir) for r in entities]
        for fut in tqdm(as_completed(futs), total=len(futs), desc='Downloading portraits'):
            qid, path, status = fut.result()
            stats[status] = stats.get(status, 0) + 1
    print('[Download] stats:', stats)

    # Align with YuNet (CPU, super fast ~700 img/s)
    det = YuNetDetector(args.det, score_thresh=0.55)
    aligned_records = []
    no_face = 0
    for rec in tqdm(entities, desc='Aligning watchlist faces'):
        raw_p = img_dir / f"{rec['qid']}.jpg"
        if not raw_p.exists():
            continue
        aln_p = aligned_dir / f"{rec['qid']}.jpg"
        if aln_p.exists():
            rec_out = dict(rec)
            rec_out['aligned_path'] = str(aln_p)
            aligned_records.append(rec_out)
            continue
        bgr = cv2.imread(str(raw_p))
        if bgr is None:
            continue
        faces = det.detect(bgr)
        if not faces:
            no_face += 1
            continue
        # Prefer largest clear face
        aligned = align_face_5pt(bgr, faces[0]['landmarks'], out_size=112)
        bs = blur_score(aligned)
        if bs < 10.0:
            no_face += 1
            continue
        cv2.imwrite(str(aln_p), aligned, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        rec_out = dict(rec)
        rec_out['aligned_path'] = str(aln_p)
        rec_out['blur'] = round(bs, 1)
        aligned_records.append(rec_out)

    manifest = out_dir / 'aligned_manifest.jsonl'
    with open(manifest, 'w', encoding='utf-8') as f:
        for r in aligned_records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'[Align] Saved {len(aligned_records)} aligned VIP portraits to {manifest} (skipped/no_face={no_face})')


def cmd_embed(args):
    import onnxruntime as ort
    out_dir = Path(args.out_dir)
    manifest = out_dir / 'aligned_manifest.jsonl'
    records = [json.loads(l) for l in open(manifest, encoding='utf-8') if l.strip()]
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if not args.cpu else ['CPUExecutionProvider']
    sess = ort.InferenceSession(args.rec, providers=providers)
    in_name = sess.get_inputs()[0].name

    embs = []
    meta = []
    batch_imgs = []
    batch_recs = []

    def flush():
        if not batch_imgs:
            return
        x = np.stack(batch_imgs, axis=0)
        xf = np.ascontiguousarray(x[:, :, :, ::-1])
        e1 = sess.run(None, {in_name: x})[0]
        e2 = sess.run(None, {in_name: xf})[0]
        e1 /= (np.linalg.norm(e1, axis=1, keepdims=True) + 1e-12)
        e2 /= (np.linalg.norm(e2, axis=1, keepdims=True) + 1e-12)
        e = e1 + e2
        e /= (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
        embs.append(e.astype(np.float16))
        meta.extend(batch_recs)
        batch_imgs.clear()
        batch_recs.clear()

    for r in tqdm(records, desc='Embedding watchlist'):
        bgr = cv2.imread(r['aligned_path'])
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = np.transpose((rgb - 127.5) / 127.5, (2, 0, 1))
        batch_imgs.append(x)
        batch_recs.append({
            'qid': r['qid'],
            'name_en': r['name_en'],
            'name_zh': r.get('name_zh', ''),
            'category': r['category'],
            'sitelinks': r['sitelinks'],
        })
        if len(batch_imgs) >= args.batch_size:
            flush()
    flush()

    mat = np.concatenate(embs, axis=0) if embs else np.zeros((0, 512), dtype=np.float16)
    np.save(args.out_emb, mat)
    Path(args.out_meta).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[Embed] Saved {args.out_emb} shape={mat.shape} ({mat.nbytes/1e6:.2f} MB) + {args.out_meta}')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)

    pf = sub.add_parser('fetch')
    pf.add_argument('--out-dir', default='/workspace/data/watchlist')
    pf.add_argument('--det', default='/workspace/models/face_detection_yunet_2023mar.onnx')
    pf.add_argument('--limit-per-cat', type=int, default=1500)
    pf.add_argument('--min-sitelinks', type=int, default=15)
    pf.add_argument('--workers', type=int, default=6)
    pf.set_defaults(func=cmd_fetch)

    pe = sub.add_parser('embed')
    pe.add_argument('--out-dir', default='/workspace/data/watchlist')
    pe.add_argument('--rec', required=True)
    pe.add_argument('--out-emb', default='/workspace/outputs/watchlist_embeddings_fp16.npy')
    pe.add_argument('--out-meta', default='/workspace/outputs/watchlist_meta.json')
    pe.add_argument('--batch-size', type=int, default=64)
    pe.add_argument('--cpu', action='store_true')
    pe.set_defaults(func=cmd_embed)

    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
