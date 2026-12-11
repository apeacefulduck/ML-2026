"""Combine completed extracted sessions into one training CSV on Jetson or Windows."""
import argparse
import csv
from pathlib import Path
from live_dataset import FIELDS

def combine(root, output):
    root, output = Path(root), Path(output)
    rows = []
    ids = set()
    for meta in sorted(root.rglob('session.json')):
        import json
        state = json.loads(meta.read_text(encoding='utf-8'))
        csv_path = meta.parent / 'etiketler.csv'
        if state.get('active') is not False or not csv_path.is_file(): continue
        session_id = state['session_id']
        if session_id in ids: raise ValueError(f'Tekrarlanan oturum: {session_id}')
        ids.add(session_id)
        with csv_path.open(encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                if row['session_id'] != session_id or row['status'] not in ('ok','no_target'): raise ValueError(f'Hatalı etiket: {csv_path}')
                image = (meta.parent / 'raw' / session_id / Path(row['image_path'].replace('\\','/')).name).resolve()
                if not image.is_file(): raise FileNotFoundError(image)
                row['image_path'] = str(image)
                rows.append(row)
    if not rows: raise ValueError('Tamamlanmış etiketli oturum bulunamadı')
    if output.exists(): raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=FIELDS);out.writeheader();out.writerows(rows)
    print(f'{len(ids)} oturum, {len(rows)} görüntü: {output}')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('oturumlar',type=Path);parser.add_argument('cikti_csv',type=Path)
    args=parser.parse_args();combine(args.oturumlar,args.cikti_csv)
