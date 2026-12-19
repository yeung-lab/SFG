"""extract_gedit_pa.py <saved GEdit-Bench dir> <out dir>: same output as extract_gedit.py, reading the save_to_disk Arrow
shards (data-0000k-of-00009.arrow, Arrow IPC streams, in order) with pyarrow instead of `datasets`. Image columns are
{bytes, path} structs; input_image_raw bytes are decoded with PIL and re-saved losslessly as PNG."""
import io, json, sys, glob
from collections import Counter
from pathlib import Path
import pyarrow as pa
from PIL import Image
src, out = Path(sys.argv[1]), Path(sys.argv[2])
(out / 'src').mkdir(parents=True, exist_ok=True)
rows = []
files = sorted(glob.glob(str(src / 'data-*-of-*.arrow')))
for f in files:
    with pa.memory_map(f) as mm:
        tab = pa.ipc.open_stream(mm).read_all()
    for r in tab.to_pylist():
        if r['instruction_language'] != 'en':
            continue
        i = len(rows)
        raw = Image.open(io.BytesIO(r['input_image_raw']['bytes'])).convert('RGB')
        inp = Image.open(io.BytesIO(r['input_image']['bytes']))
        raw.save(out / 'src' / f'{i:05d}.png')
        rows.append(dict(idx=i, key=r['key'], task_type=r['task_type'], instruction=r['instruction'],
                         intersection_exist=bool(r['Intersection_exist']), image=f'src/{i:05d}.png',
                         raw_size=list(raw.size), input_image_size=list(inp.size)))
(out / 'items_en.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in rows))
print(len(files), 'files', len(rows), 'en rows', dict(Counter(x['task_type'] for x in rows)))
import statistics
print('raw area median', statistics.median(a * b for a, b in (x['raw_size'] for x in rows)),
      'input area median', statistics.median(a * b for a, b in (x['input_image_size'] for x in rows)),
      'raw max', max(a * b for a, b in (x['raw_size'] for x in rows)))
