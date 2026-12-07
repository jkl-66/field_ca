"""Official PanTS case metadata (BodyMaps/PanTSMini metadata.xlsx, sheet "PanTS_metadata"; also a CSV export of it).

Columns of the official workbook (verbatim headers): 'PanTS ID', 'shape', 'spacing', 'ct phase', 'sex', 'age', 'manufacturer',
'manufacturer model', 'study type', 'site', 'site detail', 'site nationality', 'study year', 'tumor?', 'structured report'.
A CSV variant seen in the wild uses 'BDMAP ID' for the id and 'number of pancreatic lesion instances' instead of 'tumor?';
both are accepted. The .xlsx is read with the standard library only (zipfile + XML; shared strings resolved, no formulas
evaluated), so no Excel package is needed.

Official split (PanTS README): PanTS-tr = PanTS_00000001..PanTS_00009000 (ImageTr/LabelTr), PanTS-te = PanTS_00009001..
PanTS_00009901 (ImageTe/LabelTe). Test ids are never returned by train_ids()/healthy_train_hosts()."""
from __future__ import annotations
import csv, re, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
TEST_FIRST, TEST_LAST = 9001, 9901
ID_RE = re.compile(r'^(?:PanTS|BDMAP)_(\d{8})$')


def case_number(cid: str) -> int:
    m = ID_RE.match(cid)
    if not m:
        raise ValueError('not a PanTS or BDMAP id: %r' % cid)
    return int(m.group(1))


def is_test(cid: str) -> bool:
    # BDMAP_######## carries the same 8-digit number as PanTS_######## (docs/experiment_report/DATA_FORMAT.csv.txt),
    # so the official test range applies to both prefixes (a BDMAP test case must never become a host)
    return TEST_FIRST <= case_number(cid) <= TEST_LAST


def _col(ref):
    s = re.match(r'[A-Z]+', ref).group(0); n = 0
    for ch in s:
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path, sheet='PanTS_metadata'):
    with zipfile.ZipFile(path) as z:
        ss = []
        if 'xl/sharedStrings.xml' in z.namelist():
            for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si', NS):
                ss.append(''.join(t.text or '' for t in si.iter('{%s}t' % NS['m'])))
        wb = ET.fromstring(z.read('xl/workbook.xml'))
        rels = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        rid = {r.get('Id'): r.get('Target') for r in rels}
        part = None
        for s in wb.find('m:sheets', NS):
            if s.get('name') == sheet:
                part = rid[s.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')]
        if part is None:
            raise KeyError('sheet %r not in %s' % (sheet, path))
        part = part.lstrip('/')
        part = part if part.startswith('xl/') else 'xl/' + part
        rows = []
        for r in ET.fromstring(z.read(part)).find('m:sheetData', NS):
            vals = {}
            for c in r.findall('m:c', NS):
                t, v = c.get('t'), c.find('m:v', NS)
                if t == 's' and v is not None:
                    x = ss[int(v.text)]
                elif t == 'inlineStr':
                    x = ''.join(e.text or '' for e in c.iter('{%s}t' % NS['m']))
                else:
                    x = v.text if v is not None else None
                vals[_col(c.get('r'))] = x
            rows.append([vals.get(i) for i in range(max(vals) + 1)] if vals else [])
    head = [h.strip() if h else h for h in rows[0]]
    return [dict(zip(head, r + [None] * (len(head) - len(r)))) for r in rows[1:] if r]


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def _norm(row):
    """Common view of one row: case_id, phase, tumor (True/False/None = unknown), raw row."""
    cid = (row.get('PanTS ID') or row.get('BDMAP ID') or '').strip()
    tum = None
    if 'tumor?' in row and row['tumor?'] not in (None, ''):
        v = str(row['tumor?']).strip().lower()
        tum = True if v in ('yes', 'y', 'true', '1') else False if v in ('no', 'n', 'false', '0') else None
    elif row.get('number of pancreatic lesion instances') not in (None, ''):
        try:
            tum = int(float(row['number of pancreatic lesion instances'])) > 0
        except ValueError:
            tum = None
    return dict(case_id=cid, phase=(row.get('ct phase') or '').strip() or None, tumor=tum, raw=row)


def load(path) -> list[dict]:
    p = Path(path)
    rows = read_xlsx(p) if p.suffix.lower() == '.xlsx' else read_csv(p)
    out = [_norm(r) for r in rows]
    return [r for r in out if ID_RE.match(r['case_id'])]


def train_ids(rows):
    return [r['case_id'] for r in rows if not is_test(r['case_id'])]


def healthy_train_hosts(rows, label_dir, image_dir, phases=None):
    """Official-TRAIN cases whose metadata says tumour-free AND whose 28-class label shows no lesion voxels is checked later
    (fieldca.place.hosts); here: metadata 'tumor?' == no, TRAIN id, label + CT file present. Cases without a label file are
    image-only and are returned separately (no label is ever invented for them)."""
    keep, image_only = [], []
    for r in rows:
        cid = r['case_id']
        if is_test(cid) or r['tumor'] is not False:
            continue
        if phases and r['phase'] not in phases:
            continue
        lab, ct = Path(label_dir) / cid / 'combined_labels.nii.gz', Path(image_dir) / cid / 'ct.nii.gz'
        (keep if lab.exists() and ct.exists() else image_only).append(cid)
    return keep, image_only


def hu_phase_flag(meta_phase, aorta_hu):
    """Disagreement between the metadata 'ct phase' and the aorta HU (unenhanced blood ~40-60 HU; the legacy host_phase rule
    calls < 100 HU non-contrast). Flag: metadata Non-contrast with aorta >= 100 HU, or a contrast phase with aorta < 100 HU.
    None when either value is missing."""
    if meta_phase is None or aorta_hu is None:
        return None
    if meta_phase == 'Non-contrast':
        return bool(aorta_hu >= 100.0)
    return bool(aorta_hu < 100.0)
