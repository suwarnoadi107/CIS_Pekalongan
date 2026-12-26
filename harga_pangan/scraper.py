import csv
import json
import re
from pathlib import Path
import requests
import urllib3

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "Output" / "FoodPrice"

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}

def unpack_nuxt(raw, idx, visited=None):
    if visited is None:
        visited = set()
    if not isinstance(idx, int) or idx < 0 or idx >= len(raw):
        return idx
    if idx in visited:
        return '...'
    visited = visited | {idx}
    val = raw[idx]
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    if isinstance(val, list):
        if len(val) > 0 and isinstance(val[0], str) and val[0] in ['ShallowReactive', 'Reactive', 'Set']:
            return unpack_nuxt(raw, val[1], visited) if len(val) > 1 else val
        return [unpack_nuxt(raw, x, visited) for x in val]
    if isinstance(val, dict):
        return {k: unpack_nuxt(raw, v, visited) for k, v in val.items()}
    return val

def scrape_sipokmas():
    base_url = 'https://sipokmas.pekalongankota.go.id'
    r_home = requests.get(base_url, headers=HEADERS, verify=False, timeout=20)
    
    # Extract commodity UUIDs
    uuids = list(dict.fromkeys(re.findall(r'/([0-9a-fA-F-]{36})', r_home.text)))
    
    commodities = []
    for u in uuids:
        try:
            url = f'{base_url}/{u}'
            r = requests.get(url, headers=HEADERS, verify=False, timeout=15)
            matches = re.findall(r'<script[^>]*id=\"__NUXT_DATA__\"[^>]*>(.*?)</script>', r.text, re.DOTALL)
            if not matches:
                continue
            raw = json.loads(matches[0])
            detail = None
            for i, item in enumerate(raw):
                if isinstance(item, dict) and 'product' in item:
                    detail = unpack_nuxt(raw, i)
                    break
            
            if detail:
                p = detail.get('product', {})
                commodities.append({
                    'name': p.get('name'),
                    'satuan': f"{p.get('per')} {p.get('unit')}",
                    'harga': detail.get('price'),
                    'tanggal_update': detail.get('date'),
                    'markets': detail.get('markets', [])
                })
        except Exception as e:
            print(f'Error scraping commodity {u}: {e}')
            
    return commodities

def scrape_dishanpan():
    url = 'https://dishanpanpekalongankab.org/assets/data/harga-pangan.json'
    r = requests.get(url, headers=HEADERS, verify=False, timeout=15)
    data = r.json()
    
    # Check Last-Modified header
    date_val = '2026-03-16'
    last_mod = r.headers.get('Last-Modified')
    if last_mod:
        # e.g., Mon, 16 Mar 2026 19:05:36 GMT -> 2026-03-16
        m = re.search(r'(\d{1,2})\s+([A-Za-z]{3})\s+(\d{4})', last_mod)
        if m:
            day, mon_str, year = m.groups()
            months = {'Jan': '01', 'Feb': '02', 'Mar': '03', 'Apr': '04', 'May': '05', 'Jun': '06',
                      'Jul': '07', 'Aug': '08', 'Sep': '09', 'Oct': '10', 'Nov': '11', 'Dec': '12'}
            mon = months.get(mon_str, '01')
            date_val = f'{year}-{mon}-{int(day):02d}'
            
    items = []
    for item in data.get('komoditas', []):
        items.append({
            'name': item.get('nama'),
            'satuan': '1 kg',
            'harga': int(item.get('harga')),
            'tanggal_update': date_val
        })
    return items

def main():
    print('Mengambil data SIPOKMAS Kota Pekalongan...')
    sipokmas_items = scrape_sipokmas()
    print(f'Berhasil mengambil {len(sipokmas_items)} komoditas dari SIPOKMAS.')

    print('Mengambil data Dishanpan Jawa Tengah...')
    dishanpan_items = scrape_dishanpan()
    print(f'Berhasil mengambil {len(dishanpan_items)} komoditas dari Dishanpan.')

    fieldnames = ['tanggal_update', 'komoditas/barang', 'satuan', 'harga', 'sumber', 'tingkat']

    rows_main = []
    for item in sipokmas_items:
        rows_main.append({
            'tanggal_update': item['tanggal_update'],
            'komoditas/barang': item['name'],
            'satuan': item['satuan'],
            'harga': item['harga'],
            'sumber': 'https://sipokmas.pekalongankota.go.id/',
            'tingkat': 'kota'
        })

    for item in dishanpan_items:
        rows_main.append({
            'tanggal_update': item['tanggal_update'],
            'komoditas/barang': item['name'],
            'satuan': item['satuan'],
            'harga': item['harga'],
            'sumber': 'https://dishanpanpekalongankab.org/data-pangan/',
            'tingkat': 'provinsi'
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    main_csv = OUTPUT_DIR / 'harga_pangan.csv'
    with open(main_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_main)
    print(f'File {main_csv} berhasil disimpan ({len(rows_main)} baris).')

    # Detail pasar
    rows_detail = list(rows_main)
    for item in sipokmas_items:
        for m in item.get('markets', []):
            mkt_name = m.get('name')
            rows_detail.append({
                'tanggal_update': item['tanggal_update'],
                'komoditas/barang': f"{item['name']} ({mkt_name})",
                'satuan': item['satuan'],
                'harga': m.get('price'),
                'sumber': f"https://sipokmas.pekalongankota.go.id/ ({mkt_name})",
                'tingkat': 'kota'
            })

    detail_csv = OUTPUT_DIR / 'harga_pangan_detail_pasar.csv'
    with open(detail_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_detail)
    print(f'File {detail_csv} berhasil disimpan ({len(rows_detail)} baris).')

if __name__ == '__main__':
    main()
