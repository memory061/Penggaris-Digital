import cv2
import numpy as np
import pandas as pd
import streamlit as st

import pipeline as pl

st.set_page_config(page_title='Penggaris Digital', page_icon='📏', layout='wide', initial_sidebar_state='expanded')

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700;800&family=Bricolage+Grotesque:opsz,wdth,wght@12..96,75..100,600..800&display=swap');
.stApp { background: #FEF3E2; color: #3B2A14; }
h1, h2, h3, .hero-title, .result .big, .stat b { font-family: 'Sora', 'Source Sans Pro', sans-serif; }
[data-testid="stHeader"] { background: transparent; height: 2.5rem; }
.block-container { max-width: 100%; padding: 2.4rem 1.6rem 1rem; }

[data-testid="stSidebar"] { background: #FFFFFF; border-right: 6px solid #F4AE52; }
[data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] li { color: #3B2A14; }
.side-h { background: #F4AE52; border-radius: 8px; padding: 6px 12px; font-weight: 700; color: #3B2A14; margin: 6px 0; }
.side-box { background: #FEF3E2; border-radius: 10px; padding: 10px 14px; font-size: .86rem; color: #3B2A14;
            line-height: 1.55; }

/* judul besar */
.mat { position: relative; overflow: hidden; display: flex; align-items: center; justify-content: space-between;
       flex-wrap: wrap; gap: 2rem; padding: 2rem 2.4rem 3rem; margin-bottom: 14px; border-radius: 8px;
       background-color: #F4AE52;
       background-image: linear-gradient(rgba(255,255,255,.28) 1px, transparent 1px),
                         linear-gradient(90deg, rgba(255,255,255,.28) 1px, transparent 1px);
       background-size: 28px 28px; }
.mat:after { content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 18px;
             background-image: linear-gradient(90deg, #FEF3E2 1px, transparent 1px),
                               linear-gradient(90deg, #3B2A14 2px, transparent 2px);
             background-size: 8px 9px, 80px 18px; background-repeat: repeat-x; background-position: left bottom; }
.mat-title { font-family: 'Bricolage Grotesque', 'Sora', sans-serif; font-weight: 800; color: #3B2A14;
             font-size: clamp(2.5rem, 5.2vw, 4rem); line-height: 1; margin-bottom: .8rem;
             font-variation-settings: "wdth" 82; }
.mat p { margin: 0; max-width: 32rem; font-size: 1.05rem; line-height: 1.6; color: #3B2A14; }
.demo { display: flex; align-items: flex-end; gap: 1.4rem; margin-right: 1rem; }
.demo > div { display: flex; flex-direction: column; align-items: center; gap: .4rem; }
.coin { display: block; width: 66px; height: 66px; border-radius: 50%; background: #FEF3E2;
        box-shadow: inset 0 0 0 6px #3B2A14; }
.slab { display: block; width: 160px; height: 32px; border-radius: 3px; background: #FFFFFF;
        transform: rotate(-2deg); }
.bracket { height: 9px; border: 2px solid #3B2A14; border-top: none; box-sizing: border-box; }
.dim { font-weight: 700; color: #3B2A14; font-variant-numeric: tabular-nums; }

/* tab hasil uji */
.h { font-family: 'Bricolage Grotesque', 'Sora', sans-serif; font-size: 1.35rem; font-weight: 700; margin-top: 12px; }
.sub { color: #6B5538; font-size: .93rem; margin-bottom: 10px; line-height: 1.55; }
.big4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1.2rem; margin: .6rem 0; }
.big4 div { border-top: 4px solid #F4AE52; padding-top: .55rem; }
.big4 b { display: block; font-family: 'Bricolage Grotesque', 'Sora', sans-serif; font-size: 2.6rem;
          line-height: 1.1; font-variation-settings: "wdth" 80; }
.big4 span { font-size: .88rem; color: #6B5538; }
.note { border-left: 4px solid #F4AE52; background: #FFFFFF; padding: .8rem 1.1rem; font-size: .93rem;
        line-height: 1.6; margin: .8rem 0; }
.tbl .n { text-align: right; font-variant-numeric: tabular-nums; }
.tbl th.grp { text-align: center; }
.pickmark { display: inline-block; margin-left: 8px; padding: 1px 8px; font-size: .74rem; border-radius: 3px;
            background: #3B2A14; color: #FEF3E2; }
.tbl td.gap { width: 42%; }
.bar { display: inline-block; height: 9px; border-radius: 1px; margin-right: 8px; vertical-align: middle; }
.bar.ok { background: #4F8A5B; } .bar.mid { background: #F4AE52; } .bar.bad { background: #A8402B; }
.miss { font-style: italic; color: #A8402B; }

.stTabs [role="tablist"] { gap: 6px; background: #FFFFFF; border-radius: 14px; padding: 6px; width: 100%; }
.stTabs [role="tab"] { flex: 1; justify-content: center; border-radius: 10px; padding: 6px 12px; }
.stTabs [role="tab"] p { color: #3B2A14; font-weight: 700; }
.stTabs [role="tab"][aria-selected="true"] { background: #F4AE52; }
.stTabs .react-aria-SelectionIndicator { display: none; }
.stTabs [role="tablist"], .stTabs [role="tablist"]::before { border: none !important; box-shadow: none !important; }
.stTabs [role="tablist"]::after { display: none; }

.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 10px; margin: 6px 0 10px; }
.box { background: #FFFFFF; border-top: 5px solid #F4AE52; border-radius: 12px; padding: 12px 16px; }
.box b { display: block; color: #3B2A14; }
.box b.num { font-size: 1.35rem; }
.box span.txt { color: #6B5538; font-size: .88rem; }
.stat { background: #FFFFFF; border-radius: 14px; padding: 14px 18px; border-left: 6px solid #F4AE52; }
.stat b { display: block; font-size: 1.9rem; color: #3B2A14; }
.stat span { font-size: .85rem; color: #6B5538; }

.result { background: #F4AE52; border-radius: 16px; padding: 14px; text-align: center; color: #3B2A14; }
.result .big { font-size: 3rem; font-weight: 800; line-height: 1.2; }
.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 8px; }
.stats div { background: #FFFFFF; border-radius: 12px; padding: 8px; text-align: center; font-size: .78rem;
             color: #6B5538; }
.stats b { display: block; font-size: 1.1rem; color: #3B2A14; }
.legend { display: flex; flex-wrap: wrap; gap: 16px; font-size: .85rem; font-weight: 600; margin-bottom: 4px; }
.legend i { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 6px; }
.section { background: #F4AE52; border-radius: 10px; padding: 8px 16px; font-weight: 700; color: #3B2A14;
           margin: 14px 0 6px; }
.step b { color: #3B2A14; font-size: .92rem; } .step span { color: #6B5538; font-size: .8rem; }
.calc { background: #FFFFFF; border: 2px solid #F4AE52; border-radius: 12px; padding: 14px; min-height: 200px;
        display: flex; flex-direction: column; justify-content: center; gap: 6px; color: #3B2A14; font-size: .9rem; }
.calc b { font-size: 1.05rem; }

[class*="st-key-main_"] img { height: 440px; width: 100%; object-fit: contain; background: #FFFFFF;
                              border-radius: 14px; }
[class*="st-key-steps_"] img { height: 200px; width: 100%; object-fit: contain; background: #FFFFFF;
                               border-radius: 12px; }

.tbl { width: 100%; border-collapse: collapse; background: #FFFFFF; font-size: .9rem; }
.tbl th { background: #F4AE52; text-align: left; padding: 8px 12px; color: #3B2A14; position: sticky; top: 0; }
.tbl td { padding: 6px 12px; border-bottom: 1px solid #FBE3C0; }
.tbl tr.pick td { background: #FDE8C4; font-weight: 700; }
.scroll { max-height: 460px; overflow: auto; border-radius: 12px; border: 2px solid #F4AE52; }
.foot { text-align: center; font-size: .82rem; color: #6B5538; margin-top: 18px; padding-top: 10px;
        border-top: 2px solid #F4AE52; }

button[kind="primary"] { color: #3B2A14 !important; font-weight: 700; }
[data-testid="stFileUploaderDropzone"] { background: #FFFFFF; border: 2px dashed #F4AE52; border-radius: 14px; }
[data-testid="stMetric"] { background: #FFFFFF; border-left: 6px solid #F4AE52; border-radius: 14px;
                           padding: 10px 14px; }
</style>
"""

TYPES = ['jpg', 'jpeg', 'png', 'bmp', 'webp', 'tif', 'tiff']

def html(code):
    st.markdown(code, unsafe_allow_html=True)


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def boxes(items, big=False):
    cls = 'num' if big else ''
    html('<div class="grid">' + ''.join(
        f'<div class="box"><b class="{cls}">{a}</b><span class="txt">{b}</span></div>' for a, b in items) + '</div>')


def section(title):
    html(f'<div class="section">{title}</div>')


PHOTO_RESULTS = [  # dari output notebook, metode "Tanpa morfologi"
    ('01_calculator.jpg', True, 157, 161.2),
    ('02_compact-powder-sponge.jpg', True, 53, 60.0),
    ('03_ladaku.jpg', True, 90, 94.2),
    ('04_pen-tablet.jpg', True, 226, 230.9),
    ('05_smartphone.jpg', True, 160, 167.1),
    ('06_wet-wipes.jpg', True, 140, 134.3),
    ('07_jam-tangan.jpeg', True, 205, 201.0),
    ('08_gunting-kuku.jpeg', False, 77, None),
    ('09_lipstick.jpeg', True, 110, 114.2),
    ('10_brush.jpeg', True, 150, 149.2),
    ('11_pensil-alis.jpeg', True, 142, 142.9),
    ('12_keyboard-brush.jpeg', True, 122, 129.9),
    ('13_buku.jpg', True, 125, 137.0),
    ('14_cottonbuds.jpg', True, 73, 70.1),
    ('15_freshcare.jpg', True, 135, 132.6),
    ('16_lemstick.jpg', False, 80, None),
    ('17_proclin.jpg', True, 123, 121.8),
    ('18_sisir.jpg', True, 173, 277.0),
    ('19_Eyeshadow.JPG', True, 88, 89.5),
    ('20_Kartu-Anggota.JPG', True, 86, 83.1),
    ('21_Pengikis-Kuku.JPG', True, 94, 98.0),
    ('22_Tropicana-Slim.JPG', True, 75, 73.9),
    ('23_Tutup-besar.JPG', True, 58, 60.2),
    ('24_Tutup-kecil.JPG', True, 37, 37.6),
    ('25_baterai.jpg', False, 45, None),
    ('26_kamera.jpg', True, 85, 98.9),
    ('27_korek_api.jpg', True, 65, 65.0),
    ('28_pembersih_laptop.jpg', True, 120, 139.7),
    ('29_powerbank.jpg', True, 145, 155.6),
    ('30_sikat_baju.jpg', True, 105, 51.8),
]


def line_width(img):
    return max(2, min(img.shape[:2]) // 300)


def manual_controls(image, diameter, config, auto, key):
    """Koreksi manual. Mengembalikan (argumen tambahan, apakah dikoreksi)."""
    h, w = image.shape[:2]
    t = line_width(image)
    extra = {}
    with st.expander('Koreksi manual (bila deteksi gagal atau salah)', expanded=not auto['success']):
        mode = st.radio('Penentuan koin', ['Otomatis', 'Pilih kandidat lain', 'Lingkaran manual'],
                        horizontal=True, key=f'mode{key}')
        if mode == 'Pilih kandidat lain':
            cands = auto['candidates'][:10]
            if cands:
                preview = image.copy()
                for i, c in enumerate(cands):
                    p = tuple(int(v) for v in c['center'])
                    cv2.circle(preview, p, int(c['radius']), (0, 255, 255), t)
                    cv2.putText(preview, str(i + 1), p, cv2.FONT_HERSHEY_SIMPLEX,
                                max(1, min(h, w) / 600), (255, 0, 255), t)
                st.image(rgb(preview), width=450)
                extra['coin_index'] = st.selectbox('Nomor kandidat', range(len(cands)),
                                                   format_func=lambda i: str(i + 1), key=f'coin{key}')
            else:
                st.info('Tidak ada kandidat. Gunakan lingkaran manual.')
        elif mode == 'Lingkaran manual':
            x = st.slider('Posisi koin: kiri ke kanan', 0, w, w // 2, key=f'x{key}')
            y = st.slider('Posisi koin: atas ke bawah', 0, h, h // 2, key=f'y{key}')
            r = st.slider('Jari-jari koin', 5, max(6, min(h, w) // 4), max(6, min(h, w) // 20), key=f'r{key}')
            extra['manual_circle'] = (x, y, r)
            preview = image.copy()
            cv2.circle(preview, (x, y), r, (0, 255, 0), t)
            st.image(rgb(preview), caption='Paskan lingkaran hijau tepat di tepi koin', width=450)

        n = len(pl.measure(image, diameter, **config, **extra)['objects'])
        if n > 1:
            extra['object_index'] = st.selectbox('Benda yang diukur (urut dari yang terbesar)', range(min(5, n)),
                                                 format_func=lambda i: f'Benda ke-{i + 1}', key=f'obj{key}')
    return extra, mode != 'Otomatis' or extra.get('object_index', 0) != 0


def result_view(file, src, diameter, config):
    """Hasil di atas, proses pengolahan langsung di bawahnya."""
    key = f'{src}{file.file_id}'
    image = pl.decode_image(file.getvalue())
    if image is None:
        st.error('File tidak bisa dibaca sebagai gambar.')
        return
    auto = pl.measure(image, diameter, **config)
    left, right = st.columns([13, 7], gap='medium')
    # Kolom kanan: koreksi manual diproses dulu karena menentukan hasil, tetapi tampil di bawah angka.
    with right:
        top = st.container()
        extra, manual = manual_controls(image, diameter, config, auto, key)
    res = pl.measure(image, diameter, **config, **extra)

    with left:
        html('<div class="legend"><span><i style="background:#00C800"></i>Koin</span>'
             '<span><i style="background:#E00000"></i>Tepi benda</span>'
             '<span><i style="background:#0040FF"></i>Kotak ukur</span></div>')
        with st.container(key=f'main_{src}'):
            st.image(rgb(res['annotated']), width='stretch')

    with top:
        if not res['success']:
            st.error(res['reason'])
            st.write('Coba **koreksi manual** di bawah, atau foto ulang dengan alas polos terang.')
        else:
            label = 'Panjang benda (dikoreksi manual)' if manual else 'Panjang benda'
            html(f'<div class="result"><div>{label}</div><div class="big">{res["length_mm"]:.1f} mm</div>'
                 f'<div>setara {res["length_mm"] / 10:.2f} cm</div></div>')
            html(f'<div class="stats"><div><b>{2 * res["coin_radius_px"]:.0f} px</b>lebar koin</div>'
                 f'<div><b>{res["length_px"]:.0f} px</b>panjang benda</div>'
                 f'<div><b>{res["mm_per_pixel"]:.4f}</b>mm per piksel</div></div>')
            if res['touches_border']:
                st.warning('Benda menyentuh tepi foto, mungkin terpotong.')
            circ = res['coin_circularity']
            if circ is not None and circ < 0.8:
                st.warning('Bentuk koin kurang bulat. Pastikan itu benar koinnya.')
            st.caption('Cek gambar dulu: lingkaran hijau harus di koin, kotak biru di benda.')
            a, b = st.columns(2, vertical_alignment='bottom')
            actual = a.number_input('Panjang asli (mm)', 0.0, step=1.0, key=f'gt{key}',
                                    help='Opsional, untuk melihat selisih.')
            ok, buf = cv2.imencode('.jpg', res['annotated'])
            b.download_button('Unduh hasil', buf.tobytes(), 'hasil_ukur.jpg', 'image/jpeg',
                              type='primary', key=f'dl{key}', width='stretch')
            if actual > 0:
                err = abs(res['length_mm'] - actual)
                st.write(f'Selisih: **{err:.1f} mm** ({err / actual * 100:.1f}%)')

    process_view(image, res, diameter, src)


def process_view(image, res, diameter, src):
    html('<div class="section">Proses pengolahan citra</div>')
    notes = {
        'Grayscale': 'Warna dibuang, tinggal terang-gelap.',
        'CLAHE': 'Kontras diperjelas per bagian kecil.',
        'Gaussian Blur': 'Dihaluskan untuk mengurangi bintik.',
        'Adaptive Threshold': 'Hitam-putih, ambang mengikuti sekitar.',
        'Otsu Threshold': 'Hitam-putih dengan satu ambang.',
        'Opening + Closing': 'Bintik dibuang, celah ditutup.',
    }
    steps = [('Foto asli', rgb(image), 'Gambar masukan.')]
    steps += [(name, img, notes[name]) for name, img in res['stages'].items()]
    contour_img = image.copy()
    cv2.drawContours(contour_img, res['contours'], -1, (255, 0, 255), line_width(image))
    steps.append(('Kontur', rgb(contour_img), f"{len(res['contours'])} garis tepi ditemukan."))
    steps.append(('Hasil akhir', rgb(res['annotated']),
                  'Koin dan benda dipilih, lalu diukur.' if res['success'] else 'Gagal diukur.'))

    calc = f'<div class="calc"><div><b>Belum bisa dihitung</b><br>{res["reason"]}</div></div>'
    if res['success']:
        coin_px = 2 * res['coin_radius_px']
        calc = (f'<div class="calc"><div>Skala<br><b>{diameter:.2f} ÷ {coin_px:.1f} px</b><br>'
                f'= {res["mm_per_pixel"]:.4f} mm/px</div><div>Panjang<br><b>{res["length_px"]:.1f} px × skala</b><br>'
                f'= {res["length_mm"]:.1f} mm</div></div>')

    # Kartu perhitungan mengisi kotak kosong di baris terakhir.
    cells = list(enumerate(steps, 1)) + [(None, calc)]
    with st.container(key=f'steps_{src}'):
        for start in range(0, len(cells), 4):
            for col, (number, item) in zip(st.columns(4), cells[start:start + 4]):
                with col:
                    if number is None:
                        html(item)
                        continue
                    name, img, note = item
                    st.image(img, width='stretch')
                    html(f'<div class="step"><b>{number}. {name}</b><br><span>{note}</span></div>')


def batch_view(diameter, config, scenario):
    st.write('Unggah beberapa foto. Kalau ingin menghitung galat, tambahkan CSV berisi kolom '
             '`filename` dan `length_mm`. Mode ini selalu memakai deteksi otomatis.')
    a, b = st.columns(2)
    photos = a.file_uploader('Foto-foto', type=TYPES, accept_multiple_files=True, key='batch')
    gt_file = b.file_uploader('Panjang asli (CSV, opsional)', type=['csv'])
    if not photos:
        return

    signature = (tuple(p.file_id for p in photos), gt_file.file_id if gt_file else None, diameter, scenario)
    if st.button('Ukur semua', type='primary'):
        truth = {}
        if gt_file:
            gt_file.seek(0)
            gt = pd.read_csv(gt_file, sep=None, engine='python', encoding='utf-8-sig')
            gt.columns = gt.columns.str.strip().str.lower()
            if not {'filename', 'length_mm'} <= set(gt.columns):
                st.error("CSV wajib punya kolom 'filename' dan 'length_mm'.")
                return
            gt['filename'] = gt['filename'].astype(str).str.strip()
            if gt['filename'].duplicated().any():
                st.error('Ada nama file ganda di CSV.')
                return
            truth = dict(zip(gt['filename'], pd.to_numeric(gt['length_mm'], errors='coerce')))

        rows, previews, bar = [], [], st.progress(0.0)
        for i, photo in enumerate(photos):
            img = pl.decode_image(photo.getvalue())
            r = pl.measure(img, diameter, **config) if img is not None else {'success': False, 'reason': 'Gagal membaca'}
            actual = truth.get(photo.name, np.nan)
            est = r.get('length_mm', np.nan)
            err = abs(est - actual) if actual > 0 else np.nan
            rows.append({'filename': photo.name, 'berhasil': r['success'], 'estimasi_mm': est, 'asli_mm': actual,
                         'galat_mm': err, 'galat_persen': err / actual * 100 if actual > 0 else np.nan,
                         'keterangan': r['reason']})
            if r.get('annotated') is not None:
                small = r['annotated']
                k = 500 / max(small.shape[:2])
                small = cv2.resize(small, None, fx=min(1, k), fy=min(1, k), interpolation=cv2.INTER_AREA)
                caption = f'{photo.name}: {est:.1f} mm' if r['success'] else f'{photo.name}: gagal'
                previews.append((rgb(small), caption))
            bar.progress((i + 1) / len(photos))
        bar.empty()
        st.session_state['batch_result'] = (signature, pd.DataFrame(rows), previews)

    saved = st.session_state.get('batch_result')
    if not saved or saved[0] != signature:
        return
    _, table, previews = saved
    valid = table.dropna(subset=['galat_mm'])
    c = st.columns(3)
    c[0].metric('Terdeteksi', f"{int(table['berhasil'].sum())} dari {len(table)}")
    c[1].metric('Rata-rata galat (MAE)', f"{valid['galat_mm'].mean():.2f} mm" if len(valid) else '-')
    c[2].metric('Galat persen (MAPE)', f"{valid['galat_persen'].mean():.2f} %" if len(valid) else '-')
    if gt_file:
        st.caption(f'Galat dihitung dari {len(valid)} foto yang terdeteksi dan ada di CSV. '
                   '"Terdeteksi" belum tentu benar.')
    st.dataframe(table, hide_index=True)
    st.download_button('Unduh tabel (CSV)', table.to_csv(index=False).encode(), 'hasil.csv', 'text/csv',
                       type='primary')
    cols = st.columns(4)
    for i, (img, caption) in enumerate(previews):
        cols[i % 4].image(img, caption=caption, width='stretch')


def upload_tab(diameter, config):
    file = st.file_uploader('Pilih satu foto berisi benda dan koin', type=TYPES, key='up')
    if file:
        result_view(file, 'up', diameter, config)
        return
    boxes([
        ('1. Siapkan', 'Benda dan koin Rp1.000 di alas polos terang.'),
        ('2. Potret', 'Dari atas, tegak lurus, cahaya rata.'),
        ('3. Unggah', 'Pilih foto pada kotak di atas.'),
        ('4. Periksa', 'Pastikan koin dan benda ditandai benar.'),
    ])
    section('Yang akan tampil setelah foto diunggah')
    boxes([
        ('Hasil ukur', 'Panjang benda dalam mm dan cm.'),
        ('Gambar bertanda', 'Koin, tepi benda, dan kotak ukur.'),
        ('Tahapan pengolahan', 'Dari foto asli sampai hasil akhir.'),
        ('Rumus hitung', 'Cara piksel diubah menjadi milimeter.'),
    ])


def camera_tab(diameter, config):
    left, right = st.columns([13, 7], gap='medium')
    shot = None
    with left:
        if st.toggle('Nyalakan kamera', key='cam_on'):
            shot = st.camera_input('Potret dari atas', key='cam')
        else:
            st.info('Nyalakan kamera, lalu izinkan akses kamera di browser.')
    with right:
        boxes([
            ('Posisi kamera', 'Tepat di atas benda, jangan miring.'),
            ('Bingkai', 'Koin dan benda utuh, tidak menyentuh tepi.'),
            ('Alas', 'Polos terang, tanpa bayangan tajam.'),
            ('Catatan', 'Resolusi kamera browser bisa berbeda dari data uji.'),
        ])
    if shot:
        result_view(shot, 'cam', diameter, config)


def how_tab():
    section('Dari foto ke milimeter')
    boxes([
        ('1. Grayscale + CLAHE', 'Warna dibuang, kontras diperjelas per bagian (clip 2,0; petak 8×8).'),
        ('2. Gaussian Blur', 'Kernel 9×9 meredam bintik kecil.'),
        ('3. Adaptive Threshold', 'Memisahkan benda dari alas (blok 101, C = 11).'),
        ('4. Kontur', 'Garis tepi luar dicari, yang terlalu kecil dibuang.'),
    ])
    boxes([
        ('5. Kenali koin', 'Dipilih dari ukuran, kebulatan, dan kepadatan bentuk.'),
        ('6. Kenali benda', 'Kontur terbesar selain koin.'),
        ('7. Ukur', 'Sisi terpanjang kotak miring (minAreaRect).'),
        ('8. Kalibrasi', 'Diameter koin menjadi patokan mm per piksel.'),
    ])
    left, right = st.columns(2, gap='medium')
    with left:
        section('Rumus')
        st.latex(r'panjang\,(mm) = panjang\,(px) \times \frac{diameter\ koin\,(mm)}{diameter\ koin\,(px)}')
    with right:
        section('Keterbatasan')
        st.markdown('- Satu benda dan satu koin per foto.\n'
                    '- Foto miring atau benda tebal membuat hasil meleset.\n'
                    '- Bayangan, motif alas, atau benda bulat lain bisa mengecoh.')


def fmt(value, digits=1):
    """Angka dengan koma desimal."""
    return f'{value:.{digits}f}'.replace('.', ',')


def evaluation_tab():
    html('<div class="h">Seberapa akurat?</div><div class="sub">Pengujian pada 30 foto benda dengan panjang asli '
         'yang diukur manual, memakai metode bawaan aplikasi (tanpa morfologi).</div>')
    html('<div class="big4">'
         '<div><b>27 / 30</b><span>foto berhasil dideteksi (90%)</span></div>'
         '<div><b>10,49 mm</b><span>MAE, rata-rata selisih mutlak</span></div>'
         '<div><b>8,45%</b><span>MAPE, rata-rata selisih relatif</span></div>'
         '<div><b>3</b><span>foto gagal: gunting kuku, lemstick, baterai</span></div></div>')

    html('<div class="h">Perbandingan skenario ablasi</div><div class="sub">Setiap skenario mengubah satu komponen '
         'dari metode awal. Dua kolom kanan dihitung pada 17 foto yang berhasil di semua skenario.</div>')
    rows = [('Metode utama awal', 25, 25.710, 45.913, 8.306, 7.197, False),
            ('Tanpa CLAHE', 21, 28.700, 24.201, 32.955, 27.514, False),
            ('Tanpa morfologi', 27, 10.487, 8.450, 9.410, 6.693, True),
            ('Otsu pengganti adaptive', 25, 17.953, 24.178, 12.794, 18.263, False),
            ('Bounding rect pengganti minAreaRect', 25, 25.790, 46.037, 8.362, 7.268, False)]
    body = ''
    for name, found, *values, chosen in rows:
        mark = '<span class="pickmark">dipakai di aplikasi</span>' if chosen else ''
        body += (f'<tr class="{"pick" if chosen else ""}"><td>{name}{mark}</td><td class="n">{found} dari 30</td>'
                 + ''.join(f'<td class="n">{fmt(v, 2)}</td>' for v in values) + '</tr>')
    html('<div style="overflow-x:auto"><table class="tbl"><tr><th rowspan="2">Skenario</th>'
         '<th rowspan="2" class="n">Terdeteksi</th><th colspan="2" class="grp">Semua foto terdeteksi</th>'
         '<th colspan="2" class="grp">17 foto yang sama</th></tr><tr><th class="n">MAE (mm)</th>'
         '<th class="n">MAPE (%)</th><th class="n">MAE (mm)</th><th class="n">MAPE (%)</th></tr>'
         f'{body}</table></div>')

    html('<div class="note"><b>Kesalahan terbesar.</b> Sisir terukur 277,0 mm padahal 173 mm (lebih 104,0 mm), '
         'dan sikat baju 51,8 mm padahal 105 mm (kurang 53,2 mm). Keduanya menyumbang lebih dari separuh total '
         'selisih. Pada foto lain yang terdeteksi, selisihnya di bawah 20 mm.</div>'
         '<div class="note"><b>Catatan metodologi.</b> Skenario dipilih setelah melihat 30 foto yang sama dengan '
         'yang dihitung metriknya, jadi angka ini belum merupakan uji pada data baru.</div>')

    html('<div class="h">Hasil tiap foto</div><div class="sub">Batang hijau: selisih sampai 5% dari panjang asli. '
         'Oranye: 5-15%. Merah: lebih dari 15%. Tanda + berarti terlalu panjang, tanda - terlalu pendek.</div>')
    largest = max(abs(est - truth) for _, ok, truth, est in PHOTO_RESULTS if ok)
    body = ''
    for filename, ok, truth, est in PHOTO_RESULTS:
        label = filename.rsplit('.', 1)[0].split('_', 1)[1].replace('-', ' ').replace('_', ' ')
        if not ok:
            body += (f'<tr><td>{label}</td><td class="n">{truth}</td>'
                     '<td colspan="2" class="miss">koin tidak terdeteksi</td></tr>')
            continue
        diff = est - truth
        pct = abs(diff) / truth * 100
        level = 'ok' if pct <= 5 else 'mid' if pct <= 15 else 'bad'
        sign = '+' if diff > 0 else '-' if diff < 0 else ''
        body += (f'<tr><td>{label}</td><td class="n">{truth}</td><td class="n">{fmt(est)}</td>'
                 f'<td class="gap"><span class="bar {level}" style="width:{max(abs(diff) / largest * 80, 1):.1f}%">'
                 f'</span>{sign}{fmt(abs(diff))}</td></tr>')
    html('<div class="scroll"><table class="tbl"><tr><th>Benda</th><th class="n">Asli (mm)</th>'
         f'<th class="n">Estimasi (mm)</th><th>Selisih (mm)</th></tr>{body}</table></div>')


html(CSS)
with st.sidebar:
    html('<div class="side-h">Kalibrasi</div>')
    diameter = st.number_input('Diameter koin (mm)', 10.0, 40.0, pl.COIN_DIAMETER_MM, 0.05, format='%.2f',
                               help='Ukur koin yang dipakai bila bisa.')
    scenario = st.selectbox('Metode', list(pl.SCENARIOS))
    config = pl.SCENARIOS[scenario]
    html('<div class="side-h">Metode yang berjalan</div>')
    flow = (['Grayscale'] + (['CLAHE'] if config['use_clahe'] else []) + ['Gaussian Blur']
            + ['Adaptive Threshold' if config['threshold_method'] == 'adaptive' else 'Otsu']
            + (['Morfologi'] if config['use_morphology'] else [])
            + ['minAreaRect' if config['use_rotated_rect'] else 'Bounding Rect'])
    html(f'<div class="side-box">{" → ".join(flow)}</div>')
    html('<div class="side-h">Panduan foto</div>')
    html('<div class="side-box">• Alas polos terang<br>• Kamera tegak lurus<br>• Koin tidak menempel pada benda<br>'
         '• Seluruh benda terlihat</div>')

html('<div class="mat"><div><div class="mat-title">Penggaris Digital</div>'
     '<p>Ukur panjang benda dari satu foto. Taruh koin Rp1.000 di sampingnya sebagai patokan skala, '
     'lalu biarkan program membandingkan keduanya.</p></div>'
     '<div class="demo"><div><span class="coin"></span><div class="bracket" style="width:66px"></div>'
     '<div class="dim">24,1 mm</div></div><div><span class="slab"></span>'
     '<div class="bracket" style="width:160px;border-bottom-style:dashed"></div>'
     '<div class="dim">? mm</div></div></div></div>')

tabs = st.tabs(['Unggah foto', 'Kamera', 'Banyak foto', 'Cara kerja', 'Hasil uji'])
with tabs[0]:
    upload_tab(diameter, config)
with tabs[1]:
    camera_tab(diameter, config)
with tabs[2]:
    batch_view(diameter, config, scenario)
with tabs[3]:
    how_tab()
with tabs[4]:
    evaluation_tab()
html('<div class="foot">Penggaris Digital · Proyek Pengolahan Citra Digital · Hasil ukur berupa estimasi, '
     'bukan pengganti alat ukur terkalibrasi.</div>')