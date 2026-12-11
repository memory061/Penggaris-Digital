"""Pipeline Penggaris Digital.

Logika otomatis disalin dari Penggaris_Digital_FINAL.ipynb (sel parameter,
make_binary_mask, run_main_pipeline). Tambahan untuk demo hanya koreksi manual
(parameter manual_circle / coin_index / object_index) dan citra tahapan.
"""
import cv2
import numpy as np

COIN_DIAMETER_MM = 24.1
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
GAUSSIAN_KERNEL = (9, 9)
ADAPTIVE_BLOCK_SIZE = 101
ADAPTIVE_C = 11
MORPH_OPEN_KERNEL = (5, 5)
MORPH_CLOSE_KERNEL = (5, 5)
MIN_CONTOUR_AREA = 100

SCENARIOS = {
    'Ablasi 2 - Tanpa Morfologi (terpilih)': dict(use_clahe=True, use_morphology=False, threshold_method='adaptive', use_rotated_rect=True),
    'Metode Utama Awal': dict(use_clahe=True, use_morphology=True, threshold_method='adaptive', use_rotated_rect=True),
    'Ablasi 1 - Tanpa CLAHE': dict(use_clahe=False, use_morphology=True, threshold_method='adaptive', use_rotated_rect=True),
    'Ablasi 3 - Otsu': dict(use_clahe=True, use_morphology=True, threshold_method='otsu', use_rotated_rect=True),
    'Ablasi 4 - Bounding Rect': dict(use_clahe=True, use_morphology=True, threshold_method='adaptive', use_rotated_rect=False),
}


def decode_image(data: bytes):
    """Setara cv2.imread (termasuk rotasi EXIF), tetapi dari byte unggahan."""
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def contour_circularity(contour):
    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0:
        return 0.0
    return float(4 * np.pi * cv2.contourArea(contour) / (perimeter ** 2))


def segment(image, use_clahe, use_morphology, threshold_method):
    """Kembalikan mask biner dan citra tiap tahapan."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    stages = {'Grayscale': gray}

    processed = gray
    if use_clahe:
        processed = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID).apply(gray)
        stages['CLAHE'] = processed

    blurred = cv2.GaussianBlur(processed, GAUSSIAN_KERNEL, 0)
    stages['Gaussian Blur'] = blurred

    if threshold_method == 'adaptive':
        max_odd = min(gray.shape[:2])
        if max_odd % 2 == 0:
            max_odd -= 1
        block = min(ADAPTIVE_BLOCK_SIZE, max_odd)
        if block < 3:
            raise ValueError('Resolusi gambar terlalu kecil untuk Adaptive Thresholding.')
        if block % 2 == 0:
            block -= 1
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, block, ADAPTIVE_C)
        stages['Adaptive Threshold'] = binary
    else:
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        stages['Otsu Threshold'] = binary

    if use_morphology:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_OPEN_KERNEL)
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, MORPH_CLOSE_KERNEL)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_close)
        stages['Opening + Closing'] = binary

    return binary, stages


def _describe(index, contour):
    (cx, cy), radius = cv2.minEnclosingCircle(contour)
    area = float(cv2.contourArea(contour))
    circle_area = np.pi * radius ** 2 if radius > 0 else 0.0
    return {
        'index': index, 'contour': contour, 'center': (float(cx), float(cy)),
        'radius': float(radius), 'area': area,
        'circularity': contour_circularity(contour),
        'fill_ratio': float(area / circle_area) if circle_area > 0 else 0.0,
    }


def _score(c):
    return c['radius'] * (0.65 + 0.35 * c['circularity']) * (0.75 + 0.25 * c['fill_ratio'])


def find_coin_candidates(contours, min_dim):
    """Filter bentuk + penolakan lingkaran di dalam benda besar, diurutkan skor."""
    min_r, max_r = max(8.0, 0.012 * min_dim), 0.12 * min_dim
    records = [_describe(i, c) for i, c in enumerate(contours)]
    records = [r for r in records
               if min_r <= r['radius'] <= max_r and r['circularity'] >= 0.42 and r['fill_ratio'] >= 0.48]
    external = [
        r for r in records
        if not any(cv2.contourArea(o) > r['area'] * 4 and cv2.pointPolygonTest(o, r['center'], False) >= 0
                   for o in contours)
    ]
    return sorted(external or records, key=_score, reverse=True)


def measure(image, coin_diameter_mm=COIN_DIAMETER_MM, use_clahe=True, use_morphology=False,
            threshold_method='adaptive', use_rotated_rect=True,
            coin_index=None, manual_circle=None, object_index=None):
    """Ukur satu citra BGR.

    coin_index    : nomor urut kandidat koin (0 = pilihan otomatis).
    manual_circle : (x, y, r) koin ditentukan pengguna.
    object_index  : nomor urut objek, diurutkan dari luas terbesar.
    """
    min_dim = min(image.shape[:2])
    binary, stages = segment(image, use_clahe, use_morphology, threshold_method)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= MIN_CONTOUR_AREA]
    candidates = find_coin_candidates(contours, min_dim)
    result = {'success': False, 'binary': binary, 'stages': stages, 'contours': contours,
              'candidates': candidates, 'annotated': image, 'objects': []}

    def fail(reason):
        result['reason'] = reason
        return result

    if manual_circle is None:
        if len(contours) < 2:
            return fail(f'Kontur valid kurang dari dua ({len(contours)})')
        if not candidates:
            return fail('Koin tidak ditemukan: tidak ada kontur yang memenuhi ukuran dan bentuk koin')
        coin = candidates[min(coin_index or 0, len(candidates) - 1)]
        coin_contour, coin_center = coin['contour'], coin['center']
        coin_radius, coin_area = coin['radius'], coin['area']
        others = [c for c in contours if not np.array_equal(c, coin_contour)]
    else:
        x, y, coin_radius = map(float, manual_circle)
        coin_center, coin_area = (x, y), np.pi * coin_radius ** 2
        coin_contour = None
        # Buang kontur yang pusatnya berada di dalam lingkaran manual (itu koinnya).
        others = [c for c in contours
                  if np.hypot(*np.subtract(cv2.minEnclosingCircle(c)[0], coin_center)) > coin_radius]

    objects = [c for c in others if cv2.contourArea(c) >= coin_area * 0.08]
    if not objects:
        return fail('Objek target tidak ditemukan setelah kontur koin dipisahkan')
    # sorted() stabil, sehingga elemen pertama sama dengan max(..., key=contourArea).
    objects = sorted(objects, key=cv2.contourArea, reverse=True)
    result['objects'] = objects
    obj = objects[min(object_index or 0, len(objects) - 1)]
    if float(cv2.contourArea(obj)) <= coin_area * 0.12:
        return fail('Kontur objek terlalu kecil dibanding kandidat koin; perlu pemeriksaan foto')

    mm_per_pixel = float(coin_diameter_mm / (2.0 * coin_radius))
    if use_rotated_rect:
        rect = cv2.minAreaRect(obj)
        length_px = float(max(rect[1]))
        box = cv2.boxPoints(rect).astype(np.int32)
    else:
        x, y, w, h = cv2.boundingRect(obj)
        length_px = float(max(w, h))
        box = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.int32)

    length_mm = float(length_px * mm_per_pixel)

    # Ketebalan garis mengikuti resolusi agar terlihat di foto besar (tidak memengaruhi ukuran).
    t = max(2, round(min_dim / 300))
    out = image.copy()
    if coin_contour is not None:
        cv2.drawContours(out, [coin_contour], -1, (0, 255, 0), t)
    cv2.drawContours(out, [obj], -1, (0, 0, 255), t)
    cv2.drawContours(out, [box], -1, (255, 0, 0), t)
    cv2.circle(out, (int(round(coin_center[0])), int(round(coin_center[1]))),
               int(round(coin_radius)), (0, 255, 0), t)
    scale = max(0.7, min_dim / 900)
    pos = (max(5, int(box[:, 0].min())), max(int(35 * scale), int(box[:, 1].min()) - 8))
    cv2.putText(out, f'{length_mm:.1f} mm', pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 0, 0), t, cv2.LINE_AA)

    h_img, w_img = image.shape[:2]
    bx, by, bw, bh = cv2.boundingRect(obj)
    result.update(
        success=True, reason='OK', length_mm=length_mm, length_px=length_px,
        mm_per_pixel=mm_per_pixel, coin_radius_px=float(coin_radius), annotated=out,
        coin_circularity=None if coin_contour is None else contour_circularity(coin_contour),
        touches_border=bx <= 1 or by <= 1 or bx + bw >= w_img - 1 or by + bh >= h_img - 1,
    )
    return result
