"""DeepACSA の大腿直筋パノラマ画像から、シミュレーターの「実画像モード」用データ real_data.js を作る。

画像は伸ばさずにそのまま使い、皮膚の線（位置と傾き）を記録する。
シミュレーターは、プローブ位置の皮膚の傾きに合わせて画像を回転させ、幅 4.5cm の窓を切り出す。

使い方:
  python -I tools/prepare_real.py <DeepACSA の RF フォルダ> <出力フォルダ>
  （RF フォルダには insert_images/ と insert_masks/ が入っている）

出典: Ritsche P. DeepACSA. Mendeley Data, V1 (2022), doi:10.17632/cjztczmd4w.1, CC BY 4.0
"""
import sys, os, io, json, base64
import numpy as np
from PIL import Image, ImageFilter

# (ファイル番号, 撮影レベル %, パノラマの拡大率 %)
# 同じ被験者の連続した画像。レベルは画面に焼き込まれた「CSA70」などの表示、拡大率は虫眼鏡アイコンの値を読んだもの。
PICKS = [(737, 70, 94), (739, 60, 87), (742, 50, 89), (743, 40, 93), (747, 30, 99), (749, 20, 100)]
BASE_PPC = 65.0   # 拡大率 100% のときの 1cm あたりのピクセル数（画面の深さ目盛りから測定）
HEADER = 115      # これより上（氏名・設定値などの表示欄）は使わない
FOOTER = 538      # これより下（目盛り）は使わない
STEP_CM = 0.1     # 皮膚の線を記録する間隔


def smooth(v, k):
    pad = np.pad(v, k, mode='edge')
    return np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode='same')[k:-k]


def prepare(img_path, mask_path, zoom):
    g = np.asarray(Image.open(img_path).convert('L'), dtype=np.float32).copy()
    m = np.asarray(Image.open(mask_path).convert('L'))
    g[:HEADER] = 0
    g[FOOTER:] = 0
    b =np.asarray(Image.fromarray(g.astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)), dtype=np.float32)
    h, w = g.shape
    cols = np.where((b[100:h - 40] > 12).mean(axis=0) > 0.45)[0]
    x_lo, x_hi = int(cols.min()), int(cols.max())
    xs = np.arange(x_lo, x_hi + 1)
    top = np.array([np.argmax(b[HEADER:, x] > 18) + HEADER for x in xs], dtype=np.float32)
    bot = np.array([h - 1 - np.argmax(b[::-1, x] > 3) for x in xs], dtype=np.float32)
    # 扇形の外（文字や目盛り）を消す
    keep = np.zeros_like(g, dtype=bool)
    for i, x in enumerate(xs):
        keep[int(max(top[i] - 4, HEADER)):int(bot[i]) + 1, x] = True
    g[~keep] = 0
    # 皮膚の線: 中央値でならし、急な段差（扇形の側面）を除いた最長区間を使う
    med = np.array([np.median(top[max(0, i - 6):i + 7]) for i in range(len(top))])
    sk = smooth(med, 15)
    slope = np.abs(np.gradient(sk))
    good = np.where(slope < 1.3)[0]
    runs = np.split(good, np.where(np.diff(good) > 1)[0] + 1)
    run = max(runs, key=len)
    rx = xs[run].astype(float); ry = sk[run]
    seg = np.hypot(np.diff(rx), np.diff(ry)); s = np.concatenate([[0], np.cumsum(seg)])
    ppc = BASE_PPC * zoom / 100.0
    S = np.arange(0, s[-1], STEP_CM * ppc)
    Px = np.interp(S, s, rx); Py = np.interp(S, s, ry)
    ang = np.arctan2(np.gradient(Py), np.gradient(Px))
    ang = smooth(ang, 3)
    # 画像を扇形の範囲で切り抜く（座標もずらす）
    y_lo = int(max(HEADER, top.min() - 4)); y_hi = int(bot.max()) + 1
    crop = (x_lo, y_lo, x_hi + 1, y_hi)
    im = Image.fromarray(g.astype(np.uint8)).crop(crop)
    mk = Image.fromarray(m).crop(crop)
    skin = [[round(float(x - x_lo), 1), round(float(y - y_lo), 1), round(float(a), 4)] for x, y, a in zip(Px, Py, ang)]
    # 大腿直筋の中心に一番近い皮膚の位置（cm）。クイズで画面に大腿直筋が入るようにするため
    yy, xx = np.nonzero(np.asarray(mk) > 127)
    rf_s = float(np.argmin((Px - x_lo - xx.mean()) ** 2 + (Py - y_lo - yy.mean()) ** 2) * STEP_CM) if len(xx) else None
    return im, mk, ppc, skin, rf_s


def b64(im, fmt, **kw):
    buf = io.BytesIO(); im.save(buf, fmt, **kw)
    return 'data:image/%s;base64,' % fmt.lower() + base64.b64encode(buf.getvalue()).decode()


def main(src, out):
    os.makedirs(out, exist_ok=True)
    data = []
    for num, level, zoom in PICKS:
        name = 'rectus_img_%d.tif' % num
        im, mk, ppc, skin, rf_s = prepare(os.path.join(src, 'insert_images', name), os.path.join(src, 'insert_masks', name), zoom)
        im.save(os.path.join(out, 'rf_%d.png' % level)); mk.save(os.path.join(out, 'rf_%d_mask.png' % level))
        data.append({'level': level, 'src': name, 'ppc': round(ppc, 2), 'skin': skin, 'rfS': rf_s,
                     'img': b64(im, 'JPEG', quality=88), 'mask': b64(mk.convert('1'), 'PNG', optimize=True)})
        print(name, 'CSA%d' % level, im.size, 'skin %.1fcm' % (len(skin) * STEP_CM))
    js = ('/* 実画像データ: DeepACSA (Ritsche P., Mendeley Data V1, 2022, doi:10.17632/cjztczmd4w.1), CC BY 4.0.\n'
          '   画面の文字・目盛りを消し、画像のある範囲で切り抜いたもの。tools/prepare_real.py で作成。 */\n'
          'window.REAL=%s;\n' % json.dumps({'step': STEP_CM, 'images': data}, separators=(',', ':')))
    with open(os.path.join(out, 'real_data.js'), 'w', encoding='utf-8') as f:
        f.write(js)
    print('real_data.js', round(len(js) / 1024), 'KB')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
