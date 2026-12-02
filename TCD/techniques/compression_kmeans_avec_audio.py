import io
import os
import time
import wave
import zlib
import math
import struct
import tempfile
import subprocess

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from skimage.metrics import structural_similarity

# Dépendances supplémentaires (audio/vidéo) : pip install imageio imageio-ffmpeg
# Optionnel pour les images HEIC/HEIF : pip install pillow-heif
# Pour charger des fichiers > 200 Mo, créez .streamlit/config.toml :
#   [server]
#   maxUploadSize = 2000
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

Image.MAX_IMAGE_PIXELS = None  # pas de limite de résolution : on compresse l'image telle quelle

EXT_IMAGE = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp", "gif", "ico", "ppm", "pgm",
             "pbm", "tga", "jp2", "dds", "heic", "heif", "avif"]
EXT_AUDIO = ["wav", "mp3", "ogg", "oga", "opus", "flac", "m4a", "aac", "wma", "aiff", "aif",
             "amr", "ac3", "mka", "webm", "mp4"]
EXT_VIDEO = ["mp4", "ts", "m2ts", "mts", "mkv", "avi", "mov", "webm", "flv", "wmv", "mpg",
             "mpeg", "m4v", "3gp", "ogv", "gif", "vob", "mxf"]
VIDEO_LISIBLE_NAVIGATEUR = {".mp4", ".webm", ".ogv", ".m4v", ".mov"}

MAX_ENTRAINEMENT = 50_000  # nombre de vecteurs utilisés pour apprendre les centroïdes

# ---------------------------------------------------------------
# Configuration et thème
# ---------------------------------------------------------------
st.set_page_config(page_title="Compression K-means", page_icon="🌿", layout="wide")

VERT_FONCE = "#1B5E20"
VERT = "#2E7D32"
VERT_CLAIR = "#66BB6A"
VERT_PALE = "#E8F5E9"

st.markdown(f"""
<style>
.stApp {{ background: linear-gradient(180deg, #FFFFFF 0%, {VERT_PALE} 100%); }}
h1, h2, h3 {{ color: {VERT_FONCE}; }}
div[data-testid="stMetric"] {{
    background: white; border-left: 5px solid {VERT};
    padding: 14px 18px; border-radius: 12px;
    box-shadow: 0 2px 8px rgba(27,94,32,0.10);
}}
div[data-testid="stMetricValue"] {{ color: {VERT_FONCE}; }}
.stButton > button, .stDownloadButton > button {{
    background-color: {VERT}; color: white; border: none;
    border-radius: 8px; padding: 0.5rem 1.2rem; font-weight: 600;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    background-color: {VERT_FONCE}; color: white;
}}
button[data-baseweb="tab"] {{ font-weight: 600; }}
section[data-testid="stSidebar"] {{ background-color: {VERT_FONCE}; }}
section[data-testid="stSidebar"] * {{ color: white !important; }}
.carte {{
    background: white; padding: 1rem 1.2rem; border-radius: 12px;
    box-shadow: 0 2px 8px rgba(27,94,32,0.08); margin-bottom: 1rem;
}}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------
# Cœur K-means (commun à l'image, l'audio et la vidéo)
# ---------------------------------------------------------------
def assigner(X, C, bloc=None):
    """Affecte chaque vecteur au centroïde le plus proche.
    Calcul par blocs (mémoire bornée) ; le terme ||x||² est omis car constant pour l'argmin."""
    C = np.asarray(C, dtype=np.float32)
    if bloc is None:
        bloc = max(10_000, 16_000_000 // len(C))
    c2 = (C ** 2).sum(1)[None, :]
    labels = np.empty(len(X), dtype=np.int32)
    for i in range(0, len(X), bloc):
        x = X[i:i + bloc].astype(np.float32)
        labels[i:i + bloc] = (c2 - 2 * (x @ C.T)).argmin(axis=1)
    return labels


def init_kmeanspp(X, k, rng):
    """Initialisation K-means++ : meilleurs centroïdes de départ, convergence plus rapide."""
    n = len(X)
    C = np.empty((k, X.shape[1]), dtype=np.float32)
    C[0] = X[rng.integers(n)]
    d2 = ((X - C[0]) ** 2).sum(1).astype(np.float64)
    for j in range(1, k):
        total = d2.sum()
        i = rng.choice(n, p=d2 / total) if total > 0 else rng.integers(n)
        C[j] = X[i]
        d2 = np.minimum(d2, ((X - C[j]) ** 2).sum(1))
    return C


def kmeans(X, k, max_iter=50, seed=0, tol=1e-3):
    """K-means vectorisé (mise à jour des centroïdes par bincount). Retourne les centroïdes float32."""
    rng = np.random.default_rng(seed)
    X = X.astype(np.float32)
    k = min(k, len(X))
    d = X.shape[1]
    C = init_kmeanspp(X, k, rng)
    for _ in range(max_iter):
        labels = assigner(X, C)
        comptes = np.bincount(labels, minlength=k)
        sommes = np.stack([np.bincount(labels, weights=X[:, c], minlength=k) for c in range(d)], axis=1)
        nouveaux = C.copy()
        pleins = comptes > 0
        nouveaux[pleins] = (sommes[pleins] / comptes[pleins, None]).astype(np.float32)
        if np.allclose(nouveaux, C, atol=tol):
            C = nouveaux
            break
        C = nouveaux
    return C


def entrainer(X, k, max_train=MAX_ENTRAINEMENT, seed=0):
    """Apprend les k centroïdes sur un échantillon de X (X peut être énorme)."""
    if len(X) > max_train:
        rng = np.random.default_rng(seed)
        X = X[rng.choice(len(X), max_train, replace=False)]
    return kmeans(X, k)


# ---------------------------------------------------------------
# Sérialisation .bin : centroïdes et matrice M finale (étiquettes)
# ---------------------------------------------------------------
def bits_par_etiquette(k):
    return max(1, math.ceil(math.log2(k)))


def serialiser_centroides(C):
    """Format : 'KMC1' | k (uint16) | d (uint16) | code dtype (1 octet) | données brutes."""
    k, d = C.shape
    return b"KMC1" + struct.pack("<HH", k, d) + C.dtype.char.encode() + C.tobytes()


def entete_M(shape, k, bits):
    """Format : 'KMM1' | ndim (uint8) | shape (uint32 × ndim) | k (uint16) | bits (uint8)."""
    return (b"KMM1" + struct.pack("<B", len(shape)) + struct.pack(f"<{len(shape)}I", *shape)
            + struct.pack("<HB", k, bits))


def empaqueter(labels, bits, bloc=1_000_000):
    """Empaquète les étiquettes sur `bits` bits chacune (par blocs, bloc multiple de 8)."""
    decalages = np.arange(bits, dtype=np.int32)[::-1]
    morceaux = []
    for i in range(0, len(labels), bloc):
        l = labels[i:i + bloc].astype(np.int32)
        flux = ((l[:, None] >> decalages) & 1).astype(np.uint8).ravel()
        morceaux.append(np.packbits(flux).tobytes())
    return b"".join(morceaux)


def serialiser_M(labels, shape, k):
    return entete_M(shape, k, bits_par_etiquette(k)) + empaqueter(labels, bits_par_etiquette(k))


def taille_zlib(morceaux):
    """Taille après zlib, calculée en flux (sans garder les données compressées en mémoire)."""
    z = zlib.compressobj(6)
    n = 0
    for m in morceaux:
        n += len(z.compress(m))
    return n + len(z.flush())


def construire_resultat(C_stockes, morceaux_M, n_etiquettes, octets_bruts, octets_fichier):
    k, d = C_stockes.shape
    bits = bits_par_etiquette(k)
    bin_C = serialiser_centroides(C_stockes)
    bin_M = b"".join(morceaux_M)
    # Fichier unique KMB1 = longueur(centroïdes) + longueur(M finale) + contenus.
    # M contient les indices réellement réaffectés aux centroïdes définitifs.
    bin_complet = b"KMB1" + struct.pack("<QQ", len(bin_C), len(bin_M)) + bin_C + bin_M
    return {
        "k": k,
        "bin_C": bin_C,
        "bin_M": bin_M,
        "bin_complet": bin_complet,
        "taille_fichier": octets_fichier,   # taille du fichier chargé
        "taille_brute": octets_bruts,       # taille des données décodées (RGB / PCM 16 bits)
        "taille_estimee": k * d * C_stockes.itemsize + math.ceil(n_etiquettes * bits / 8),
        "taille_reelle": taille_zlib([bin_complet]),
    }


# ---------------------------------------------------------------
# Métriques (calculées par blocs : mémoire bornée quelle que soit la taille)
# ---------------------------------------------------------------
def sommes_erreurs(a, b, bloc=2_000_000):
    a = a.reshape(-1)
    b = b.reshape(-1)
    s = np.zeros(3)
    for i in range(0, a.size, bloc):
        x = a[i:i + bloc].astype(np.float64)
        diff = x - b[i:i + bloc].astype(np.float64)
        s += (np.abs(diff).sum(), (diff * diff).sum(), (x * x).sum())
    return s, a.size


def finaliser_metriques(s, n, crete):
    mse = s[1] / n
    return {
        "MAE": s[0] / n,
        "MSE": mse,
        "PSNR": float("inf") if mse == 0 else 10 * math.log10(crete ** 2 / mse),
        "SNR": float("inf") if s[1] == 0 else 10 * math.log10(s[2] / s[1]),
    }


def metriques_signal(a, b, crete):
    s, n = sommes_erreurs(a, b)
    return finaliser_metriques(s, n, crete)


def ssim_image(a, b, bande=512, win=7):
    """SSIM exact calculé par bandes de lignes (avec recouvrement) pour les grandes images."""
    h, w = a.shape[:2]
    if min(h, w) < win:
        petit = min(h, w) if min(h, w) % 2 == 1 else min(h, w) - 1
        if petit < 3:
            return float(np.array_equal(a, b))
        return structural_similarity(a, b, channel_axis=2, data_range=255, win_size=petit)
    pad = (win - 1) // 2
    total, n = 0.0, 0
    for r0 in range(pad, h - pad, bande):
        r1 = min(r0 + bande, h - pad)
        d0, d1 = r0 - pad, r1 + pad
        _, carte = structural_similarity(a[d0:d1], b[d0:d1], channel_axis=2, data_range=255, full=True)
        interieur = carte[pad:pad + (r1 - r0), pad:carte.shape[1] - pad]
        total += interieur.sum()
        n += interieur.size
    return total / n


def calculer_metriques(original, compresse):
    m = metriques_signal(original, compresse, 255)
    m["SSIM"] = ssim_image(original, compresse)
    return m


def formater_taille(octets):
    for unite in ["o", "Ko", "Mo"]:
        if octets < 1024:
            return f"{octets:.2f} {unite}"
        octets /= 1024
    return f"{octets:.2f} Go"


# ---------------------------------------------------------------
# IMAGE
# ---------------------------------------------------------------
def charger_image(contenu):
    """Charge l'image à sa résolution d'origine (TIFF, PNG, JPG, WebP...)."""
    img = Image.open(io.BytesIO(contenu))
    if img.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        arr = np.array(img).astype(np.float64)
        mini, maxi = arr.min(), arr.max()
        arr = (arr - mini) / (maxi - mini) * 255 if maxi > mini else np.zeros_like(arr)
        img = Image.fromarray(arr.astype(np.uint8))
    elif img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        fond = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(fond, rgba)
    return np.array(img.convert("RGB"))


def apercu(arr, max_px=1600):
    """Version réduite pour l'AFFICHAGE uniquement (la compression, elle, utilise l'image complète)."""
    h, w = arr.shape[:2]
    if max(h, w) <= max_px:
        return arr, False
    img = Image.fromarray(arr)
    img.thumbnail((max_px, max_px))
    return np.array(img), True


def compresser(image_rgb, k, octets_fichier=0):
    """Compresse une image RGB avec K-means (résolution complète)."""
    h, w, _ = image_rgb.shape
    X = image_rgb.reshape(-1, 3)

    debut = time.perf_counter()
    C = entrainer(X, k)
    palette = np.clip(np.round(C), 0, 255).astype(np.uint8)
    labels = assigner(X, palette)  # affectation sur la palette réellement stockée
    morceaux = [serialiser_M(labels, (h, w), len(palette))]
    t_comp = time.perf_counter() - debut

    debut = time.perf_counter()
    rec = palette[labels].reshape(h, w, 3)
    t_dec = time.perf_counter() - debut

    res = construire_resultat(palette, morceaux, h * w, h * w * 3, octets_fichier)
    res.update({"image": rec, "palette": palette, "dimensions": (w, h),
                "temps_compression": t_comp, "temps_decompression": t_dec})
    return res


# ---------------------------------------------------------------
# AUDIO
# ---------------------------------------------------------------
def lire_wav(contenu):
    with wave.open(io.BytesIO(contenu)) as wf:
        canaux, largeur, freq = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
        brut = wf.readframes(wf.getnframes())
    if largeur == 2:
        data = np.frombuffer(brut, dtype="<i2").astype(np.int16)
    elif largeur == 1:
        data = (np.frombuffer(brut, dtype=np.uint8).astype(np.int16) - 128) << 8
    else:
        raise ValueError("WAV 8 ou 16 bits attendu (autres formats : décodage ffmpeg).")
    return data, canaux, freq


def convertir_en_wav_ffmpeg(contenu, suffixe):
    """Décode n'importe quel format audio (mp3, ogg, flac, m4a...) en WAV PCM 16 bits via ffmpeg."""
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.NamedTemporaryFile(suffix=suffixe, delete=False) as f:
        f.write(contenu)
        entree = f.name
    sortie = entree + ".wav"
    try:
        r = subprocess.run([ffmpeg, "-y", "-i", entree, "-vn", "-acodec", "pcm_s16le", sortie],
                           capture_output=True)
        if r.returncode != 0 or not os.path.exists(sortie):
            raise ValueError("ffmpeg n'a pas pu décoder ce fichier audio.")
        with open(sortie, "rb") as f:
            return f.read()
    finally:
        for chemin in (entree, sortie):
            if os.path.exists(chemin):
                os.remove(chemin)


def lire_audio(contenu, nom):
    """Durée complète. WAV 8/16 bits lu directement, sinon décodage ffmpeg."""
    try:
        return lire_wav(contenu)
    except (ValueError, wave.Error, EOFError):
        return lire_wav(convertir_en_wav_ffmpeg(contenu, os.path.splitext(nom)[1] or ".bin"))


def ecrire_wav(data, canaux, freq):
    tampon = io.BytesIO()
    with wave.open(tampon, "wb") as wf:
        wf.setnchannels(canaux)
        wf.setsampwidth(2)
        wf.setframerate(freq)
        wf.writeframes(data.astype("<i2").tobytes())
    return tampon.getvalue()


def compresser_audio(data, canaux, freq, k, d, octets_fichier=0):
    """Quantification vectorielle : blocs de d échantillons consécutifs (entrelacés si stéréo)."""
    n = len(data)
    pad = (-n) % d
    x = (np.pad(data, (0, pad)) if pad else data).reshape(-1, d)

    debut = time.perf_counter()
    C = entrainer(x, k)
    centroides = np.clip(np.round(C), -32768, 32767).astype(np.int16)
    labels = assigner(x, centroides)
    morceaux = [serialiser_M(labels, (len(labels),), len(centroides))]
    t_comp = time.perf_counter() - debut

    debut = time.perf_counter()
    rec = centroides[labels].reshape(-1)[:n]
    t_dec = time.perf_counter() - debut

    res = construire_resultat(centroides, morceaux, len(labels), n * 2, octets_fichier)
    n_aff = min(2000, n)
    res.update({
        "wav_original": ecrire_wav(data, canaux, freq),
        "wav_compresse": ecrire_wav(rec, canaux, freq),
        "courbe_original": data[:n_aff].copy(), "courbe_compresse": rec[:n_aff].copy(),
        "canaux": canaux, "freq": freq, "d": d, "duree": n / (freq * canaux),
        "temps_compression": t_comp, "temps_decompression": t_dec,
        "metriques": metriques_signal(data, rec, 32767),
    })
    return res


# ---------------------------------------------------------------
# VIDÉO (traitement en flux : une image à la fois, mémoire constante)
# ---------------------------------------------------------------
def compresser_video(contenu, suffixe, k, suivi=None):
    """Résolution, cadence et durée d'origine.
    Passe 1 : échantillonne des pixels de chaque image puis apprend la palette.
    Passe 2 : affecte chaque image, écrit M finale et la vidéo reconstruite, cumule les métriques."""
    import imageio.v2 as imageio

    def maj(frac, msg):
        if suivi:
            suivi(frac, msg)

    # Extension neutre : imageio refuse certaines extensions (.ts...) alors que ffmpeg
    # reconnaît le format d'après le contenu du fichier.
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(contenu)
        chemin_src = f.name
    chemin_mp4 = chemin_src + ".out.mp4"          # vidéo reconstruite par K-means, sans audio
    chemin_final = chemin_src + ".final.mp4"      # vidéo reconstruite + piste audio originale
    try:
        # ---------- Passe 1 : échantillonnage ----------
        rng = np.random.default_rng(0)
        lecteur = imageio.get_reader(chemin_src, format="FFMPEG")
        meta = lecteur.get_meta_data()
        fps = meta.get("fps") or 24
        estime = int(meta["duration"] * fps) if meta.get("duration") else None
        echantillons, t_comp, T, h, w = [], 0.0, 0, None, None
        for fr in lecteur:
            fr = np.asarray(fr)[:, :, :3]
            if h is None:
                h, w = fr.shape[0] // 2 * 2, fr.shape[1] // 2 * 2  # dimensions paires (H.264)
            t0 = time.perf_counter()
            n_px = min(2048, h * w)
            echantillons.append(fr[rng.integers(0, h, n_px), rng.integers(0, w, n_px)])
            t_comp += time.perf_counter() - t0
            T += 1
            if T % 10 == 0:
                maj(min(0.3, 0.3 * T / estime) if estime else 0.0, f"Analyse : {T} images lues")
        lecteur.close()
        if T == 0:
            raise ValueError("Aucune image lisible dans ce fichier.")

        maj(0.3, "Apprentissage des centroïdes...")
        t0 = time.perf_counter()
        C = entrainer(np.concatenate(echantillons), k)
        palette = np.clip(np.round(C), 0, 255).astype(np.uint8)
        t_comp += time.perf_counter() - t0
        bits = bits_par_etiquette(len(palette))

        # ---------- Passe 2 : compression image par image ----------
        indices_ssim = set(np.linspace(0, T - 1, min(5, T)).astype(int).tolist())
        lecteur = imageio.get_reader(chemin_src, format="FFMPEG")
        ecrivain = imageio.get_writer(chemin_mp4, format="FFMPEG", fps=fps, codec="libx264",
                                      macro_block_size=1, ffmpeg_params=["-preset", "veryfast"])
        morceaux_images, sommes, n_tot, ssims, t_dec = [], np.zeros(3), 0, [], 0.0
        for i, fr in enumerate(lecteur):
            if i >= T:
                break
            fr = np.ascontiguousarray(np.asarray(fr)[:h, :w, :3])
            t0 = time.perf_counter()
            labels = assigner(fr.reshape(-1, 3), palette)
            morceaux_images.append(empaqueter(labels, bits))
            t_comp += time.perf_counter() - t0

            t0 = time.perf_counter()
            rec = palette[labels].reshape(h, w, 3)
            t_dec += time.perf_counter() - t0

            ecrivain.append_data(rec)
            s, n = sommes_erreurs(fr, rec)
            sommes += s
            n_tot += n
            if i in indices_ssim:
                ssims.append(ssim_image(fr, rec))
            if i % 5 == 0:
                maj(0.3 + 0.7 * (i + 1) / T, f"Compression : image {i + 1}/{T}")
        lecteur.close()
        ecrivain.close()

        # ---------- Ajout de la piste audio originale ----------
        # K-means ne traite que les images. On réassemble donc la vidéo
        # reconstruite avec l'audio du fichier source, s'il en possède un.
        # L'audio est encodé en AAC pour assurer la compatibilité MP4.
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        commande_ffmpeg = [
            ffmpeg, "-y",
            "-i", chemin_mp4,       # vidéo reconstruite par K-means
            "-i", chemin_src,       # fichier source : vidéo + audio éventuel
            "-map", "0:v:0",
            "-map", "1:a:0?",       # garde la piste audio si elle existe
            "-c:v", "copy",         # aucune nouvelle perte sur la vidéo K-means
            "-c:a", "aac",           # encodage audio compatible MP4
            "-b:a", "192k",
            "-af", "aresample=async=1:first_pts=0",
            "-map_metadata", "1",
            "-movflags", "+faststart",
            chemin_final,
        ]
        fusion = subprocess.run(commande_ffmpeg, capture_output=True, text=True)
        if fusion.returncode != 0 or not os.path.exists(chemin_final) or os.path.getsize(chemin_final) == 0:
            detail = (fusion.stderr or fusion.stdout or "Erreur FFmpeg inconnue")[-3000:]
            raise RuntimeError(f"Fusion audio/vidéo impossible. Détail FFmpeg :\n{detail}")

        # Vérifie que la piste audio est réellement présente dans le MP4 final.
        verification = subprocess.run([ffmpeg, "-i", chemin_final], capture_output=True, text=True)
        infos_finales = verification.stderr + verification.stdout
        source_infos = subprocess.run([ffmpeg, "-i", chemin_src], capture_output=True, text=True)
        source_a_audio = "Audio:" in (source_infos.stderr + source_infos.stdout)
        sortie_a_audio = "Audio:" in infos_finales
        if source_a_audio and not sortie_a_audio:
            raise RuntimeError("La vidéo source contient une piste audio, mais FFmpeg ne l'a pas intégrée au MP4 final.")

        T_reel = len(morceaux_images)
        morceaux_M = [entete_M((T_reel, h, w), len(palette), bits)] + morceaux_images
        res = construire_resultat(palette, morceaux_M, T_reel * h * w, T_reel * h * w * 3, len(contenu))
        m = finaliser_metriques(sommes, n_tot, 255)
        m["SSIM"] = float(np.mean(ssims))
        # Le MP4 présenté/téléchargé contient maintenant la vidéo K-means
        # et, si elle existe, la piste audio originale.
        with open(chemin_final, "rb") as f:
            mp4 = f.read()
        res.update({
            "palette": palette, "fps": fps, "dim": (T_reel, h, w),
            "mp4_compresse": mp4,
            "video_originale": contenu if suffixe.lower() in VIDEO_LISIBLE_NAVIGATEUR else None,
            "temps_compression": t_comp, "temps_decompression": t_dec, "metriques": m,
        })
        return res
    finally:
        for chemin in (chemin_src, chemin_mp4, chemin_final):
            if os.path.exists(chemin):
                os.remove(chemin)


# ---------------------------------------------------------------
# Affichage commun : tailles, temps, palette, téléchargements .bin
# ---------------------------------------------------------------
def afficher_tailles(res, cle):
    st.subheader("Tailles")
    bin_total = len(res["bin_complet"])
    a, b, c = st.columns(3)
    a.metric("Taille originale (fichier)", formater_taille(res["taille_fichier"]))
    b.metric("Taille compressée (.bin unique)", formater_taille(bin_total))
    c.metric("Taux de compression", f"{res['taille_fichier'] / bin_total:.2f} x")
    if res["taille_fichier"] < bin_total:
        st.caption("Le fichier source est déjà compressé ; comparez aussi avec les données décodées.")

    d1, d2, d3 = st.columns(3)
    d1.metric("Données brutes décodées", formater_taille(res["taille_brute"]))
    d2.metric("Centroïdes + M finale", formater_taille(bin_total))
    d3.metric("Taux vs données brutes", f"{res['taille_brute'] / bin_total:.2f} x")

    e1, e2 = st.columns(2)
    e1.metric("Taille estimée (théorique)", formater_taille(res["taille_estimee"]))
    e2.metric("Taille du .bin après zlib (indicative)", formater_taille(res["taille_reelle"]))

    c5, c6 = st.columns(2)
    c5.metric("Temps de compression", f"{res['temps_compression'] * 1000:.1f} ms")
    c6.metric("Temps de décompression", f"{res['temps_decompression'] * 1000:.1f} ms")

    st.download_button("⬇️ Télécharger le fichier complet (.bin)", res["bin_complet"],
                       file_name=f"kmeans_{cle}.bin", mime="application/octet-stream",
                       key=f"dl_bin_{cle}")


def afficher_palette(palette):
    st.subheader("Palette des couleurs dominantes")
    bandes = "".join(
        f'<div style="flex:1;background:rgb({r},{g},{b});height:60px;"></div>'
        for r, g, b in palette
    )
    st.markdown(
        f'<div style="display:flex;border-radius:10px;overflow:hidden;">{bandes}</div>',
        unsafe_allow_html=True,
    )


def afficher_metriques(m, avec_ssim):
    st.subheader("Métriques de qualité")
    cols = st.columns(5 if avec_ssim else 4)
    cols[0].metric("MAE", f"{m['MAE']:.2f}")
    cols[1].metric("MSE", f"{m['MSE']:.2f}")
    cols[2].metric("PSNR (dB)", f"{m['PSNR']:.2f}")
    cols[3].metric("SNR (dB)", f"{m['SNR']:.2f}")
    if avec_ssim:
        cols[4].metric("SSIM", f"{m['SSIM']:.4f}")


# ---------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------
st.sidebar.title("🌿 Compression K-means")
page = st.sidebar.radio(
    "Navigation",
    ["🏠 Accueil", "🗜️ Compression", "📊 Comparaison des k", "ℹ️ Métriques"],
)
st.sidebar.markdown("---")
st.sidebar.caption("Images, audios et vidéos compressés par quantification K-means, "
                   "à leur taille d'origine.")

# ---------------------------------------------------------------
# Pages
# ---------------------------------------------------------------
if page == "🏠 Accueil":
    st.title("Compression multimédia par K-means")
    st.write(
        "Cette application réduit la quantité d'information d'une **image**, d'un **audio** ou "
        "d'une **vidéo** grâce à l'algorithme **K-means**. Le seul paramètre est le nombre de "
        "centroïdes **k** : le fichier est compressé tel quel (résolution, durée et cadence d'origine). "
        "On ne stocke que les centroïdes et la matrice M finale (l'indice du centroïde de chaque élément)."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Algorithme", "K-means (k-means++)")
    c2.metric("Médias", "Image · Audio · Vidéo")
    c3.metric("Export", ".bin")
    st.markdown(
        '<div class="carte"><b>Comment commencer ?</b><br>'
        "1. Ouvrez la page <b>Compression</b>.<br>"
        "2. Choisissez l'onglet du média (image, audio ou vidéo) et chargez un fichier.<br>"
        "3. Réglez k, lancez la compression, comparez la taille originale et la taille du .bin, "
        "puis téléchargez le fichier unique <b>kmeans.bin</b> contenant les centroïdes et M finale.</div>",
        unsafe_allow_html=True,
    )

elif page == "🗜️ Compression":
    st.title("Compression")
    tab_img, tab_aud, tab_vid = st.tabs(["🖼️ Image", "🎵 Audio", "🎬 Vidéo"])

    # ----------------------------- IMAGE -----------------------------
    with tab_img:
        fichier = st.file_uploader("Charger une image (PNG, JPG, TIFF, WebP, GIF, BMP...)",
                                   type=EXT_IMAGE, key="up_img")
        k = st.slider("Nombre de couleurs k", 2, 64, 8, key="k_img")

        if fichier is None:
            st.info("Chargez une image pour commencer.")
        elif st.button("Lancer la compression", key="go_img"):
            try:
                contenu = fichier.getvalue()
                original = charger_image(contenu)
                with st.spinner("Compression en cours..."):
                    res = compresser(original, k, len(contenu))
                    rec = res.pop("image")
                    res["metriques"] = calculer_metriques(original, rec)
                    res["apercu_original"], reduit = apercu(original)
                    res["apercu_compresse"], _ = apercu(rec)
                    res["apercu_reduit"] = reduit
                st.session_state["res_image"] = res
            except Exception as e:
                st.error(f"Image illisible : {e}")

        res = st.session_state.get("res_image")
        if res is not None:
            w, h = res["dimensions"]
            st.caption(f"Image compressée à sa résolution d'origine : {w} × {h} px ({w * h / 1e6:.2f} Mpx)")
            st.subheader("Images")
            i1, i2 = st.columns(2)
            i1.image(res["apercu_original"], caption="Données originales", width="stretch")
            i2.image(res["apercu_compresse"], caption=f"Données compressées (k = {res['k']})", width="stretch")
            if res["apercu_reduit"]:
                st.caption("Aperçu réduit pour l'affichage uniquement : la compression et les "
                           "métriques portent sur l'image complète.")
            afficher_tailles(res, "image")
            afficher_metriques(res["metriques"], avec_ssim=True)
            afficher_palette(res["palette"])

    # ----------------------------- AUDIO -----------------------------
    with tab_aud:
        fichier = st.file_uploader("Charger un audio (WAV, MP3, OGG, FLAC, M4A...)",
                                   type=EXT_AUDIO, key="up_aud")
        a1, a2 = st.columns(2)
        k = a1.slider("Nombre de centroïdes k", 2, 256, 32, key="k_aud")
        d = a2.select_slider("Taille de bloc (échantillons par vecteur)", [1, 2, 4, 8], value=2, key="d_aud")

        if fichier is None:
            st.info("Chargez un fichier audio pour commencer.")
        elif st.button("Lancer la compression", key="go_aud"):
            try:
                contenu = fichier.getvalue()
                with st.spinner("Décodage et compression en cours..."):
                    data, canaux, freq = lire_audio(contenu, fichier.name)
                    st.session_state["res_audio"] = compresser_audio(data, canaux, freq, k, d, len(contenu))
            except ImportError:
                st.error("Installez les dépendances : `pip install imageio imageio-ffmpeg`")
            except Exception as e:
                st.error(f"Lecture impossible : {e}")

        res = st.session_state.get("res_audio")
        if res is not None:
            st.caption(f"Audio compressé en entier : {res['duree']:.1f} s, {res['freq']} Hz, "
                       f"{res['canaux']} canal(aux)")
            st.subheader("Écoute")
            e1, e2 = st.columns(2)
            e1.caption("Données originales (décodées)")
            e1.audio(res["wav_original"], format="audio/wav")
            e2.caption(f"Données compressées (k = {res['k']}, blocs de {res['d']})")
            e2.audio(res["wav_compresse"], format="audio/wav")
            st.line_chart(
                pd.DataFrame({"Original": res["courbe_original"], "Compressé": res["courbe_compresse"]}),
                color=[VERT_CLAIR, VERT_FONCE],
            )
            st.caption("Courbe : 2000 premiers échantillons.")
            afficher_tailles(res, "audio")
            afficher_metriques(res["metriques"], avec_ssim=False)

    # ----------------------------- VIDÉO -----------------------------
    with tab_vid:
        fichier = st.file_uploader("Charger une vidéo (MP4, TS, MKV, AVI, MOV, WebM...)",
                                   type=EXT_VIDEO, key="up_vid")
        k = st.slider("Nombre de couleurs k", 2, 64, 16, key="k_vid")

        if fichier is None:
            st.info("Chargez une vidéo pour commencer.")
        elif st.button("Lancer la compression", key="go_vid"):
            barre = st.progress(0.0, text="Démarrage...")
            try:
                suffixe = os.path.splitext(fichier.name)[1] or ".mp4"
                res = compresser_video(fichier.getvalue(), suffixe, k,
                                       suivi=lambda f, msg: barre.progress(min(max(f, 0.0), 1.0), text=msg))
                st.session_state["res_video"] = res
                barre.empty()
            except ImportError:
                barre.empty()
                st.error("Installez les dépendances vidéo : `pip install imageio imageio-ffmpeg`")
            except Exception as e:
                barre.empty()
                st.error(f"Traitement vidéo impossible : {e}")

        res = st.session_state.get("res_video")
        if res is not None:
            t, h, w = res["dim"]
            st.caption(f"Vidéo compressée en entier : {t} images de {w} × {h} px à {res['fps']:.2f} i/s "
                       f"({t / res['fps']:.1f} s). Dimensions arrondies au pair si nécessaire.")
            st.subheader("Vidéos")
            w1, w2 = st.columns(2)
            w1.caption("Données originales")
            if res["video_originale"] is not None:
                w1.video(res["video_originale"])
            else:
                w1.info("Aperçu indisponible : ce format n'est pas lisible par le navigateur.")
            w2.caption(f"Données compressées (k = {res['k']})")
            w2.video(res["mp4_compresse"])

            afficher_tailles(res, "video")
            st.metric("MP4 reconstruit (vidéo de visualisation, ré-encodée H.264)",
                      formater_taille(len(res["mp4_compresse"])))
            afficher_metriques(res["metriques"], avec_ssim=True)
            st.caption("MAE, MSE, PSNR et SNR portent sur toutes les images ; le SSIM sur 5 images réparties.")
            afficher_palette(res["palette"])

elif page == "📊 Comparaison des k":
    st.title("Comparaison des valeurs de k")
    st.write("Cette page montre comment la qualité et la taille évoluent selon le nombre de couleurs "
             "(image à sa résolution d'origine).")
    fichier = st.file_uploader("Charger une image", type=EXT_IMAGE, key="comp")
    c1, c2 = st.columns(2)
    kmax = c1.slider("Valeur maximale de k", 4, 64, 32, step=4)
    pas = c2.select_slider("Pas entre deux valeurs de k", [1, 2, 4, 8], value=2)

    if fichier is not None and st.button("Comparer"):
        try:
            contenu = fichier.getvalue()
            original = charger_image(contenu)
            lignes = []
            barre = st.progress(0.0)
            valeurs_k = list(range(2, kmax + 1, pas))
            for i, kk in enumerate(valeurs_k):
                r = compresser(original, kk, len(contenu))
                m = calculer_metriques(original, r["image"])
                lignes.append({
                    "k": kk,
                    "PSNR (dB)": m["PSNR"],
                    "SSIM": m["SSIM"],
                    "MSE": m["MSE"],
                    "Taille .bin (o)": len(r["bin_complet"]),
                    "Taille réelle (o)": r["taille_reelle"],
                    "Temps compression (ms)": r["temps_compression"] * 1000,
                })
                barre.progress((i + 1) / len(valeurs_k))
            df = pd.DataFrame(lignes).set_index("k")
            st.subheader("Qualité en fonction de k")
            st.line_chart(df[["PSNR (dB)", "SSIM"]], color=[VERT, VERT_CLAIR])
            st.subheader("Taille et temps en fonction de k")
            st.line_chart(df[["Taille .bin (o)", "Taille réelle (o)"]], color=[VERT_FONCE, VERT_CLAIR])
            st.dataframe(df.style.format(precision=4), width="stretch")
        except Exception as e:
            st.error(f"Image illisible : {e}")

elif page == "ℹ️ Métriques":
    st.title("Explication des métriques")
    st.markdown("""
| Métrique | Signification | Interprétation |
|---|---|---|
| **MAE** | Erreur absolue moyenne | Plus petit = meilleur |
| **MSE** | Erreur quadratique moyenne | Plus petit = meilleur |
| **PSNR** | Rapport signal/bruit de crête, en dB | Plus grand = meilleur (30 dB et plus est généralement bon) |
| **SNR** | Rapport signal/bruit, en dB | Plus grand = meilleur |
| **SSIM** | Similarité structurelle (image et vidéo) | Entre 0 et 1, proche de 1 = meilleur |
""")
    st.markdown(
        '<div class="carte"><b>Tailles</b><br>'
        "• <b>Taille originale (fichier)</b> : octets du fichier chargé, tel quel.<br>"
        "• <b>Taille compressée (.bin)</b> : centroïdes + M finale dans un seul fichier .bin.<br>"
        "• <b>Données brutes décodées</b> : image/vidéo H × L × 3 octets par image, audio 2 octets par échantillon.<br>"
        "• <b>Taille estimée</b> : centroïdes (k × d valeurs) + étiquettes sur ⌈log₂ k⌉ bits par élément.<br>"
        "• <b>Taille après zlib</b> : estimation de la taille du .bin si on lui applique zlib (le téléchargement reste le .bin brut).</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="carte"><b>Fichier .bin unique</b><br>'
        "• En-tête <code>KMB1</code> : tailles des deux blocs internes.<br>"
        "• Bloc centroïdes <code>KMC1</code> : k, dimension, type et centroïdes finaux.<br>"
        "• Bloc M <code>KMM1</code> : dimensions, k, nombre de bits et indices finaux des clusters, "
        "réaffectés après quantification des centroïdes stockés. Aucun M estimé/intermédiaire n'est enregistré.</div>",
        unsafe_allow_html=True,
    )
