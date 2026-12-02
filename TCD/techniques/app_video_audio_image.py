import gc
import io
import json
import os
import shutil
import struct
import tempfile
import time
import wave
import zlib
from contextlib import contextmanager

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from skimage.metrics import structural_similarity

try:
    import soundfile as sf  # MP3, FLAC, OGG, AIFF… (pip install soundfile)
except ImportError:  # repli : WAV uniquement
    sf = None

try:
    import imageio.v2 as iio  # + imageio-ffmpeg : lecture/écriture vidéo
    import imageio_ffmpeg  # noqa: F401
except ImportError:
    iio = None


st.set_page_config(
    page_title="Compression par quantification",
    page_icon="🗜️",
    layout="wide",
)

# --------------------------------------------------------------------------
# Constantes
# --------------------------------------------------------------------------
IMG_MAGIC = b"QIMG1"
AUD_MAGIC = b"QAUD1"
VID_MAGIC = b"QVID1"
MAX_IMAGES_VIDEO = 1800            # garde-fou (30 s à 60 i/s)
ROWS_PER_BLOCK = 128
SSIM_MAX_SIDE = 1000
AUDIO_CHUNK = 1_000_000
LECTURE_TRAMES = 262_144          # décodage par petits blocs
MAX_ECHANTILLONS = 60_000_000      # ~11 min en stéréo 44,1 kHz (limite mémoire)
AUDIO_PEAK = 32767.0  # crête d'un signal PCM 16 bits
ZOOM_FENETRE = 400

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 1rem; max-width: 1500px;}
[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,.28);
    border-radius: 10px;
    padding: .55rem .9rem;
}
[data-testid="stMetricValue"] {font-size: 1.3rem;}
[data-testid="stMetricLabel"] p {font-size: .85rem;}
[data-testid="stImage"] img {max-height: 50vh; object-fit: contain;}
[data-testid="stVideo"] video {max-height: 42vh;}
[data-testid="stTabs"] button[role="tab"] p {font-size: .98rem;}
h1 {font-size: 1.7rem !important; padding: 0 0 .1rem 0 !important;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Utilitaires d'affichage
# --------------------------------------------------------------------------
def fmt_octets(n):
    """Taille lisible, séparateur de milliers en espace."""
    texte = f"{int(n):,}".replace(",", " ")
    if n >= 1_048_576:
        return f"{texte} octets ({n / 1_048_576:.2f} Mo)"
    if n >= 1024:
        return f"{texte} octets ({n / 1024:.1f} Ko)"
    return f"{texte} octets"


def fmt_db(x):
    return "∞ dB" if np.isinf(x) else f"{x:.2f} dB"


# ==========================================================================
#  IMAGE — algorithme inchangé
# ==========================================================================
def quantifier_par_blocs(image, n):
    """
    Quantifie les valeurs RGB dans n intervalles égaux.
    V_k est le milieu de l'intervalle I_k.
    Traite l'image par blocs de lignes pour limiter la mémoire temporaire.
    """
    hauteur, largeur, canaux = image.shape
    minimum = int(image.min())
    maximum = int(image.max())

    if minimum == maximum:
        bornes = np.full(n + 1, minimum, dtype=np.float64)
        valeurs = np.full(n, minimum, dtype=np.float64)
    else:
        bornes = np.linspace(minimum, maximum, n + 1, dtype=np.float64)
        valeurs = (bornes[:-1] + bornes[1:]) / 2

    indices = np.empty((hauteur, largeur, canaux), dtype=np.uint8)
    reconstruite = np.empty_like(image)

    if minimum == maximum:
        indices.fill(0)
        reconstruite[:] = minimum
        return bornes, valeurs, indices, reconstruite

    delta = (maximum - minimum) / n

    for debut in range(0, hauteur, ROWS_PER_BLOCK):
        fin = min(debut + ROWS_PER_BLOCK, hauteur)
        bloc = image[debut:fin]

        bloc_indices = np.floor((bloc.astype(np.float32) - minimum) / delta)
        np.clip(bloc_indices, 0, n - 1, out=bloc_indices)
        bloc_indices = bloc_indices.astype(np.uint8)

        indices[debut:fin] = bloc_indices

        bloc_reconstruit = np.rint(valeurs[bloc_indices])
        np.clip(bloc_reconstruit, 0, 255, out=bloc_reconstruit)
        reconstruite[debut:fin] = bloc_reconstruit.astype(np.uint8)

    return bornes, valeurs, indices, reconstruite


def calculer_metriques_par_blocs(originale, reconstruite):
    """Calcule MAE, MSE, PSNR et SNR sans grande copie flottante de l'image."""
    hauteur = originale.shape[0]

    somme_abs = 0
    somme_carres_erreur = 0
    somme_carres_signal = 0
    nombre_valeurs = originale.size

    for debut in range(0, hauteur, ROWS_PER_BLOCK):
        fin = min(debut + ROWS_PER_BLOCK, hauteur)

        original_bloc = originale[debut:fin].astype(np.int16)
        recon_bloc = reconstruite[debut:fin].astype(np.int16)

        difference = original_bloc - recon_bloc

        somme_abs += np.abs(difference).sum(dtype=np.int64)
        somme_carres_erreur += (difference.astype(np.int32) ** 2).sum(
            dtype=np.int64
        )
        somme_carres_signal += (original_bloc.astype(np.int32) ** 2).sum(
            dtype=np.int64
        )

    mae = float(somme_abs / nombre_valeurs)
    mse = float(somme_carres_erreur / nombre_valeurs)
    puissance_signal = float(somme_carres_signal / nombre_valeurs)

    if mse == 0:
        psnr = float("inf")
        snr = float("inf")
    else:
        psnr = float(10 * np.log10((255.0**2) / mse))
        snr = (
            float(10 * np.log10(puissance_signal / mse))
            if puissance_signal > 0
            else float("-inf")
        )

    return mae, mse, psnr, snr


def calculer_ssim_reduit(originale, reconstruite):
    """SSIM sur des copies réduites pour limiter la mémoire."""
    hauteur, largeur = originale.shape[:2]
    facteur = min(1.0, SSIM_MAX_SIDE / max(hauteur, largeur))

    if facteur < 1.0:
        nouvelle_taille = (
            max(1, round(largeur * facteur)),
            max(1, round(hauteur * facteur)),
        )
        originale_reduite = np.asarray(
            Image.fromarray(originale).resize(
                nouvelle_taille, Image.Resampling.BILINEAR
            )
        )
        reconstruite_reduite = np.asarray(
            Image.fromarray(reconstruite).resize(
                nouvelle_taille, Image.Resampling.BILINEAR
            )
        )
    else:
        originale_reduite = originale
        reconstruite_reduite = reconstruite

    h, w = originale_reduite.shape[:2]
    fenetre = min(7, h, w)
    if fenetre % 2 == 0:
        fenetre -= 1
    if fenetre < 3:
        return None, facteur

    ssim = structural_similarity(
        originale_reduite,
        reconstruite_reduite,
        data_range=255,
        channel_axis=-1,
        win_size=fenetre,
    )
    return float(ssim), facteur


def creer_fichier_bin(indices, bornes, valeurs, n):
    """signature + longueur métadonnées + métadonnées JSON + indices zlib."""
    metadata = {
        "format": "quantification_image_rgb",
        "version": 1,
        "forme": list(indices.shape),
        "n": int(n),
        "bornes": [float(x) for x in bornes],
        "valeurs": [float(x) for x in valeurs],
        "methode": "intervalles égaux; V_k = milieu de I_k",
        "type_indices": "uint8",
    }
    metadata_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")

    compresseur = zlib.compressobj(level=1)
    morceaux = []
    for debut in range(0, indices.shape[0], ROWS_PER_BLOCK):
        bloc = indices[debut : debut + ROWS_PER_BLOCK]
        resultat = compresseur.compress(bloc.tobytes())
        if resultat:
            morceaux.append(resultat)
    morceaux.append(compresseur.flush())

    return (
        IMG_MAGIC
        + struct.pack(">I", len(metadata_bytes))
        + metadata_bytes
        + b"".join(morceaux)
    )


def reconstruire_depuis_bin(donnees_bin):
    """Décode le .bin et reconstruit l'image à partir des indices et des V_k."""
    if not donnees_bin.startswith(IMG_MAGIC):
        raise ValueError("Format .bin non reconnu.")

    position = len(IMG_MAGIC)
    longueur_metadata = struct.unpack(">I", donnees_bin[position : position + 4])[0]
    position += 4

    metadata_fin = position + longueur_metadata
    metadata = json.loads(donnees_bin[position:metadata_fin].decode("utf-8"))
    donnees_compressees = donnees_bin[metadata_fin:]

    hauteur, largeur, canaux = metadata["forme"]
    nombre_indices = hauteur * largeur * canaux

    indices_octets = zlib.decompress(donnees_compressees)
    indices = np.frombuffer(
        indices_octets, dtype=np.uint8, count=nombre_indices
    ).reshape((hauteur, largeur, canaux))

    valeurs = np.asarray(metadata["valeurs"], dtype=np.float64)
    reconstruite = np.empty((hauteur, largeur, canaux), dtype=np.uint8)

    for debut in range(0, hauteur, ROWS_PER_BLOCK):
        fin = min(debut + ROWS_PER_BLOCK, hauteur)
        bloc = np.rint(valeurs[indices[debut:fin]])
        np.clip(bloc, 0, 255, out=bloc)
        reconstruite[debut:fin] = bloc.astype(np.uint8)

    return metadata, indices, reconstruite


@st.cache_data(show_spinner=False, max_entries=3)
def charger_image(octets):
    return np.asarray(Image.open(io.BytesIO(octets)).convert("RGB"), dtype=np.uint8)


def traiter_image(originale, n, taille_fichier):
    debut = time.perf_counter()
    bornes, valeurs, indices, _ = quantifier_par_blocs(originale, n)
    donnees_bin = creer_fichier_bin(indices, bornes, valeurs, n)
    t_comp = time.perf_counter() - debut

    debut = time.perf_counter()
    metadata, indices_verif, reconstruite = reconstruire_depuis_bin(donnees_bin)
    t_decomp = time.perf_counter() - debut

    mae, mse, psnr, snr = calculer_metriques_par_blocs(originale, reconstruite)
    ssim, facteur_ssim = calculer_ssim_reduit(originale, reconstruite)

    return {
        "n": n,
        "originale": originale,
        "reconstruite": reconstruite,
        "indices": indices_verif,
        "bornes": bornes,
        "valeurs": valeurs,
        "bin": donnees_bin,
        "mae": mae,
        "mse": mse,
        "psnr": psnr,
        "snr": snr,
        "ssim": ssim,
        "facteur_ssim": facteur_ssim,
        "t_comp": t_comp,
        "t_decomp": t_decomp,
        "taille_fichier": taille_fichier,
    }


# ==========================================================================
#  AUDIO — même logique : n intervalles égaux, V_k = milieu de I_k
# ==========================================================================
def infos_audio(octets):
    """Durée, fréquence et canaux SANS décoder tout le fichier."""
    if sf is not None:
        try:
            i = sf.info(io.BytesIO(octets))
            return int(i.frames), int(i.samplerate), int(i.channels)
        except Exception:
            pass
    try:
        with wave.open(io.BytesIO(octets), "rb") as w:
            return w.getnframes(), w.getframerate(), w.getnchannels()
    except Exception:
        raise ValueError(
            "Format audio non pris en charge. Utilisez un WAV 8 ou 16 bits, "
            "ou installez `soundfile` pour lire MP3, FLAC et OGG."
        )


def lire_audio(octets):
    """
    Décode en int16, forme (trames, canaux), par blocs pour éviter les
    gros tableaux flottants intermédiaires (cause fréquente de plantage MP3).
    """
    donnees = None
    fs = None

    if sf is not None:
        try:
            morceaux = []
            total = 0
            with sf.SoundFile(io.BytesIO(octets)) as f:
                fs = int(f.samplerate)
                canaux = int(f.channels)
                while True:
                    bloc = f.read(LECTURE_TRAMES, dtype="int16", always_2d=True)
                    if len(bloc) == 0:
                        break
                    total += bloc.size
                    if total > MAX_ECHANTILLONS:
                        raise MemoryError(
                            "Fichier audio trop long pour la mémoire disponible "
                            f"(limite : {MAX_ECHANTILLONS // 1_000_000} M d’échantillons). "
                            "Coupez-le ou convertissez-le en mono."
                        )
                    morceaux.append(bloc)
            if morceaux:
                donnees = np.concatenate(morceaux, axis=0)
            del morceaux
        except MemoryError:
            raise
        except Exception:
            donnees = None

    if donnees is None:
        try:
            with wave.open(io.BytesIO(octets), "rb") as w:
                canaux = w.getnchannels()
                largeur = w.getsampwidth()
                fs = w.getframerate()
                if w.getnframes() * canaux > MAX_ECHANTILLONS:
                    raise MemoryError("Fichier audio trop long pour la mémoire disponible.")
                brut = w.readframes(w.getnframes())
            if largeur == 2:
                plat = np.frombuffer(brut, dtype="<i2")
            elif largeur == 1:
                plat = (np.frombuffer(brut, dtype=np.uint8).astype(np.int16) - 128) << 8
            else:
                raise ValueError
            donnees = plat.reshape(-1, canaux).copy()
        except MemoryError:
            raise
        except Exception:
            raise ValueError(
                "Format audio non pris en charge. Utilisez un WAV 8 ou 16 bits, "
                "ou installez `soundfile` pour lire MP3, FLAC et OGG."
            )

    if donnees.size == 0:
        raise ValueError("Le fichier audio est vide.")
    return donnees, int(fs)


def quantifier_audio(donnees, n):
    """Quantification uniforme des échantillons sur [min, max] en n intervalles."""
    minimum = int(donnees.min())
    maximum = int(donnees.max())
    plat = donnees.reshape(-1)
    indices = np.zeros(plat.shape, dtype=np.uint8)

    if minimum == maximum:
        bornes = np.full(n + 1, minimum, dtype=np.float64)
        valeurs = np.full(n, minimum, dtype=np.float64)
        return bornes, valeurs, indices.reshape(donnees.shape)

    bornes = np.linspace(minimum, maximum, n + 1, dtype=np.float64)
    valeurs = (bornes[:-1] + bornes[1:]) / 2
    delta = (maximum - minimum) / n

    for debut in range(0, plat.size, AUDIO_CHUNK):
        bloc = np.floor(
            (plat[debut : debut + AUDIO_CHUNK].astype(np.float64) - minimum) / delta
        )
        np.clip(bloc, 0, n - 1, out=bloc)
        indices[debut : debut + AUDIO_CHUNK] = bloc.astype(np.uint8)

    return bornes, valeurs, indices.reshape(donnees.shape)


def reconstruire_audio(indices, valeurs):
    plat = indices.reshape(-1)
    sortie = np.empty(plat.shape, dtype=np.int16)
    for debut in range(0, plat.size, AUDIO_CHUNK):
        bloc = np.rint(valeurs[plat[debut : debut + AUDIO_CHUNK]])
        np.clip(bloc, -32768, 32767, out=bloc)
        sortie[debut : debut + AUDIO_CHUNK] = bloc.astype(np.int16)
    return sortie.reshape(indices.shape)


def creer_bin_audio(indices, bornes, valeurs, n, fs):
    metadata = {
        "format": "quantification_audio_pcm16",
        "version": 1,
        "forme": list(indices.shape),  # [trames, canaux]
        "frequence": int(fs),
        "n": int(n),
        "bornes": [float(x) for x in bornes],
        "valeurs": [float(x) for x in valeurs],
        "methode": "intervalles égaux; V_k = milieu de I_k",
        "type_indices": "uint8",
    }
    metadata_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")

    plat = indices.reshape(-1)
    compresseur = zlib.compressobj(level=1)
    morceaux = []
    for debut in range(0, plat.size, AUDIO_CHUNK):
        resultat = compresseur.compress(plat[debut : debut + AUDIO_CHUNK].tobytes())
        if resultat:
            morceaux.append(resultat)
    morceaux.append(compresseur.flush())

    return (
        AUD_MAGIC
        + struct.pack(">I", len(metadata_bytes))
        + metadata_bytes
        + b"".join(morceaux)
    )


def reconstruire_depuis_bin_audio(donnees_bin):
    if not donnees_bin.startswith(AUD_MAGIC):
        raise ValueError("Format .bin audio non reconnu.")

    position = len(AUD_MAGIC)
    longueur_metadata = struct.unpack(">I", donnees_bin[position : position + 4])[0]
    position += 4
    metadata_fin = position + longueur_metadata
    metadata = json.loads(donnees_bin[position:metadata_fin].decode("utf-8"))

    trames, canaux = metadata["forme"]
    indices = np.frombuffer(
        zlib.decompress(donnees_bin[metadata_fin:]),
        dtype=np.uint8,
        count=trames * canaux,
    ).reshape((trames, canaux))

    valeurs = np.asarray(metadata["valeurs"], dtype=np.float64)
    return metadata, indices, reconstruire_audio(indices, valeurs)


def metriques_audio(originale, reconstruite):
    """MAE, MSE, PSNR (crête 32767) et SNR, calculés par morceaux."""
    a = originale.reshape(-1)
    b = reconstruite.reshape(-1)

    somme_abs = somme_err = somme_sig = 0.0
    for debut in range(0, a.size, AUDIO_CHUNK):
        x = a[debut : debut + AUDIO_CHUNK].astype(np.float64)
        y = b[debut : debut + AUDIO_CHUNK].astype(np.float64)
        d = x - y
        somme_abs += np.abs(d).sum()
        somme_err += (d**2).sum()
        somme_sig += (x**2).sum()

    mae = somme_abs / a.size
    mse = somme_err / a.size
    puissance = somme_sig / a.size

    if mse == 0:
        return mae, mse, float("inf"), float("inf")

    psnr = float(10 * np.log10(AUDIO_PEAK**2 / mse))
    snr = float(10 * np.log10(puissance / mse)) if puissance > 0 else float("-inf")
    return float(mae), float(mse), psnr, snr


def wav_vers_octets(donnees, fs):
    tampon = io.BytesIO()
    with wave.open(tampon, "wb") as w:
        w.setnchannels(donnees.shape[1])
        w.setsampwidth(2)
        w.setframerate(fs)
        w.writeframes(np.ascontiguousarray(donnees, dtype="<i2").tobytes())
    return tampon.getvalue()


def effectifs_par_blocs(indices, n):
    plat = indices.reshape(-1)
    total = np.zeros(n, dtype=np.int64)
    for debut in range(0, plat.size, AUDIO_CHUNK):
        total += np.bincount(plat[debut : debut + AUDIO_CHUNK], minlength=n)[:n]
    return total


def position_du_pic(canal):
    """Indice de l'échantillon d'amplitude maximale, sans copie ni débordement int16."""
    i_max = int(np.argmax(canal))
    i_min = int(np.argmin(canal))
    return i_max if int(canal[i_max]) >= -int(canal[i_min]) else i_min


def traiter_audio(donnees, fs, n, taille_fichier):
    debut = time.perf_counter()
    bornes, valeurs, indices = quantifier_audio(donnees, n)
    donnees_bin = creer_bin_audio(indices, bornes, valeurs, n, fs)
    effectifs = effectifs_par_blocs(indices, n)
    del indices
    t_comp = time.perf_counter() - debut

    debut = time.perf_counter()
    _, indices_verif, reconstruite = reconstruire_depuis_bin_audio(donnees_bin)
    del indices_verif
    t_decomp = time.perf_counter() - debut

    mae, mse, psnr, snr = metriques_audio(donnees, reconstruite)
    wav = wav_vers_octets(reconstruite, fs)
    gc.collect()

    return {
        "n": n,
        "fs": fs,
        "originale": donnees,
        "reconstruite": reconstruite,
        "effectifs": effectifs,
        "pic": position_du_pic(donnees[:, 0]),
        "bornes": bornes,
        "valeurs": valeurs,
        "bin": donnees_bin,
        "wav": wav,
        "mae": mae,
        "mse": mse,
        "psnr": psnr,
        "snr": snr,
        "t_comp": t_comp,
        "t_decomp": t_decomp,
        "taille_fichier": taille_fichier,
        "taille_pcm": int(donnees.size * 2),
    }


# ==========================================================================
#  Éléments d'interface partagés
# ==========================================================================
def tableau_niveaux(res, decimales):
    bornes, valeurs, n = res["bornes"], res["valeurs"], res["n"]
    effectifs = res.get("effectifs")
    if effectifs is None:
        effectifs = np.bincount(res["indices"].ravel(), minlength=n)
    lignes = []
    for k in range(n):
        fermeture = "]" if k == n - 1 else ")"
        lignes.append(
            {
                "k": k,
                "I_k": f"[{bornes[k]:.{decimales}f}, {bornes[k + 1]:.{decimales}f}{fermeture}",
                "V_k (milieu)": float(valeurs[k]),
                "Effectif": int(effectifs[k]),
            }
        )
    return lignes


def afficher_niveaux(res, decimales):
    bornes, n = res["bornes"], res["n"]
    st.caption(
        f"I = [{bornes[0]:.{decimales}f}, {bornes[-1]:.{decimales}f}]  ·  "
        f"Δ = {(bornes[-1] - bornes[0]) / n:.{decimales}f}"
    )
    st.dataframe(tableau_niveaux(res, decimales), width="stretch", height=330)


def ligne_infos(res, avec_pcm=False):
    taille_bin = len(res["bin"])
    ratio = res["taille_fichier"] / taille_bin if taille_bin else float("inf")
    morceaux = [
        f"Fichier .bin : {fmt_octets(taille_bin)}",
        f"{ratio:.2f}× plus petit que le fichier importé",
    ]
    if avec_pcm:
        morceaux.append(f"{res['taille_pcm'] / taille_bin:.2f}× vs PCM brut")
    morceaux.append(
        f"compression {res['t_comp']:.3f} s, décompression {res['t_decomp']:.3f} s"
    )
    st.caption("  ·  ".join(morceaux))


# ==========================================================================
#  Écran IMAGE
# ==========================================================================
def ecran_image():
    gauche, droite = st.columns([1, 2.4], gap="large")

    with gauche:
        fichier = st.file_uploader(
            "Choisir une image",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
            key="up_img",
        )
        n = st.slider("Niveaux de quantification (n)", 2, 256, 3, key="n_img")

        originale = octets = sig = None
        if fichier is not None:
            octets = fichier.getvalue()
            try:
                originale = charger_image(octets)
                sig = (fichier.name, len(octets), n)
            except Exception as exc:
                st.error(f"Impossible de lire l’image : {exc}")

        if st.button(
            "Compresser",
            type="primary",
            width="stretch",
            disabled=originale is None,
            key="go_img",
        ):
            with st.spinner("Compression et calcul des résultats…"):
                res = traiter_image(originale, int(n), len(octets))
                res["sig"] = sig
                st.session_state["res_img"] = res

        res = st.session_state.get("res_img")
        a_jour = res is not None and sig is not None and res["sig"] == sig
        if a_jour:
            st.download_button(
                "Télécharger le .bin",
                data=res["bin"],
                file_name="image_quantifiee.bin",
                mime="application/octet-stream",
                width="stretch",
            )

    with droite:
        if originale is None:
            st.info("Importez une image pour commencer.")
            return

        if not a_jour:
            h, w, _ = originale.shape
            st.caption(f"{w} × {h} pixels  ·  {fmt_octets(len(octets))}")
            st.image(originale, caption="Image originale", width="stretch")
            if res is None:
                st.info("Réglez n, puis cliquez sur Compresser.")
            else:
                st.warning("Image ou n modifié : relancez la compression.")
            return

        afficher_resultats_image(res)


def afficher_resultats_image(res):
    c = st.columns(5)
    c[0].metric("PSNR", fmt_db(res["psnr"]))
    c[1].metric("SNR", fmt_db(res["snr"]))
    c[2].metric("MAE", f"{res['mae']:.3f}")
    c[3].metric("MSE", f"{res['mse']:.3f}")
    c[4].metric("SSIM", "n/d" if res["ssim"] is None else f"{res['ssim']:.4f}")
    ligne_infos(res)
    if res["facteur_ssim"] < 1:
        st.caption(
            f"SSIM calculé sur une copie réduite à {SSIM_MAX_SIDE} px maximum "
            "pour économiser la mémoire."
        )

    t_comp, t_niv, t_mat = st.tabs(["Comparaison", "Niveaux", "Matrices"])

    with t_comp:
        a, b = st.columns(2)
        a.image(res["originale"], caption="Originale", width="stretch")
        b.image(
            res["reconstruite"],
            caption=f"Décompressée — n = {res['n']}",
            width="stretch",
        )

    with t_niv:
        afficher_niveaux(res, 4)

    with t_mat:
        canal_nom = st.radio(
            "Canal",
            ["Rouge", "Vert", "Bleu"],
            horizontal=True,
            key="canal_img",
        )
        canal = {"Rouge": 0, "Vert": 1, "Bleu": 2}[canal_nom]
        a, b = st.columns(2)
        a.caption("Matrice quantifiée (indices k), extrait 100 × 100")
        a.dataframe(res["indices"][:100, :100, canal], width="stretch", height=300)
        b.caption("Matrice décompressée (V_k), extrait 100 × 100")
        b.dataframe(res["reconstruite"][:100, :100, canal], width="stretch", height=300)


# ==========================================================================
#  Écran AUDIO
# ==========================================================================
def ecran_audio():
    gauche, droite = st.columns([1, 2.4], gap="large")

    types = ["wav", "mp3", "flac", "ogg", "aiff", "aif"] if sf else ["wav"]

    with gauche:
        fichier = st.file_uploader("Choisir un fichier audio", type=types, key="up_aud")
        if sf is None:
            st.caption("WAV uniquement. `pip install soundfile` ajoute MP3, FLAC et OGG.")
        n = st.slider("Niveaux de quantification (n)", 2, 256, 16, key="n_aud")

        octets = sig = infos = None
        if fichier is not None:
            octets = fichier.getvalue()
            try:
                infos = infos_audio(octets)  # lecture de l'en-tête uniquement
                sig = (fichier.name, len(octets), n)
            except Exception as exc:
                st.error(f"Impossible de lire l’audio : {exc}")

        if st.button(
            "Compresser",
            type="primary",
            width="stretch",
            disabled=infos is None,
            key="go_aud",
        ):
            # Libère l'ancien résultat avant d'en calculer un nouveau.
            st.session_state.pop("res_aud", None)
            gc.collect()
            try:
                with st.spinner("Décodage, compression et calcul des résultats…"):
                    donnees, fs = lire_audio(octets)
                    res = traiter_audio(donnees, fs, int(n), len(octets))
                    res["sig"] = sig
                    st.session_state["res_aud"] = res
                    del donnees
            except MemoryError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Impossible de traiter l’audio : {exc}")

        res = st.session_state.get("res_aud")
        a_jour = res is not None and sig is not None and res["sig"] == sig
        if a_jour:
            st.download_button(
                "Télécharger le .bin",
                data=res["bin"],
                file_name="audio_quantifie.bin",
                mime="application/octet-stream",
                width="stretch",
            )
            st.download_button(
                "Télécharger l’audio décompressé (.wav)",
                data=res["wav"],
                file_name="audio_decompresse.wav",
                mime="audio/wav",
                width="stretch",
            )

    with droite:
        if infos is None:
            st.info("Importez un fichier audio pour commencer.")
            return

        trames, fs, canaux = infos
        duree = f"{trames / fs:.2f} s  ·  " if trames and fs else ""
        st.caption(
            f"{duree}{fs} Hz  ·  {'stéréo' if canaux == 2 else 'mono' if canaux == 1 else f'{canaux} canaux'}"
            f"  ·  {fmt_octets(len(octets))}"
        )

        if not a_jour:
            st.audio(octets, format=fichier.type or "audio/wav")
            if res is None:
                st.info("Réglez n, puis cliquez sur Compresser.")
            else:
                st.warning("Fichier ou n modifié : relancez la compression.")
            return

        afficher_resultats_audio(res, fichier, octets)


def afficher_resultats_audio(res, fichier, octets):
    c = st.columns(4)
    c[0].metric("PSNR", fmt_db(res["psnr"]))
    c[1].metric("SNR", fmt_db(res["snr"]))
    c[2].metric("MAE", f"{res['mae']:.2f}")
    c[3].metric("MSE", f"{res['mse']:.1f}")
    ligne_infos(res, avec_pcm=True)

    t_ecoute, t_zoom, t_niv = st.tabs(["Écoute", "Zoom échantillons", "Niveaux"])
    orig = res["originale"][:, 0]    # simples vues, aucune copie complète
    recon = res["reconstruite"][:, 0]

    with t_ecoute:
        a, b = st.columns(2)
        a.caption("Originale")
        a.audio(octets, format=fichier.type or "audio/wav")
        b.caption(f"Décompressée — n = {res['n']}")
        b.audio(res["wav"], format="audio/wav")

        pas = max(1, len(orig) // 3000)
        st.line_chart(
            pd.DataFrame(
                {
                    "Originale": orig[::pas].astype(np.int32),
                    "Quantifiée": recon[::pas].astype(np.int32),
                }
            ),
            height=230,
        )

    with t_zoom:
        fenetre = min(ZOOM_FENETRE, len(orig))
        if len(orig) > fenetre:
            depart_defaut = int(np.clip(res["pic"] - fenetre // 2, 0, len(orig) - fenetre))
            depart = st.slider(
                "Position (échantillon)",
                0,
                len(orig) - fenetre,
                depart_defaut,
                key=f"zoom_{res['sig']}",
            )
        else:
            depart = 0
        st.line_chart(
            pd.DataFrame(
                {
                    "Originale": orig[depart : depart + fenetre].astype(np.int32),
                    "Quantifiée": recon[depart : depart + fenetre].astype(np.int32),
                }
            ),
            height=260,
        )
        st.caption(
            f"{fenetre} échantillons du premier canal : les paliers montrent les "
            "niveaux V_k."
        )

    with t_niv:
        afficher_niveaux(res, 2)


# ==========================================================================
#  VIDÉO — même logique image par image, traitement en flux (faible mémoire)
#  Les 3 passes relisent le fichier : 1) min/max global  2) quantification
#  + compression zlib  3) décompression depuis le .bin + métriques.
# ==========================================================================
@contextmanager
def fichier_temporaire(octets, nom):
    suffixe = os.path.splitext(nom)[1] or ".mp4"
    f = tempfile.NamedTemporaryFile(suffix=suffixe, delete=False)
    try:
        f.write(octets)
        f.close()
        yield f.name
    finally:
        try:
            os.unlink(f.name)
        except OSError:
            pass


def infos_video(chemin):
    reader = iio.get_reader(chemin, "ffmpeg")
    try:
        meta = reader.get_meta_data()
    finally:
        reader.close()

    largeur, hauteur = meta["size"]
    fps = float(meta.get("fps") or 25.0)
    duree = float(meta.get("duration") or 0.0)
    images = meta.get("nframes")
    if not images or not np.isfinite(images):
        images = int(duree * fps)
    return {
        "largeur": int(largeur),
        "hauteur": int(hauteur),
        "fps": fps,
        "duree": duree,
        "images": int(images),
    }


def taille_cible(largeur, hauteur, largeur_max):
    """Dimensions paires (exigées par H.264), éventuellement réduites."""
    if largeur_max and largeur > largeur_max:
        hauteur = round(hauteur * largeur_max / largeur)
        largeur = largeur_max
    largeur -= largeur % 2
    hauteur -= hauteur % 2
    return max(2, largeur), max(2, hauteur)


def iter_images(chemin, cible, max_images):
    reader = iio.get_reader(chemin, "ffmpeg")
    try:
        for i, image in enumerate(reader):
            if i >= max_images:
                break
            image = np.asarray(image)[..., :3]
            if (image.shape[1], image.shape[0]) != cible:
                image = np.asarray(
                    Image.fromarray(image).resize(cible, Image.Resampling.BILINEAR)
                )
            yield np.ascontiguousarray(image, dtype=np.uint8)
    finally:
        reader.close()


def quantifier_image_video(image, minimum, delta, n):
    if delta is None:
        return np.zeros(image.shape, dtype=np.uint8)
    indices = np.floor((image.astype(np.float32) - minimum) / delta)
    np.clip(indices, 0, n - 1, out=indices)
    return indices.astype(np.uint8)


def reconstruire_image_video(indices, valeurs):
    bloc = np.rint(valeurs[indices])
    np.clip(bloc, 0, 255, out=bloc)
    return bloc.astype(np.uint8)


def creer_bin_video(flux, forme, fps, n, bornes, valeurs):
    metadata = {
        "format": "quantification_video_rgb",
        "version": 1,
        "forme": list(forme),  # [images, hauteur, largeur, 3]
        "fps": float(fps),
        "n": int(n),
        "bornes": [float(x) for x in bornes],
        "valeurs": [float(x) for x in valeurs],
        "methode": "intervalles égaux; V_k = milieu de I_k",
        "type_indices": "uint8",
    }
    metadata_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
    return VID_MAGIC + struct.pack(">I", len(metadata_bytes)) + metadata_bytes + flux


def lire_bin_video(donnees_bin):
    """Retourne (métadonnées, générateur d'indices image par image)."""
    if not donnees_bin.startswith(VID_MAGIC):
        raise ValueError("Format .bin vidéo non reconnu.")

    position = len(VID_MAGIC)
    longueur = struct.unpack(">I", donnees_bin[position : position + 4])[0]
    position += 4
    fin = position + longueur
    metadata = json.loads(donnees_bin[position:fin].decode("utf-8"))
    images, hauteur, largeur, canaux = metadata["forme"]
    taille_image = hauteur * largeur * canaux

    def generateur():
        decompresseur = zlib.decompressobj()
        tampon = bytearray()
        flux = memoryview(donnees_bin)[fin:]
        pas = 1 << 20
        for debut in range(0, len(flux) + 1, pas):
            morceau = flux[debut : debut + pas]
            tampon += decompresseur.decompress(morceau) if len(morceau) else b""
            while len(tampon) >= taille_image:
                yield np.frombuffer(
                    bytes(tampon[:taille_image]), dtype=np.uint8
                ).reshape((hauteur, largeur, canaux))
                del tampon[:taille_image]
        tampon += decompresseur.flush()
        while len(tampon) >= taille_image:
            yield np.frombuffer(
                bytes(tampon[:taille_image]), dtype=np.uint8
            ).reshape((hauteur, largeur, canaux))
            del tampon[:taille_image]

    return metadata, generateur()


def ouvrir_ecrivain(chemin, fps):
    return iio.get_writer(
        chemin,
        format="FFMPEG",
        fps=fps,
        codec="libx264",
        macro_block_size=2,
        pixelformat="yuv420p",
        ffmpeg_params=["-crf", "16", "-preset", "veryfast"],
    )


def sommes_erreur(originale, reconstruite):
    o = originale.astype(np.int16)
    r = reconstruite.astype(np.int16)
    d = o - r
    return (
        int(np.abs(d).sum(dtype=np.int64)),
        int((d.astype(np.int32) ** 2).sum(dtype=np.int64)),
        int((o.astype(np.int32) ** 2).sum(dtype=np.int64)),
    )


def traiter_video(octets, nom, n, secondes, largeur_max, maj):
    """`maj(fraction, texte)` met à jour la barre de progression."""
    dossier = tempfile.mkdtemp(prefix="quantvid_")
    try:
        with fichier_temporaire(octets, nom) as chemin:
            info = infos_video(chemin)
            cible = taille_cible(info["largeur"], info["hauteur"], largeur_max)
            fps = info["fps"]
            max_images = max(1, min(MAX_IMAGES_VIDEO, int(round(secondes * fps))))
            estimation = min(max_images, info["images"]) if info["images"] else max_images

            # ---- Passe 1 : minimum / maximum global
            debut = time.perf_counter()
            minimum, maximum, nb = 255, 0, 0
            for image in iter_images(chemin, cible, max_images):
                minimum = min(minimum, int(image.min()))
                maximum = max(maximum, int(image.max()))
                nb += 1
                if nb % 4 == 0:
                    maj(0.2 * min(1.0, nb / estimation), "Analyse des images…")
            if nb == 0:
                raise ValueError("Aucune image lisible dans cette vidéo.")

            if minimum == maximum:
                bornes = np.full(n + 1, minimum, dtype=np.float64)
                valeurs = np.full(n, minimum, dtype=np.float64)
                delta = None
            else:
                bornes = np.linspace(minimum, maximum, n + 1, dtype=np.float64)
                valeurs = (bornes[:-1] + bornes[1:]) / 2
                delta = (maximum - minimum) / n

            # ---- Passe 2 : quantification + compression zlib en flux
            compresseur = zlib.compressobj(level=1)
            morceaux = []
            effectifs = np.zeros(n, dtype=np.int64)
            for i, image in enumerate(iter_images(chemin, cible, max_images)):
                indices = quantifier_image_video(image, minimum, delta, n)
                effectifs += np.bincount(indices.ravel(), minlength=n)[:n]
                sortie = compresseur.compress(indices.tobytes())
                if sortie:
                    morceaux.append(sortie)
                if i % 4 == 0:
                    maj(0.2 + 0.4 * min(1.0, (i + 1) / nb), "Quantification et compression…")
            morceaux.append(compresseur.flush())

            forme = (nb, cible[1], cible[0], 3)
            donnees_bin = creer_bin_video(
                b"".join(morceaux), forme, fps, n, bornes, valeurs
            )
            del morceaux
            t_comp = time.perf_counter() - debut

            # ---- Passe 3 : décompression depuis le .bin + métriques
            chemin_orig = os.path.join(dossier, "originale.mp4")
            chemin_rec = os.path.join(dossier, "decompressee.mp4")
            ecr_orig = ouvrir_ecrivain(chemin_orig, fps)
            ecr_rec = ouvrir_ecrivain(chemin_rec, fps)

            debut = time.perf_counter()
            metadata, flux_indices = lire_bin_video(donnees_bin)
            valeurs_bin = np.asarray(metadata["valeurs"], dtype=np.float64)
            t_decomp = time.perf_counter() - debut

            s_abs = s_err = s_sig = 0
            ssims = []
            pas_ssim = max(1, nb // 8)
            cle = nb // 2
            image_cle = None
            images_orig = iter_images(chemin, cible, max_images)
            try:
                for i in range(nb):
                    originale = next(images_orig)

                    t = time.perf_counter()
                    indices = next(flux_indices)
                    reconstruite = reconstruire_image_video(indices, valeurs_bin)
                    t_decomp += time.perf_counter() - t

                    ecr_orig.append_data(originale)
                    ecr_rec.append_data(reconstruite)

                    a, e, g = sommes_erreur(originale, reconstruite)
                    s_abs += a
                    s_err += e
                    s_sig += g

                    if i % pas_ssim == 0:
                        ssim_i, _ = calculer_ssim_reduit(originale, reconstruite)
                        if ssim_i is not None:
                            ssims.append(ssim_i)
                    if i == cle:
                        image_cle = {
                            "indice": i,
                            "indices": indices.copy(),
                            "reconstruite": reconstruite.copy(),
                        }
                    if i % 4 == 0:
                        maj(0.6 + 0.4 * (i + 1) / nb, "Décompression et mesures…")
            finally:
                images_orig.close()
                ecr_orig.close()
                ecr_rec.close()

            with open(chemin_orig, "rb") as f:
                video_orig = f.read()
            with open(chemin_rec, "rb") as f:
                video_rec = f.read()

        total = nb * cible[0] * cible[1] * 3
        mae = s_abs / total
        mse = s_err / total
        puissance = s_sig / total
        if mse == 0:
            psnr = snr = float("inf")
        else:
            psnr = float(10 * np.log10(255.0**2 / mse))
            snr = float(10 * np.log10(puissance / mse)) if puissance > 0 else float("-inf")

        return {
            "n": n,
            "bornes": bornes,
            "valeurs": valeurs,
            "effectifs": effectifs,
            "bin": donnees_bin,
            "video_orig": video_orig,
            "video_rec": video_rec,
            "mae": float(mae),
            "mse": float(mse),
            "psnr": psnr,
            "snr": snr,
            "ssim": float(np.mean(ssims)) if ssims else None,
            "t_comp": t_comp,
            "t_decomp": t_decomp,
            "images": nb,
            "cible": cible,
            "fps": fps,
            "taille_fichier": len(octets),
            "taille_rgb": total,
            "complet": nb >= info["images"] > 0
            and cible == (info["largeur"], info["hauteur"]),
            "image_cle": image_cle,
        }
    finally:
        shutil.rmtree(dossier, ignore_errors=True)


def ecran_video():
    gauche, droite = st.columns([1, 2.4], gap="large")

    with gauche:
        fichier = st.file_uploader(
            "Choisir une vidéo",
            type=["mp4", "mov", "avi", "mkv", "webm", "m4v"],
            key="up_vid",
        )
        if iio is None:
            st.error("Lecture vidéo indisponible : `pip install imageio imageio-ffmpeg`.")
        n = st.slider("Niveaux de quantification (n)", 2, 256, 8, key="n_vid")
        c1, c2 = st.columns(2)
        secondes = c1.slider("Durée traitée (s)", 1, 30, 5, key="sec_vid")
        largeur_max = c2.selectbox(
            "Largeur max (px)",
            [320, 480, 640, 854, 1280, 0],
            index=2,
            format_func=lambda v: "Originale" if v == 0 else str(v),
            key="larg_vid",
        )

        octets = sig = info = None
        if fichier is not None and iio is not None:
            octets = fichier.getvalue()
            cle_fichier = (fichier.name, len(octets))
            cache = st.session_state.get("info_vid")
            if cache is not None and cache[0] == cle_fichier:
                info = cache[1]
            else:
                try:
                    with fichier_temporaire(octets, fichier.name) as chemin:
                        info = infos_video(chemin)
                    st.session_state["info_vid"] = (cle_fichier, info)
                except Exception as exc:
                    st.error(f"Impossible de lire la vidéo : {exc}")
            if info is not None:
                sig = (fichier.name, len(octets), n, secondes, largeur_max)

        zone_progres = st.empty()
        if st.button(
            "Compresser",
            type="primary",
            width="stretch",
            disabled=info is None,
            key="go_vid",
        ):
            st.session_state.pop("res_vid", None)
            gc.collect()
            barre = zone_progres.progress(0.0, text="Préparation…")
            try:
                res = traiter_video(
                    octets,
                    fichier.name,
                    int(n),
                    int(secondes),
                    int(largeur_max),
                    lambda f, t: barre.progress(min(1.0, float(f)), text=t),
                )
                res["sig"] = sig
                st.session_state["res_vid"] = res
            except Exception as exc:
                st.error(f"Impossible de traiter la vidéo : {exc}")
            zone_progres.empty()

        res = st.session_state.get("res_vid")
        a_jour = res is not None and sig is not None and res["sig"] == sig
        if a_jour:
            st.download_button(
                "Télécharger le .bin",
                data=res["bin"],
                file_name="video_quantifiee.bin",
                mime="application/octet-stream",
                width="stretch",
            )
            st.download_button(
                "Télécharger la vidéo décompressée (.mp4)",
                data=res["video_rec"],
                file_name="video_decompressee.mp4",
                mime="video/mp4",
                width="stretch",
            )

    with droite:
        if iio is None:
            return
        if info is None:
            st.info("Importez une vidéo pour commencer.")
            return

        st.caption(
            f"{info['largeur']} × {info['hauteur']} px  ·  {info['fps']:.1f} i/s  ·  "
            f"{info['duree']:.1f} s  ·  {fmt_octets(len(octets))}"
        )

        if not a_jour:
            st.video(octets)
            if res is None:
                st.info("Réglez n, la durée et la largeur, puis cliquez sur Compresser.")
            else:
                st.warning("Vidéo ou réglages modifiés : relancez la compression.")
            return

        afficher_resultats_video(res)


def afficher_resultats_video(res):
    c = st.columns(5)
    c[0].metric("PSNR", fmt_db(res["psnr"]))
    c[1].metric("SNR", fmt_db(res["snr"]))
    c[2].metric("MAE", f"{res['mae']:.3f}")
    c[3].metric("MSE", f"{res['mse']:.3f}")
    c[4].metric("SSIM", "n/d" if res["ssim"] is None else f"{res['ssim']:.4f}")

    taille_bin = len(res["bin"])
    morceaux = [
        f"Fichier .bin : {fmt_octets(taille_bin)}",
        f"{res['taille_rgb'] / taille_bin:.2f}× vs RGB brut",
    ]
    if res["complet"]:
        morceaux.append(f"{res['taille_fichier'] / taille_bin:.2f}× vs fichier importé")
    morceaux.append(
        f"compression {res['t_comp']:.2f} s, décompression {res['t_decomp']:.2f} s"
    )
    st.caption("  ·  ".join(morceaux))
    st.caption(
        f"{res['images']} images de {res['cible'][0]} × {res['cible'][1]} px traitées "
        "(SSIM moyen sur 8 images échantillonnées). Le son n’est pas conservé."
    )

    t_comp, t_niv, t_mat = st.tabs(["Comparaison", "Niveaux", "Matrices"])

    with t_comp:
        a, b = st.columns(2)
        a.caption("Originale (même durée et même taille)")
        a.video(res["video_orig"], format="video/mp4")
        b.caption(f"Décompressée — n = {res['n']}")
        b.video(res["video_rec"], format="video/mp4")

    with t_niv:
        afficher_niveaux(res, 4)

    with t_mat:
        cle = res["image_cle"]
        canal_nom = st.radio(
            "Canal", ["Rouge", "Vert", "Bleu"], horizontal=True, key="canal_vid"
        )
        canal = {"Rouge": 0, "Vert": 1, "Bleu": 2}[canal_nom]
        a, b = st.columns(2)
        a.caption(f"Matrice quantifiée (indices k), image {cle['indice']}, extrait 100 × 100")
        a.dataframe(cle["indices"][:100, :100, canal], width="stretch", height=300)
        b.caption("Matrice décompressée (V_k), extrait 100 × 100")
        b.dataframe(cle["reconstruite"][:100, :100, canal], width="stretch", height=300)


# ==========================================================================
#  Page
# ==========================================================================
st.title("Compression par quantification")
st.caption(
    "Mêmes intervalles égaux et mêmes niveaux V_k (milieu de I_k) pour les "
    "images, le son et la vidéo, puis stockage des indices compressés avec zlib."
)

onglet_image, onglet_audio, onglet_video = st.tabs(
    ["🖼️ Image", "🎵 Audio", "🎞️ Vidéo"]
)
with onglet_image:
    ecran_image()
with onglet_audio:
    ecran_audio()
with onglet_video:
    ecran_video()
