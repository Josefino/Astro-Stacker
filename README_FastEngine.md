# Fast Engine pro Astro Stacker

Samostatný balíček v Pythonu + Numba, který skládá FIT/FITS light snímky
podle architektury z technické zprávy (30. 10. 2026):
nejdřív se z CFA dat bez debayeringu změří kvalita a geometrie, pak se
výstup skládá po dlaždicích přímo v RAM, bez jediného mezisouboru.

## Instalace

Složku `fast_engine` dej vedle `astro_stacker_app.py` a doinstaluj:

    pip install numba scipy psutil

(astropy a numpy už Astro Stacker má. Pro GPU vylučování stačí to, co
aplikace už používá: CuPy pro NVIDIA nebo PyTorch pro CUDA/Metal.)

První spuštění zkompiluje jádra Numba (asi 20–40 s, jednou); výsledek se
uloží do `__pycache__` a další starty trvají pod sekundu. Aplikace kompilaci
spouští na pozadí hned, jak v Setupu zvolíš **Engine → Fast Engine**.

## Použití v Astro Stackeru

Setup → **Engine**: Klasický / Fast Engine
Setup → **Odmítání**: Auto (ESD od 25 snímků) / Winsorized / Generalized ESD

* Sigma = dolní kappa, horní kappa je o 0,5 nižší (výchozí 3 → 3,0/2,5 jako ve zprávě).
* Použít GPU = vylučování a vážený průměr na CUDA/Metal, rekonstrukce zůstává na CPU
  a obě části se překrývají (GPU dělá dlaždici t, CPU připravuje t+1).
* Dark/Flat/Bias se použijí jako dosud (ruční i automatické podsložky), musí ale být
  2D senzorové mastery; vzorec je stejný jako `calibrate_sensor_mosaic()`.
* Kontrola snímků před skládáním, ruční vyřazení i ručně zvolená reference se respektují.
* Komety, kalibrační režim, mozaika, RGB mastery a jiné formáty než FITS
  automaticky přejdou na klasický engine (v průběhu se objeví důvod).
* JSON report každého běhu: `fast_engine_reports/` vedle `astro_stacker_gpu.log`.

## Příkazová řádka

    python -m fast_engine stack -i "M33 Subs" -o master.fits --rejection winsorized
    python -m fast_engine stack -i "M33 Subs" -o master_esd_gpu.fits --engine gpu

Výstupy: `master.fits` (32bit lineární, osy C×H×W), `master_rejection.fits`
(počty vyřazených vzorků dole/nahoře), `master_coverage.fits` (počet platných
vzorků na pixel) a `master.json` (časy fází, špička RAM, počty vyřazení,
`intermediate_images_written: 0`, tabulka snímků). Existující výstupy se
nepřepisují bez `--overwrite`; zápis je atomický přes dočasný soubor.

## Jak to odpovídá zprávě

| Zpráva | Soubor | Poznámka |
|---|---|---|
| R1 žádné mezisoubory | `fitsio.py`, `integration.py` | memmap, čte se jen ROI dlaždice |
| R2 integrace po dlaždicích | `integration.py` | plánovač {512, 256, 128} podle rovnice (5), strop 12 GiB |
| R3 inspekce na CFA | `inspection.py`, `kernels.py` | G superpixel, mřížka 16×16, práh BG+6σ, ≤250 hvězd ze 4×4 oblastí, HFR, excentricita, váhy (9) |
| R4 registrace z katalogů | `registration.py` | SVD (Umeyama), predikce z DATE-OBS, deterministický 2bodový RANSAC (≤512), 3 zpřesnění, trojúhelníky (Groth), dvě paralelní procházky od kotvy |
| R5 jedna interpolace | `kernels.py`, `vng_unrolled.py` | kosmetika → VNG → Keys a = −½, f32 |
| R6 statistiky | `rejection_cpu.py` | Winsorized s certifikátem pevného bodu, ESD v O(n log n), Neumaier v f64, transpozice bloků po 32 px |
| R7 vektorizace | `vng_unrolled.py` | VNG s rozbalenými konstantními offsety (generuje `tools/gen_vng.py`); Numba místo ručních AVX2 intrinsik |
| R8 plánování | `integration.py` | pool vláken po snímcích, opakovaně používané buffery, bez cache celých snímků |
| R9 GPU vylučování | `rejection_gpu.py` | CuPy nebo PyTorch (CUDA/MPS), třídění podél osy snímků, překryv CPU/GPU |

Odchylky: transformace je tuhá (rotace + posun) jako ve zprávě; skládání více
nocí do jednoho masteru (rovnice 12) zatím není. Fotometrie počítá posun `b`
pro každý kanál zvlášť. Kritérium HFR má spodní mez 2 % mediánu, aby velmi
stabilní sekvence nevyřazovaly snímky kvůli šumu měření.

## Testy

    python -m pytest tests -q                       # jednotkové testy proti referenčním implementacím
    python tests/synth.py data/synth40 40           # syntetická Seestar-like sekvence se známou pravdou
    python -m fast_engine stack -i data/synth40 -o out/master.fits
    python tests/evaluate.py data/synth40 out/master.fits out/master.json

## Naměřeno (vývojový stroj: 2 jádra Xeon 2,8 GHz, 7 GB RAM)

Syntetická Seestar-like sekvence 1920 × 1080, GRBG, 10 s, s rotací pole,
driftem, změnou průzračnosti, hot pixely, satelitní stopou, jedním
rozmazaným a jedním zamračeným snímkem (`tests/synth.py`).

| 160 snímků | Klasický engine 3.1 (star alignment, sigma, 2 procesy) | Fast Engine, Winsorized | Fast Engine, ESD |
|---|---|---|---|
| Celkem | 106,9 s | 58,7 s | 64,8 s |
| Použito snímků | 139 | 158 | 158 |
| Špička RAM | 3,95 GiB | 1,81 GiB | 1,82 GiB |
| Vyřazené vzorky | – | 1,21 % | 0,08 % |

Kvalita masteru proti známé pravdě (160 snímků, ESD): chyba registrace
≤ 0,061 px (medián 0,024 px), poloha hvězd RMS 0,011 px, R/G a B/G do 0,9 %, šum 0,078×
jednoho snímku (ideál 1/√158 = 0,080), satelitní stopa odstraněna
(zbytek 0,09 σ), FWHM 0,94× jednoho debayerovaného snímku.

Zrychlení roste s počtem snímků: klasický postup drží zarovnané snímky v RAM
(160 × 25 MB), Fast Engine jen jednu dlaždici. Na 12jádrovém stroji
a plné sadě Seestaru to dává hrubý odhad 2–3 min pro ~1 000 snímků
(Winsorized); změřené to zatím není.
