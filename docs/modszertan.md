# Módszertani összefoglaló

Ez a dokumentum a számítás lépéseit foglalja össze; a feladat leírása a [HAZI_FELADAT_SPEC.md](HAZI_FELADAT_SPEC.md)-ben, a kód a `src/depthdash/` csomagban van (modulonként a docstring a pontos definíció).

## 1. Képkockák és maszk

- Szekvenciánként 200 egyenletes lépéssel választott képkocka (`data/frames.json`, a lista hash-e a műszerfal Korlátok fülén). A lista minden modellnél azonos.
- Kiértékelési felbontás: 336×448 (H×W), 4:3 középső kivágás. TartanGround: 640×640 → 448×448 átméretezés, majd kivágás (f = 224 px). CitrusFarm: 1280×720 → 960×720 középső kivágás → 448×336 (`data.py`).
- Értékelési maszk: érvényes GT és 0,01 m < GT ≤ 40 m. Minden sort a képkocka **teljes** érvényes GT-jén pontozom; a ritka szenzor csak az illesztés paramétereit adja.

## 2. Modellek

Minden modell egyszer fut képkockánként, ugyanazon a bemeneten (`models.py`):

| Modell | Kimenet | Futtatás |
|---|---|---|
| DA2-small, DA2-large | affin-invariáns diszparitás | hivatalos kód, fp32, 336×448 |
| MoGe-2-small, MoGe-2-large | metrikus mélység | `infer()`, ismert vízszintes látószög K-ból, `apply_mask=False` |
| MapAnything (apache) | metrikus mélység + konfidencia | 518×392 bemenet, K tengelyenként skálázva, bf16, maszkok kikapcsolva |

## 3. Illesztések (`align.py`)

| Család | DA2 (diszparitás tér, cél: 1/GT) | MoGe-2, MapAnything (mélység tér) |
|---|---|---|
| nincs (`none`) | – (a nyers kimenet nem mélység) | nyers metrikus kimenet |
| oracle (`oracle`, teljes GT) | `affine_ls`: a·d + b legkisebb négyzetes; `scale_only`: a·d; `huber`: Huber-IRLS | `median_scale`: s = med(GT) / med(z) |
| ritka (`sparse`, szenzorpontok) | Huber-IRLS affin a szenzorpontokon | Huber-IRLS skála a szenzorpontokon (kezdés: mediánarány) |

Huber-IRLS: σ = 1,4826·MAD a reziduumokból, c = 1,345·σ, 3 iteráció, a legkisebb négyzetes megoldásból indítva. Az illesztett diszparitás alsó korlátja 1/100 m (a korlátra eső pixelek aránya: `clamp_share`). A medián páros elemszámnál az alsó középső elem.

## 4. Szenzorfeltételek (`sensors.py`)

| Feltétel | Mintázat |
|---|---|
| `clean` | az összes érvényes GT pixel (az illesztés felső korlátja) |
| `random10`, `random1` | az érvényes pixelek véletlen 10 %-a, ill. 1 %-a |
| `lidar16` | 16 vízszintes sor, minden 2. pixel, 2 % szorzó zaj, 10 % kiesés, 5 % kiugró (×0,3–3,0) |
| `tof8` | 8×8 zóna, zónánként egy medián távolság a zóna közepén, ≤ 4 m, 5 % zaj; < 20 % érvényes pixelű zóna üres |

A minták képkockánként determinisztikusak (mag: 20000 + a képkocka indexe a teljes listában). **Kontroll** (`control = 1`): ugyanaz a feltétel, de a szenzorpontok ugyanazon szekvencia egy másik képkockájáról származnak (listapozíció + 100, ciklikusan); a pontozás a saját képkockán történik.

## 5. Mérőszámok (`metrics.py`, `planes.py`)

- **AbsRel** = átlag |z − g| / g; **δ1** = a pixelek aránya, ahol max(z/g, g/z) < 1,25.
- Mélységsávok (0–2, 2–5, 5–10, 10–20, 20–40 m; legalább 200 pixel) és 3×3 képrégió (legalább 500 pixel) szerinti AbsRel.
- **Sík-eltérés hiba**: a GT-ből szekvenciális RANSAC-kal kivont síkok (≤ 10 m medián távolság, legfeljebb 4 sík, 5 cm küszöb, legalább 1500 pixel); síkonként a becsült 3D pontok RMS távolsága a GT-síktól, ezek mediánja.
- **Konfidencia** (csak MapAnything): képkockánként tizedekre bontott pixelek, tizedenként átlagos konfidencia és AbsRel (`calib.parquet`).
- Pixel-szintű AbsRel hisztogramok (61 logaritmikus határ, `err_edges.npy`) az eloszlásfüggvényekhez.

## 6. Statisztika (`report.py`)

- Szekvencia × modell átlagok és mediánok a képkockánkénti értékekből; Kendall-τ a rangsorok között.
- Páros modellkülönbségek: mozgó blokkos bootstrap (10 egymást követő listaelem, 2000 újramintavétel, 95 % intervallum), mert a szomszédos képkockák korreláltak; mellette a képkockánkénti SE.
- Q6: páros ablakkülönbségek átlaga ± SE; „kimutatható”, ha |átlag| ≥ 2 SE (többszörös összehasonlításra nem korrigált).

## 7. Q6 (`q6.py`)

MapAnything V ∈ {1, 2, 4, 8} egymást követő listaelemen, GT pózzal és anélkül, a két TartanGround szekvencián, szekvenciánként 10 ablakon. Pontszám: a referencia nézet (az ablak első képkockája) mélysége oracle mediánskálázással; térképminőség: nézetenként 1500 véletlen érvényes pixel 3D pontjai, pontosság (becsült → legközelebbi GT pont) és teljesség (GT → becsült), 5 m-nél levágva, F-pontszám 10 cm-nél; idő (CUDA-szinkronizált, bemelegítő hívás nélkül) és csúcs GPU-memória.
