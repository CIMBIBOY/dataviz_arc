Czimber Márk – D1CU0N – Adatelemzés és adatvizualizáció mérnököknek – Házi feladat

# Mélységbecslő modellek diagnosztikai műszerfala: mennyit számít a kiértékelési illesztés?

Budapesti Műszaki és Gazdaságtudományi Egyetem, Villamosmérnöki és Informatikai Kar (BME VIK), 2026

**English summary.** An interactive, static HTML dashboard (`dashboard.html`) that compares five monocular depth models (Depth Anything V2 small/large, MoGe-2 small/large, MapAnything apache) on two TartanGround sequences (synthetic) and one CitrusFarm sequence (real, stereo pseudo-GT) under three alignment families (none, oracle on the GT, fit on simulated sparse sensors) and five sensor conditions. All numbers come from the result tables in `data/`; `scripts/build_dashboard.py` rebuilds the page from `data/` alone. Two parts of the shipped results cannot be reproduced exactly from public code (CitrusFarm sky masking, plane extraction); see [Korlátok](#9-korlátok).

## Tartalom

1. [Cél](#1-cél)
2. [Adatok](#2-adatok)
3. [Modellek](#3-modellek)
4. [Módszer](#4-módszer) (illesztések, szenzorfeltételek, metrikák)
5. [Kérdések és válaszok](#5-kérdések-és-válaszok) (Q1–Q6)
6. [Megtekintés](#6-megtekintés)
7. [Telepítés és reprodukálás](#7-telepítés-és-reprodukálás)
8. [Ellenőrzés](#8-ellenőrzés)
9. [Korlátok](#9-korlátok)
10. [Források és licencek](#10-források-és-licencek)
11. [A repó szerkezete](#11-a-repó-szerkezete)

A feladatleírás: [docs/HAZI_FELADAT_SPEC.md](docs/HAZI_FELADAT_SPEC.md); rövid módszertani leírás: [docs/modszertan.md](docs/modszertan.md).

## 1. Cél

Öt modern mélységbecslő modellt hasonlítok össze egy szintetikus (TartanGround) és egy valós, robottal felvett (CitrusFarm) adatkészleten. A modellek kimenete eltérő jellegű (relatív vagy metrikus), ezért a valós mélységhez (GT) csak valamilyen illesztéssel hasonlíthatók, és az illesztés megválasztása maga is befolyásolja az eredményt. Az elkészített műszerfal ezt a hatást és a hibák térbeli szerkezetét mutatja meg képkockánként, azonos képkockákon, felbontásban és maszkkal, hogy a modellek között csak a modell és az illesztés különbsége számítson.

## 2. Adatok

| Adatkészlet | Szekvencia | Környezet | Felhasznált képkockák | GT |
|---|---|---|---|---|
| TartanGround (Omni) | Ruins_P0005 | kültéri | 200 (az 1229-ből) | szimulált, pontos |
| TartanGround (Omni) | Supermarket_P0003 | beltéri | 200 (az 1114-ből) | szimulált, pontos |
| CitrusFarm | 03_13B_Jackal | kültéri | 200 (a 17072-ből) | ZED2i sztereó mélység (pszeudo-GT) |

A képkockák szekvenciánként egyenletes lépéssel választottak; a lista (`data/frames.json`) minden képkockánál megadja a nyers forrást (TartanGround: környezet/útvonal és képkockaszám; CitrusFarm: bag-fájl és a megtartott képkockák közti index).

**Előfeldolgozott másolat.** A közölt eredmények (`data/`) az adatkészletek egy előfeldolgozott másolatából készültek, nem közvetlenül a nyers fájlokból. A `src/depthdash/data.py` a nyilvános nyers formátumokat olvassa (TartanGround PNG + póz-szövegfájl; CitrusFarm ROS1 bag), és ugyanazokat a lépéseket végzi el (kivágás, átméretezés, érvényességi szűrés, a JPEG-tárolás utánzása). Ennek ellenőrzöttsége: [8. Ellenőrzés](#8-ellenőrzés); az eltérések: [9. Korlátok](#9-korlátok).

## 3. Modellek

| Kulcs | Modell | Kód | Súlyok |
|---|---|---|---|
| `da2_small` | Depth Anything V2 Small | hivatalos repó (`depth_anything_v2`) | `depth-anything/Depth-Anything-V2-Small` |
| `da2_large` | Depth Anything V2 Large | hivatalos repó | `depth-anything/Depth-Anything-V2-Large` |
| `moge2_small` | MoGe-2 ViT-S | `moge` csomag | `Ruicheng/moge-2-vits-normal` |
| `moge2_large` | MoGe-2 ViT-L | `moge` csomag | `Ruicheng/moge-2-vitl-normal` |
| `mapanything_apache` | MapAnything (Apache-licencű súlyok) | `mapanything` csomag | `facebook/map-anything-apache` |

A súlyok a Hugging Face Hubról töltődnek le; a közölt eredményekhez használt súlyfájlok SHA-256 lenyomata megegyezik a Hubon közzétettel. Beállítások: DA2 fp32-ben, 336×448-on; MoGe-2 az ismert látószöggel; MapAnything 518×392-es bemenettel, ismert intrinsics-szel, bf16-ban (részletek: `src/depthdash/models.py`).

## 4. Módszer

Az elemzési egység egy **képkocka × modell × illesztés (család, változat) × szenzorfeltétel (× kontroll)** eset (`data/table.parquet`, 35 400 sor). Minden sort a képkocka teljes érvényes GT-jén pontozom (0,01 m < GT ≤ 40 m); a szenzor csak az illesztést táplálja.

**Illesztések.** (i) nincs illesztés: nyers metrikus kimenet (DA2-nél nem értelmezhető, NA); (ii) oracle a teljes GT-re (felső korlát): DA2-nél képenkénti illesztés a diszparitás térben (affin legkisebb négyzetes, csak skála, Huber-IRLS), a metrikus modelleknél mediánskálázás; (iii) illesztés a ritka szenzorpontokra Huber-IRLS-sel (σ = 1,4826·MAD, c = 1,345·σ, 3 iteráció) ugyanabban a térben.

**Szenzorfeltételek.** Tiszta (az összes érvényes GT pixel), véletlen 10 % és 1 %, LiDAR-szerű (16 sor, zaj, kiesés, kiugrók), ToF-szerű (8×8 zóna, ≤ 4 m). Kontroll: a pontok ugyanazon szekvencia egy másik képkockájáról származnak.

**Metrikák.** AbsRel, δ1, mélységsávonkénti és 3×3 képrégiónkénti AbsRel, sík-eltérés hiba (a GT-ből RANSAC-kal kivont síkoktól), a MapAnything konfidenciája tizedenként, pixel-szintű hibahisztogramok. Pontos definíciók: [docs/modszertan.md](docs/modszertan.md).

## 5. Kérdések és válaszok

Röviden, állítással kezdve. A számok a `data/` táblázataiból jönnek (`python -m depthdash.report data` kiírja a teljes szöveget); AbsRel = átlagos relatív hiba, kisebb a jobb. Ha mást nem írok, „oracle” illesztéssel (a becslést a teljes valódi mélységre illesztem), felvételenként 200 képkockán.

**Q1. Számít-e az illesztés („alignment”)?** Igen, az illesztéstől függ, melyik modell a legjobb. A Ruins-on nyers kimenettel a MapAnything sokkal rosszabb a MoGe-2-large-nál (0,52 vs 0,24), „oracle” illesztés után a kettő egyforma (0,169 vs 0,171). A nyers, méterben adott kimenet a CitrusFarmon többszörösen téved (AbsRel 2,99–3,87).

**Q2. Szintetikus és valós adaton ugyanaz a legjobb?** Nem: a szintetikus TartanGround-on a MapAnything a legjobb (0,122), a valós CitrusFarmon a DA2-large (0,205). A CitrusFarm mélysége sztereóból becsült („pseudo-GT”), ezért az ottani kis különbségeket nem tekintem valódinak.

**Q3. Hol hibáznak a modellek?** A DA2 a távoli részeken hibázik sokat (Ruins, DA2-small: 0–2 m-en 0,099, 20–40 m-en 0,988), a méterben becslő modellek hibája egyenletesebb. A Ruins-on és a CitrusFarmon egészen közel viszont ezek rosszabbak (Ruins, 0–2 m: MapAnything 0,208, DA2-large 0,079).

**Q4. Jelzi-e a „confidence”, hol téved a modell?** Részben: a MapAnything legkevésbé magabiztos pixelein a hiba 0,254, a legmagabiztosabbakon 0,120. A magabiztos pixelek között viszont már nem tesz különbséget (a hiba a 6. tizedben a legkisebb). Csak a MapAnything ad „confidence”-t.

**Q5. Elég-e néhány szenzorpont?** Igen: a pontok 1 %-ából (kb. 1100 pont) illesztve a hiba alig változik (MapAnything medián 0,121 → 0,123). A nagyon kevés, csak közeli pontot adó ToF-szerű szenzor (kb. 24 pont) a DA2-t rontja (DA2-small 0,159 → 0,205); egy másik képkocka pontjaival a hiba 1,9–2,9-szeres.

**Q6. Segít-e, ha a MapAnything több képet kap?** Az első kép mélysége nem lesz jobb 8 képtől, a futásidő viszont kb. négyszeres (0,069 s → 0,266 s, memória 6,8 → 9,7 GiB). A 3D térkép csak a Supermarketen és csak megadott kamerapózzal (póz = a kamera pozíciója és iránya) lesz kimutathatóan pontosabb (−0,046 ± 0,020 m).

**Q7** (bónusz): nem készült el.

## 6. Megtekintés

A `dashboard.html` önálló fájl (a Plotly-könyvtárat és az adatokat is tartalmazza, ~32 MB): böngészőben megnyitva internetkapcsolat és számítás nélkül működik. Fülek: Q1–Q6, alapstatisztikák (describe()), korlátok, szöveges válaszok. Minden fülön az ábrák fölött vannak a saját választói (csak azt a fület változtatják). A lenti kapcsolt nézetnek saját felvétel-, képkocka- és illesztésválasztója van, és modellenként be-ki kapcsolható; a Q3/Q4 pontdiagramján egy pontra kattintva is odaugrik. Megmutatja a bemenetet, a GT-t, a modellek (nyers vagy illesztett) mélységét, a hibatérképet, a konfidenciát és egy 3D pontfelhőt.

## 7. Telepítés és reprodukálás

**A műszerfal újragenerálása a `data/` mappából** (GPU és adatkészlet nélkül, kb. fél perc):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python scripts/build_dashboard.py            # -> dashboard.html, data/describe.csv
pip install -e ".[test]" && pytest           # tesztek (a JavaScript-teszthez a gjs parancs kell, nélküle kimarad)
```

**A `data/` újraszámolása a nyers adatokból** (egy GPU):

```bash
pip install -e ".[compute]"                  # torch, opencv, rosbags, moge, mapanything (rögzített commitokkal)
git clone https://github.com/DepthAnything/Depth-Anything-V2 && git -C Depth-Anything-V2 checkout a561b84
export DEPTHDASH_DA2_REPO=$PWD/Depth-Anything-V2
export DEPTHDASH_TARTANGROUND=/út/a/TartanGround/gyökérhez       # <Környezet>/Data_omni/<Pxxxx>/...
export DEPTHDASH_CITRUSFARM=/út/a/CitrusFarm/gyökérhez           # 03_13B_Jackal/zed_*.bag
python scripts/compute.py    --out runs/main  # table, hist, calib, examples, nyers előrejelzések
python scripts/compute_q6.py --out runs/q6    # Q6 tábla és pontfelhő
```

A `runs/main` tartalma és a `runs/q6` fájljai (a `q6/` almappába) együtt adják a `data/` mappát; ezután `python scripts/build_dashboard.py --data <mappa>`. A `compute.py` a `data/frames.json` képkockáit dolgozza fel (ugyanazok a képkockák, mint a közölt eredményeknél). Füstteszt kevés képkockán: `--sequences citrus --limit 2 --models da2_small`. Minden útvonal parancssori argumentum vagy környezeti változó; a `scripts/job_example.sbatch` egy Slurm-példa helyőrzőkkel. A közölt futásban a modellek 600 képkockán kb. 5 percig futottak egy adatközponti GPU-n (`data/run_log.json`); a CitrusFarm bag-ek olvasása ehhez bag-enként kb. 45 s CPU-időt ad.

## 8. Ellenőrzés

- **Modellek nyilvános kóddal:** 12 képkockán újrafuttatva az illesztett eredmények legfeljebb 0,002 AbsRel-lel térnek el a közölttől (tűréshatár 0,005); a nyers kimenet legfeljebb 1,5 %-kal (félpontos számítás zaja).
- **CitrusFarm nyers bag-ből:** a betöltő bitre azonos képet ad; egy képkockán az illesztett sorok legfeljebb 0,0001 AbsRel-lel térnek el (a sík-eltérés kivétel, lásd 9. pont).
- **Q6:** egy ablakon újrafuttatva az AbsRel legfeljebb 0,0042-vel, a térképhiba legfeljebb 0,013 m-rel tér el.
- **Tesztek** (`tests/`): adatfájlok konzisztenciája, matematikai modulok, és a műszerfal JavaScript-kódja (a 3D nézetek a szekvenciaválasztót követik).

## 9. Korlátok

**Ami nyilvános kódból nem reprodukálható:**

1. **CitrusFarm égbolt-maszk.** Az előfeldolgozott másolatban a CitrusFarm érvényes GT-jéből az égbolt pixelei is ki voltak zárva, egy ebben a csomagban nem szereplő külső égbolt-maszkkal. A ZED sztereó mélység az égbolton is ad (hamis, távoli) értékeket, ezért ez a lépés nagy hatású: 4 ellenőrzött képkockán a nyilvános betöltő 2–26 %-kal több érvényes pixelt ad, és az oracle AbsRel modelltől és képkockától függően közel változatlan és többszörös között alakul (pl. DA2-large az első képkockán: 0,141 → 0,727). A közölt CitrusFarm-számok tehát csak ezzel a maszkkal érvényesek. A `compute.py --extra-invalid` kapcsolóval egy külső maszk megadható, de a maszkok nincsenek a repóban.
2. **Sík-eltérés hiba (`plane_dev_m`).** A GT-síkok RANSAC-kivonása itt önálló implementáció azonos paraméterekkel (≤ 10 m, ≤ 4 sík, 5 cm, ≥ 1500 pixel), de más mintavétellel; más síkokat talál, ezért az érték képkockánként jelentősen eltérhet (az ellenőrzött CitrusFarm-képkockán pl. DA2-small, oracle: 0,728 → 0,427 m). A közölt oszlop a korábbi implementációval készült.
3. **TartanGround nyers betöltő.** A nyers TartanGround fájlok nem álltak rendelkezésre, ezért a `TartanGroundTrajectory` betöltőt nem lehetett az előfeldolgozott másolattal összevetni; a nyilvános formátumleírás és az előfeldolgozás ismert lépései szerint készült (640 → 448 Lanczos, kétszeres JPEG q95, legközelebbi szomszéd mélység, 0,1–100 m). A TartanGround modell-ellenőrzés (8. pont) az előfeldolgozott bemeneteken történt.
4. **Nyers metrikus kimenet:** újraszámolva legfeljebb 1,5 % relatív eltéréssel egyezik (félpontos numerika). Az idő- és memóriaértékek (Q6) eszközfüggők.

**A mérés korlátai** (a műszerfal Korlátok fülének összefoglalója):

- A CitrusFarm GT sztereó pszeudo-GT: a közeli modelleket nem rangsorolja megbízhatóan; a nyers metrikus kimenet ott többszörösen túl távoli (skálahiba, a pszeudo-GT/intrinsics ellentmondás nem oldott fel).
- Szekvenciánként 200 egyenletesen választott képkocka, három szekvencia; a két TartanGround szekvencia (egy kültéri, egy beltéri) nem reprezentálja a 63 környezetet. A szomszédos képkockák korreláltak, ezért a ±SE alsó becslés.
- Az oracle sorok a GT-ből illesztenek: felső korlátok, nem robotképességek. A „tiszta” ritka feltétel a teljes érvényes GT-ből illeszt; a DA2 tiszta sora azonos az oracle Huber sorral (a statisztikákból kihagyva).
- Egy modellhívás képkockánként; a MapAnything (a Q6 kivételével) egynézetes, ismert intrinsics, 518×392 bemenet. Kiértékelési felbontás 448×336 (középső kivágás), tartomány 0,01–40 m.
- A szenzorfeltételek szimuláltak (GT-ből, zajjal és kiugrókkal). A ToF-szerű feltétel kevés pontot ad (mediánban 20/22/28 pont a Ruins-on/Supermarketen/CitrusFarmon); a Ruins egy képkockáján (#188) 0 pontot, ott a ToF-szerű ritka sorok NA-k.
- A medián páros elemszámnál az alsó középső elem (torch.median); ez az oracle mediánskálázásnál legfeljebb ~1,4·10⁻⁴ AbsRel eltérést ad.
- Az illesztett diszparitás alsó korlátja 1/100 m (a korlátra eső pixelek aránya a `clamp_share` oszlopban).
- Konfidenciát csak a MapAnything ad (a MoGe-2 csak érvényességi maszkot), és az nem valószínűség; a Q4 egy modellre vonatkozik.
- Q6: csak a két TartanGround szekvencia (a CitrusFarmhoz nincs GT póz), szekvenciánként 10 ablak; a GT pózok pontosak, ezért a „pózzal” beállítás felső korlát; a térképmetrika pixelmintán számol; az idő és a memória a mérő GPU-ra érvényes; a többnézetes előrejelzések nincsenek mentve.
- A Q7 (bónusz) kimaradt.

## 10. Források és licencek

**Erőforrás és jogok.** A számításokat a Komondor HPC GPU-szuperszámítógépen futtattam, a SatiNav Robotics Kft. céges keretei között. A munkát én készítettem, a jogokat a SatiNav Robotics Kft.-re ruháztam át: a nyilvános források (lásd a táblázatot) a saját licencük szerint nyilvánosak maradnak, minden más a SatiNav Robotics Kft. tulajdona (© 2026 SatiNav Robotics Kft.).

A licenceket a hivatalos repókból és modellkártyákból ellenőriztem (2026. december).

| Forrás | Hivatkozás | Licenc |
|---|---|---|
| TartanGround adatkészlet | https://tartanair.org/tartanground.html | A TartanGround oldala külön licencet nem nevez meg; a tartanair.org (amelyen keresztül az adatkészlet elérhető) a TartanAir V2 adatkészletre CC BY 4.0-t, az eszközkészletre MIT licencet ad meg. |
| CitrusFarm adatkészlet | https://github.com/UCR-Robotics/Citrus-Farm-Dataset | CC BY-SA 4.0 |
| Depth Anything V2 kód | https://github.com/DepthAnything/Depth-Anything-V2 | Apache-2.0 |
| Depth-Anything-V2-Small súlyok | https://huggingface.co/depth-anything/Depth-Anything-V2-Small | Apache-2.0 |
| Depth-Anything-V2-Large súlyok | https://huggingface.co/depth-anything/Depth-Anything-V2-Large | CC BY-NC 4.0 (nem kereskedelmi) |
| MoGe kód | https://github.com/microsoft/MoGe | MIT (a `moge/model/modules/dinov2` rész Apache-2.0) |
| MoGe-2 súlyok | https://huggingface.co/Ruicheng/moge-2-vits-normal, https://huggingface.co/Ruicheng/moge-2-vitl-normal | MIT |
| MapAnything kód | https://github.com/facebookresearch/map-anything | Apache-2.0 |
| MapAnything súlyok (apache) | https://huggingface.co/facebook/map-anything-apache | Apache-2.0 |
| Plotly.js (a `dashboard.html`-be ágyazva) | https://github.com/plotly/plotly.js | MIT |

A modellsúlyokat a repó nem tartalmazza. A `data/` és a `dashboard.html` az adatkészletekből származtatott képeket és mélységtérképeket tartalmaz; ezekre az adatkészletek licence vonatkozik (a CitrusFarmból származtatott részek CC BY-SA 4.0 alatt). Részletek: [LICENSE](LICENSE).

## 11. A repó szerkezete

```
src/depthdash/      a csomag: constants, data, models, sensors, align, planes, metrics, q6, report, dashboard (+ HTML-sablon)
scripts/            compute.py (fő számítás), compute_q6.py (Q6), build_dashboard.py, job_example.sbatch
data/               közölt eredmények: table/hist/calib.parquet, err_edges.npy, examples.npz, frames.json,
                    k_seq.json, describe.csv, run_log.json, q6/ (q6_table.parquet, q6_cloud.npz, q6_log.json)
docs/               feladatspecifikáció és módszertani összefoglaló
tests/              adat-, matematikai és műszerfal-tesztek
dashboard.html      a kész műszerfal
```
