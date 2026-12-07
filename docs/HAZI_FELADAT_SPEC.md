# Mélységbecslő modellek diagnosztikai műszerfala, avagy mennyit számít a kiértékelési illesztés?

Budapesti Műszaki és Gazdaságtudományi Egyetem
Villamosmérnöki és Informatikai Kar
Távközlési és Mesterséges Intelligencia Tanszék
Adattudomány és mesterséges intelligencia Főspecializáció

**Adatelemzés és adatvizualizáció mérnököknek**
**Házi feladat specifikáció**

| | |
|---|---|
| Hallgató | Czimber Márk (Neptun-kód: D1CU0N) |
| Tárgyfelelős | Gönczy László, Tanszékvezető, docens, Méréstechnika és Információs Rendszerek Tanszék |
| Dátum | 2026. október 26. |

## 1. Cél

Öt modern mélységbecslő modellt hasonlítok össze egy szintetikus és egy valós robottal készített adatkészleten. A modellek kimenete eltérő jellegű (relatív vagy metrikus), ezért a valós mélységhez (GT) más-más illesztéssel hasonlíthatók. A kiértékelési módszer megválasztása így maga is befolyásolja az eredményt. A munka egy interaktív HTML műszerfal, amely ezt a hatást és a modellek hibáinak térbeli szerkezetét mutatja meg.

## 2. Kiválasztott adatkészletek

A két adatkészletet nem kapcsolom össze, csak az eredményeiket hasonlítom össze.

| | TartanGround (szintetikus) | CitrusFarm (valós) |
|---|---|---|
| Forrás | https://tartanair.org/tartanground.html | https://github.com/UCR-Robotics/Citrus-Farm-Dataset |
| Tartalom | 63 környezet, 878 útvonal, kb. 1,44 M minta, RGB 640×640, 10 Hz, pontos mélység és 6-DoF póz | 7 szekvencia három citrusültetvényen, 1,7 óra, 7,5 km; sztereó RGB és mélység, LiDAR, IMU, GPS-RTK; felvétel: 2023 nyara (UC Riverside) |
| GT jellege | pontos (szimulált) | pszeudo-GT: sztereó mélység, a közeli modelleket nem képes megbízhatóan rangsorolni |
| Licenc | CC-BY 4.0 | CC BY-SA 4.0 |
| Méret | kb. 16 TB (teljes) | 1,3 TB (teljes) |

Mindkét adatkészlet nyilvános (csatolt hivatkozással). A felhasznált rész három szekvencia:

| Adatkészlet | Szekvencia | Környezet | Képkocka |
|---|---|---|---|
| TartanGround (Omni) | Ruins_P0005 | kültéri | 1229 |
| TartanGround (Omni) | Supermarket_P0003 | beltéri | 1114 |
| CitrusFarm | 03_13B_Jackal | kültéri | 17072 |

Modellek (5): Depth Anything V2 (small, large), MoGe-2 (small, large), MapAnything (Apache licenc).

Szenzorfeltételek: (a) tiszta GT (szintetikus; valós pszeudo-GT), (b) ritkított GT: véletlen 10% és 1%, (c) LiDAR-szerű (16 sugár, zaj, kiugrók), (d) ToF-szerű (kis felbontású, több zónás, korlátos hatótávolság). A (b)–(d) feltételeket mindkét adatkészleten előállítom.

Illesztési módszerek. A modellek kimenete különböző térben él, ezért nincs egyetlen közös illesztés. Modellenként a kimenet természetéhez illő illesztést használom, három családban: (i) nincs illesztés (nyers metrikus kimenet, csak a metrikus modelleknél); (ii) oracle illesztés a GT-re, ami felső korlát, mert a robot nem ismeri a GT-t; (iii) illesztés a ritka szenzorpontokra, amit egy robot valóban megtehet. A (ii) és (iii) családban ugyanazt a modellenkénti teret használom, de a (iii)-ban a paramétereket csak a ritka szenzorpontokból becslem (Huber-IRLS illesztéssel). A (ii) család pontos módszere modellenként:

| Modell | Kimenet jellege | Illesztés (oracle, a GT-re) |
|---|---|---|
| DA2 (small, large) | relatív, affin-invariáns (SSI) inverz mélység | Képenként skála és eltolás, zárt alakú legkisebb négyzetes illesztés az inverz mélység (diszparitás) térben (MiDaS-féle). Mellette csak skála, és Huber-IRLS robusztus változat (medián/MAD szórás, c= 1,345 σ, 3 iteráció). A nyers kimenet csak szemléltetés. |
| MoGe-2 (small, large) | metrikus, ismert látószöggel (a látószög a GT belső paramétereiből) | Két olvasat: nyers metrikus kimenet, és képenkénti mediánskálázás, r= med(becslés)/med(GT), a becslést r-rel osztva. Pontozás csak a közös GT-maszkokon. |
| MapAnything | metrikus; a globális skálatényezőt a modell log térben jósolja | Nyers metrikus kimenet, és képenkénti mediánskálázás mélységben: z· med(GT)/med(z). |

## 3. Alapvető statisztikai kiértékelés

Az elemzési egység egy képkocka-modell-illesztés-feltétel eset.

| Numerikus változó | Tartomány | Jelentés |
|---|---|---|
| AbsRel | ≥ 0 | átlagos relatív mélységhiba (kisebb a jobb) |
| δ1 | [0,1] | a pixelek aránya, ahol a hibaarány <1,25 |
| Sík-eltérés hiba (medián) | ≥ 0, m | a becsült 3D pontok eltérése a GT-ből kinyert síkoktól |
| Átlagos konfidencia | modellfüggő | csak ahol a modell ad konfidenciát, egyébként NA |
| GT medián mélység | >0, m | a jelenet jellemzője |
| Érvényes pixelarány | [0,1] | az érvényes GT pixelek aránya |
| Ritka pontsűrűség | [0,1] | a szenzorfeltétel paramétere |

| Felsorolt változó | Különböző értékek | Megjegyzés |
|---|---|---|
| Adatkészlet | 2 | nem rendezett |
| Szekvencia | 3 | nem rendezett |
| Környezet | 2 | beltér, kültér; nem rendezett |
| Modell | 5 | nem rendezett |
| Illesztés | 3 család | nem rendezett |
| Szenzorfeltétel | 5 | tiszta, 10%, 1%, LiDAR-szerű, ToF-szerű; nem rendezett |

A numerikus változókra a minimum, maximum, átlag, Q1–Q3, szórás és az üres (NA) értékek aránya a próbafutásból készül (describe() és ydata-profiling), és a végleges leadásban táblázatban szerepel. NA forrásai: relatív modell nyers kimenete (nem értelmezhető), érvénytelen GT pixelek, a sztereó pszeudo-GT lyukai, konfidenciát nem adó modellek.

## 4. Kérdések

1. Illesztés-érzékenység: mennyit változik a modellek rangsora az illesztéstől? Melyik illesztés melyik modellnél nem működik? (rangsor-váltó ábra)
2. Szintetikus és valós: ugyanaz-e a rangsor TartanGround-on és CitrusFarmon, a pszeudo-GT korlátját figyelembe véve? (eloszlások egymás mellett)
3. Hol van a hiba? mélységtartomány, képrégió és szekvencia szerint. (hibatérképek, eloszlásfüggvények)
4. Megbízhatóság: jelzi-e a konfidencia a hibát, ahol a modell ad ilyet? (kalibrációs görbe)
5. Szenzorrobusztusság: hogyan romlik a hiba ritkításra, LiDAR- és ToF-szerű mintázatra? Kontroll: egy másik képkocka pontjai.
6. Többnézetes térkép és költség (MapAnything): a fuzionált 3D térkép minősége a nézetek számától és a pózoktól, a memória- és időigény az ablakmérettől.
7. Bónusz, DA2-small tanítás: a Hesse-mátrix helyi görbületének (domináns sajátérték) alakulása a tanítás elején különböző tanulási rátáknál és batch-méreteknél, a break-even pont jelölésével, és kapcsolata a végső hibával.

## 5. Vizualizáció és technológia

Egy interaktív, statikus HTML műszerfal, kérdésenként egy fülön. Plotly grafikonok és egy 3D pontfelhő-nézegető. Interaktív elemek: adatkészlet-, modell-, illesztés- és szenzorválasztó, képkocka-csúszka, összekapcsolt nézetek (egy pontra kattintva megjelenik a bemenet, a becslés, a hibatérkép és a konfidencia). Az adatokat előre kiszámítom (GPU-szerveren), a műszerfalhoz nem kell számítási kapacitás.

Meglévő elemzésektől való eltérés. A modellek cikkei egyetlen illesztési protokollt használnak és táblázatot közölnek. A munka új eleme a képkockánkénti és térbeli nézet és az illesztések összehasonlítása. Az összehasonlítások azonos képkockákon, felbontásban és maszkkal készülnek, hogy a modellek között csak az illesztés és a modell különbsége számítson.
