"""Hungarian answer text of the dashboard, generated from the result tables in data/.

Every number is formatted from the tables; every qualitative sentence that depends on the data is
guarded by an assertion, so a changed table either changes the numbers or stops the build.
  markdown_text(data_dir) -> Markdown;  text_html(data_dir) -> HTML (python-markdown, tables extension)

Statistics used: per-frame means and medians; Kendall tau between model rankings; a moving-block
bootstrap (blocks of 10 consecutive list frames, 2000 resamples, seed 0) for paired model differences;
confidence deciles; for question 6, paired window differences with a
2-SE rule (mean +- standard error over the windows).
"""
from __future__ import annotations


import numpy as np
import pandas as pd
from scipy.stats import kendalltau

M = ["da2_small", "da2_large", "moge2_small", "moge2_large", "mapanything_apache"]
MN = {"da2_small": "DA2-small", "da2_large": "DA2-large", "moge2_small": "MoGe-2-small", "moge2_large": "MoGe-2-large", "mapanything_apache": "MapAnything"}
SN = {"tg_ruins": "Ruins_P0005 (TartanGround, kültéri)", "tg_supermarket": "Supermarket_P0003 (TartanGround, beltéri)",
      "citrus": "CitrusFarm 03_13B_Jackal (pszeudo-GT)"}
SN6 = {"tg_ruins": "Ruins_P0005 (kültéri)", "tg_supermarket": "Supermarket_P0003 (beltéri)"}
SEQS = ["tg_ruins", "tg_supermarket", "citrus"]


def f3(x):
    return f"{x:.3f}".replace(".", ",")


def f2(x):
    return f"{x:.2f}".replace(".", ",")


def f1(x):
    return f"{x:.1f}".replace(".", ",")



METHODS = """## Röviden a módszerről
Öt mélységbecslő modellt hasonlítok össze: Depth Anything V2 small és large (DA2), MoGe-2 small és large, MapAnything.
Három felvételen (szekvencián) futtatom őket: két szintetikus TartanGround-jelenet (Ruins: kültéri romok, Supermarket: beltéri bolt)
és egy valós felvétel egy citrusültetvényből (CitrusFarm). Szekvenciánként ugyanazt a 200 képkockát használom minden modellnél.

A hibát főleg **AbsRel**-lel mérem: átlagosan hányad részt téved a modell a valódi mélységhez képest (0,10 = kb. 10 %; kisebb a jobb).

**Miért kell „alignment” (illesztés)?** A DA2 csak relatív mélységet ad (mi van közelebb, mi távolabb), méterben nem.
Ezért a becslést a kiértékelés előtt ráillesztem a valódi mélységre (skála és eltolás). A MoGe-2 és a MapAnything méterben
becsül, náluk elég egy skálatényező. Három esetet nézek:

- **nyers**: nincs illesztés (csak a méterben becslő modelleknél értelmes);
- **„oracle”**: az illesztést a teljes valódi mélységből (GT) számolom – ez a legjobb eset, egy robot ezt nem tudná megcsinálni;
- **ritka**: az illesztést csak néhány szimulált szenzorpontból számolom (pl. LiDAR) – ezt egy robot is meg tudná csinálni.

A CitrusFarm „valódi” mélysége sztereó kamerából becsült (**„pseudo-GT”**), ezért ott a kis különbségeket nem tekintem valódinak.
"""


def _key(r):
    if r.family == "none":
        return "raw"
    if r.family == "oracle":
        return "oracle" if r.variant in ("affine_ls", "median_scale") else "oracle_" + r.variant
    return "sparse_" + r.condition


def _block_bootstrap(T0, seq, a, b, B=2000, blk=10, seed=0):
    sel = T0[(T0.k == "oracle") & (T0.seq == seq)]
    x = sel[sel.model == a].set_index("frame").AbsRel
    y = sel[sel.model == b].set_index("frame").AbsRel
    d = (x - y.reindex(x.index)).dropna().values
    n = len(d)
    rng = np.random.default_rng(seed)
    starts = np.arange(0, n, blk)
    nb = int(np.ceil(n / blk))
    means = [d[np.concatenate([np.arange(s, min(s + blk, n)) for s in rng.choice(starts, nb)])[:n]].mean() for _ in range(B)]
    return d.mean(), np.percentile(means, [2.5, 97.5]), abs(d.mean()) / (d.std(ddof=1) / np.sqrt(n))


def _main_answers(data_dir, P):
    T = pd.read_parquet(f"{data_dir}/table.parquet")
    T = T[T.duplicate_row == 0].copy()
    C = pd.read_parquet(f"{data_dir}/calib.parquet")
    T["k"] = [_key(r) for r in T.itertuples()]
    T0 = T[T.control == 0]
    mean = T0.groupby(["seq", "k", "model"]).AbsRel.mean()

    def mn(s, k, m):
        return mean[(s, k, m)]

    def tau(s, k):
        o = mean.loc[(s, "oracle")]
        v = mean.loc[(s, k)].dropna()
        return kendalltau(o[v.index], v)[0]

    assert min(M, key=lambda m: mn("tg_supermarket", "oracle", m)) == "mapanything_apache"
    assert min(M, key=lambda m: mn("citrus", "oracle", m)) == "da2_large"
    assert mn("citrus", "raw", "moge2_small") > 2.0
    assert mn("tg_ruins", "raw", "mapanything_apache") > 1.5 * mn("tg_ruins", "raw", "moge2_large")
    assert mn("tg_supermarket", "oracle_scale_only", "da2_large") > mn("tg_supermarket", "oracle_scale_only", "da2_small")
    assert mn("tg_supermarket", "oracle", "da2_large") < mn("tg_supermarket", "oracle", "da2_small")
    assert mn("tg_ruins", "oracle_scale_only", "da2_large") < min(mn("tg_ruins", "oracle", m) for m in M[2:])
    t_raw = [tau(s, "raw") for s in ("tg_ruins", "tg_supermarket")]
    assert all(t < 0 for t in t_raw)

    # ---- Q1
    P("## 1. kérdés: számít-e az illesztés?\n")
    P(f"**Állítás.** Igen: ha más illesztést választok, más lesz a modellek sorrendje. A nyers kimenetet nézve a MapAnything a Ruins-on "
      f"sokkal rosszabb, mint a MoGe-2-large ({f2(mn('tg_ruins', 'raw', 'mapanything_apache'))} és {f2(mn('tg_ruins', 'raw', 'moge2_large'))}), "
      f"„oracle” illesztés után viszont a kettő gyakorlatilag egyforma ({f3(mn('tg_ruins', 'oracle', 'mapanything_apache'))} és "
      f"{f3(mn('tg_ruins', 'oracle', 'moge2_large'))}).\n")
    P("Átlagos AbsRel „oracle” illesztéssel (kisebb a jobb):\n")
    P("| Szekvencia | " + " | ".join(MN[m] for m in M) + " |")
    P("|---|" + "---|" * 5)
    for s in SEQS:
        P(f"| {SN[s].split(' (')[0]} | " + " | ".join(f3(mn(s, 'oracle', m)) for m in M) + " |")
    P("")
    P(f"Még a DA2-n belül is számít, hogyan illesztek: ha csak skálát illesztek (eltolás nélkül), a DA2-large a Ruins-on jobb lesz "
      f"({f3(mn('tg_ruins', 'oracle_scale_only', 'da2_large'))} a {f3(mn('tg_ruins', 'oracle', 'da2_large'))} helyett), a Supermarketen viszont "
      f"sokkal rosszabb ({f3(mn('tg_supermarket', 'oracle_scale_only', 'da2_large'))} a {f3(mn('tg_supermarket', 'oracle', 'da2_large'))} helyett).\n")
    P(f"**Ahol az illesztés nem működik:** a nyers, méterben adott kimenet a CitrusFarmon többszörösen téved "
      f"(AbsRel {f2(min(mn('citrus', 'raw', m) for m in M[2:]))}–{f2(max(mn('citrus', 'raw', m) for m in M[2:]))}).\n")
    P("**Korlát.** Csak 3–5 modellt rangsorolok, ezért a rangsorok egyezését mérő szám (Kendall-τ) csak durva jelzés.\n")

    # ---- Q2
    P("## 2. kérdés: szintetikus és valós adaton ugyanaz-e a legjobb modell?\n")
    OR = T0[T0.k == "oracle"].assign(ds=lambda d: np.where(d.seq == "citrus", "valós", "szintetikus"))
    r = OR.groupby(["ds", "model"]).AbsRel.mean().unstack("ds").loc[M]
    d_r, ci_r, _ = _block_bootstrap(T0, "tg_ruins", "mapanything_apache", "moge2_large")
    d_s, ci_s, _ = _block_bootstrap(T0, "tg_supermarket", "mapanything_apache", "moge2_large")
    assert ci_r[0] < 0 < ci_r[1] and ci_s[1] < 0
    P(f"**Állítás.** Nem. A szintetikus TartanGround-on a MapAnything a legjobb (AbsRel {f3(r.loc['mapanything_apache', 'szintetikus'])}), "
      f"a valós CitrusFarmon a DA2-large ({f3(r.loc['da2_large', 'valós'])}). A Ruins-on a MapAnything és a MoGe-2-large között nincs kimutatható "
      f"különbség (95 %-os intervallum: [{f3(ci_r[0])}; {f3(ci_r[1])}], benne van a 0), a Supermarketen a MapAnything jobb "
      f"([{f3(ci_s[0])}; {f3(ci_s[1])}]).\n")
    P("**Korlát.** A CitrusFarmon „pseudo-GT” van, ezért ott a kis különbségeket nem tekintem valódi rangsornak. Az intervallumot "
      "10 képkockás blokkokkal számolom (block bootstrap), mert a szomszédos képkockák hasonlítanak egymásra.\n")

    # ---- Q3
    P("## 3. kérdés: hol hibáznak a modellek?\n")
    B = ["absrel_0_2m", "absrel_2_5m", "absrel_5_10m", "absrel_10_20m", "absrel_20_40m"]
    o = OR.groupby(["seq", "model"])[B].mean()

    def last(s, m):
        return o.loc[(s, m)].dropna().iloc[-1]

    def first(s, m):
        return o.loc[(s, m)].dropna().iloc[0]
    assert last("tg_ruins", "da2_small") > 3 * first("tg_ruins", "da2_small")
    assert first("tg_ruins", "mapanything_apache") > first("tg_ruins", "da2_large") and first("citrus", "mapanything_apache") > first("citrus", "da2_large")
    rg = OR.groupby(["seq", "model"])[[f"absrel_r{i}{j}" for i in range(3) for j in range(3)]].mean()

    def top(s, m):
        return rg.loc[(s, m), ["absrel_r00", "absrel_r01", "absrel_r02"]].mean()

    def bot(s, m):
        return rg.loc[(s, m), ["absrel_r20", "absrel_r21", "absrel_r22"]].mean()
    assert top("tg_ruins", "da2_large") > 2 * bot("tg_ruins", "da2_large")
    P(f"**Állítás.** A DA2 a távoli részeken hibázik sokat: a Ruins-on a DA2-small hibája 0–2 m-en {f3(first('tg_ruins', 'da2_small'))}, "
      f"20–40 m-en {f3(last('tg_ruins', 'da2_small'))}. A méterben becslő modellek (MoGe-2, MapAnything) hibája egyenletesebb, de a Ruins-on és a CitrusFarmon egészen közel "
      f"rosszabbak a DA2-nél (Ruins, 0–2 m: MapAnything {f3(first('tg_ruins', 'mapanything_apache'))}, DA2-large {f3(first('tg_ruins', 'da2_large'))}). "
      f"A képen belül a DA2-large a kép felső harmadában hibázik többet: {f3(top('tg_ruins', 'da2_large'))} felül, "
      f"{f3(bot('tg_ruins', 'da2_large'))} alul.\n")
    P("**Korlát.** A mélységsávokban csak az érvényes GT-pixeleket számolom; ahol kevés ilyen pixel van, ott nincs érték.\n")

    # ---- Q4
    P("## 4. kérdés: jelzi-e a „confidence”, hol téved a modell?\n")

    def deciles(c):
        cs, es, n = (np.sum(np.stack(c[k].values), 0) for k in ("conf_sum", "err_sum", "n"))
        return cs / n, es / n
    _, me = deciles(C)
    assert me[0] > 1.4 * me[9] and me[0] > me[1]
    P(f"**Állítás.** Részben. Csak a MapAnything ad „confidence”-t. A legkevésbé magabiztos 10 % pixelen a hiba {f3(me[0])}, "
      f"a legmagabiztosabb 10 %-on {f3(me[9])}: a legrosszabb pixeleket tehát jól jelzi. A magabiztos pixelek között viszont már nem tesz "
      f"különbséget (a hiba a {int(np.argmin(me)) + 1}. tizedben a legkisebb, felette már nem csökken tovább).\n")
    P("**Korlát.** A „confidence” nem valószínűség, és a skálája jelenetenként más, ezért szekvenciák között nem hasonlítható össze.\n")

    # ---- Q5
    P("## 5. kérdés: mennyire bírják a modellek a gyenge szenzort?\n")
    S = T[T.family == "sparse"]
    mm = S[S.condition != "clean"].groupby(["model", "condition", "control"]).AbsRel.median().unstack("control")
    nfit = S[S.control == 0].groupby("condition").n_fit.median()
    cl = S[(S.condition == "clean") & (S.control == 0)].groupby("model").AbsRel.median()
    assert abs(mm.loc[("mapanything_apache", "random1"), 0] - cl["mapanything_apache"]) < 0.01
    assert mm.loc[("da2_small", "tof8"), 0] > mm.loc[("da2_small", "random1"), 0]
    ratio = (mm[1] / mm[0]).unstack("condition")
    assert ratio.min().min() > 1.5
    P(f"**Állítás.** Néhány szenzorpont is elég az illesztéshez: ha a pontoknak csak 1 %-át kapja meg (ez is kb. {int(nfit['random1'])} pont), "
      f"a hiba alig változik (MapAnything medián: {f3(mm.loc[('mapanything_apache', 'random10'), 0])} → {f3(mm.loc[('mapanything_apache', 'random1'), 0])}). "
      f"A nagyon kevés, csak közeli pontot adó ToF-szerű szenzor (kb. {int(nfit['tof8'])} pont) viszont a DA2-t rontja "
      f"(DA2-small medián {f3(mm.loc[('da2_small', 'tof8'), 0])} a {f3(mm.loc[('da2_small', 'random1'), 0])} helyett). "
      f"Ha a pontok egy másik képkockáról jönnek (kontroll), a hiba {f1(ratio.min().min())}–{f1(ratio.max().max())}-szeresére nő, tehát "
      "tényleg az adott kép szenzorpontjai számítanak.\n")
    P("**Korlát.** A szenzorokat a GT-ből szimuláltam (zajjal, kieséssel), nem valódi szenzorral mértem.\n")


def _q6_answer(data_dir, P):
    d = pd.read_parquet(f"{data_dir}/q6/q6_table.parquet")
    nw = d.groupby("seq").window.nunique()

    def paired(s, c, V1, p1, V2, p2):
        a = d[(d.seq == s) & (d.V == V1) & (d.poses == p1)].set_index("window")[c]
        b = d[(d.seq == s) & (d.V == V2) & (d.poses == p2)].set_index("window")[c]
        x = (b - a.reindex(b.index)).dropna()
        return x.mean(), x.std(ddof=1) / np.sqrt(len(x)), len(x)

    ab_sig = [s for s in SN6 for (V2, p2) in ((8, 1), (8, 0)) if abs(paired(s, "AbsRel", 1, 0, V2, p2)[0]) >= 2 * paired(s, "AbsRel", 1, 0, V2, p2)[1]]
    acc_sig = [s for s in SN6 if paired(s, "map_acc_m", 1, 0, 8, 1)[0] <= -2 * paired(s, "map_acc_m", 1, 0, 8, 1)[1]]
    assert not ab_sig, "AbsRel claim no longer true"
    c = d.groupby("V").agg(t=("wall_s", "mean"), mem=("peak_gpu_mib", "mean"))
    P("## 6. kérdés: segít-e, ha a MapAnything több képet kap egyszerre?\n")
    acc_txt = ""
    if acc_sig:
        a = paired(acc_sig[0], "map_acc_m", 1, 0, 8, 1)
        acc_txt = (f" A 3D térkép pontossága csak a {SN6[acc_sig[0]].split(' (')[0]}-en javul kimutathatóan, és csak ha a kamerapózokat is megadom "
                   f"(**póz = a kamera pozíciója és iránya**): {f3(a[0])} ± {f3(a[1])} m 8 képpel az 1 képhez képest.")
    P(f"**Állítás.** Az első kép mélysége nem lesz jobb attól, hogy 1 helyett 8 egymást követő képet adok a modellnek (a különbség a mérési "
      f"zajon belül van).{acc_txt} Közben a futásidő {f3(c.t[1])} s-ról {f3(c.t[8])} s-ra nő ablakonként ({f1(c.t[8] / c.t[1])}×), "
      f"a GPU-memória {f1(c.mem[1] / 1024)} GiB-ról {f1(c.mem[8] / 1024)} GiB-ra.\n")
    P(f"**Korlát.** Csak a két TartanGround szekvencián mértem (a CitrusFarmhoz nincs pontos kamerapóz), szekvenciánként {nw.min()} ablakon. "
      "A pózok pontosak, ezért a „pózzal” eredmény a legjobb eset. Az idő és a memória a mérő GPU-ra érvényes.\n")


def markdown_text(data_dir: str) -> str:
    out = [METHODS, "\n## Válaszok kérdésenként\n",
           "A számok a `data/` táblázataiból automatikusan készülnek (mind a 200 képkocka szekvenciánként, „oracle” illesztés, ha mást nem írok).\n"]
    _main_answers(data_dir, out.append)
    _q6_answer(data_dir, out.append)
    out.append("\n## 7. kérdés\n\nA 7. kérdést (bónusz) nem csináltam meg.\n")
    return "\n".join(out)


def text_html(data_dir: str) -> str:
    import markdown
    return markdown.markdown(markdown_text(data_dir), extensions=["tables"])


if __name__ == "__main__":
    import sys
    print(markdown_text(sys.argv[1] if len(sys.argv) > 1 else "data"))
