"""Builds the dashboard from data/ and runs its JavaScript under gjs (SpiderMonkey) with a stubbed DOM and
Plotly: every figure function and selector path must run without an exception. Skipped if gjs is missing."""
import os
import shutil
import subprocess

import pytest

from depthdash.dashboard import build

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")

PRE = r"""
const _els={}; const _log=[];
function mk(id){return {id:id,innerHTML:'',textContent:'',value:'',max:0,dataset:{},style:{setProperty(k,v){this[k]=v;}},classList:{toggle(){}},onchange:null,oninput:null,onclick:null,on(){},_bound:false};}
const document={getElementById(id){ if(!_els[id]) _els[id]=mk(id); return _els[id];}, querySelectorAll(){return [];}};
const window={dispatchEvent(){}}; function Event(){}
function setTimeout(f){}
const Plotly={react(id,tr,lay){ _log.push([id,tr.length,(lay&&lay.title&&lay.title.text)||'']);}};
"""
POST = r"""
print('figures', _log.length);
const lastLog = id => { const l = _log.filter(x=>x[0]===id); return l.length ? l[l.length-1] : [id,0,'']; };
// per-tab selectors: each one redraws only its own tab
for (const a of ['raw','clean','random1','tof8']) { _els['q2_align'].value=a; _els['q2_align'].onchange(); _els['q3_align'].value=a; _els['q3_align'].onchange(); }
for (const mt of ['delta1','plane_dev_m','AbsRel']) { _els['q1_metric'].value=mt; _els['q1_metric'].onchange(); _els['q5_metric'].value=mt; _els['q5_metric'].onchange(); }
for (const sq of ['all','citrus','tg_ruins']) { _els['q4_seq'].value=sq; _els['q4_seq'].onchange(); _els['q3_seq'].value=sq; _els['q3_seq'].onchange(); }
let n0 = _log.length; _els['q1_seq'].value='tg_supermarket'; _els['q1_seq'].onchange();
if (_log.slice(n0).some(l => !l[0].startsWith('q1_'))) throw new Error('Q1 selector redrew another tab');
for (const sq of ['tg_ruins','tg_supermarket']) { _els['q6_seq'].value=sq; _els['q6_seq'].onchange();
  if (lastLog('q6_3d')[2].indexOf(SL(sq).split(' (')[0]) < 0) throw new Error('q6_3d does not follow '+sq); }
// linked view: own sequence selector
for (const s of K.seq) { _els['lkSeq'].value = s; _els['lkSeq'].onchange();
  if (lastLog('pc3d')[2].indexOf(SL(s).split(' (')[0]) < 0) throw new Error('pc3d does not follow '+s); print('seq', s, '|', lastLog('pc3d')[2]); }
_els['lkSeq'].value = 'tg_ruins'; _els['lkSeq'].onchange();
// model toggles change the number of 3D traces (GT + one per toggled model)
const nAll = lastLog('pc3d')[1];
for (const m of ['da2_small','moge2_small']) { _els['lk_'+m].checked = false; _els['lk_'+m].onchange(); }
const nTwoOff = lastLog('pc3d')[1];
if (nAll !== MODELS.length+1 || nTwoOff !== nAll-2) throw new Error('model toggles: '+nAll+' -> '+nTwoOff);
for (const m of ['da2_small','moge2_small']) { _els['lk_'+m].checked = true; _els['lk_'+m].onchange(); }
// alignment changes the image sources
const srcs = () => (_els['imgs'].innerHTML.match(/src="[^"]{0,80}[^"]*"/g) || []);
const so = srcs(); _els['lkAlign'].value = 'raw'; _els['lkAlign'].onchange(); const sr = srcs();
_els['lkAlign'].value = 'sparse_lidar16'; _els['lkAlign'].onchange(); const sl = srcs();
const diff = (a,b) => a.filter((x,k)=>x!==b[k]).length;
if (!(diff(so,sr) > 0 && diff(so,sl) > 0)) throw new Error('alignment does not change images');
if (_els['imgs'].innerHTML.indexOf('relatív diszparitás') >= 0) throw new Error('DA2 raw label shown for an aligned view');
_els['lkAlign'].value = 'raw'; _els['lkAlign'].onchange();
if (_els['imgs'].innerHTML.indexOf('relatív diszparitás') < 0) throw new Error('DA2 raw disparity label missing');
print('toggles', nAll, nTwoOff, 'img changes', diff(so,sr), diff(so,sl));
jump(0, 'mapanything_apache');
print('q1_tab', _els['q1_tab'].innerHTML.length, 'imgs', _els['imgs'].innerHTML.length);
print('selectors ok');
"""


@pytest.fixture(scope="module")
def dashboard(tmp_path_factory):
    out = tmp_path_factory.mktemp("dash") / "dashboard.html"
    info = build(DATA, str(out), describe_csv=str(out.parent / "describe.csv"))
    assert info["rows"] > 0 and info["example_frames"] > 0
    return out


def test_html_complete(dashboard):
    html = dashboard.read_text(encoding="utf-8")
    for placeholder in ("__DATA__", "__PLOTLY__", "__STATS__", "__CATS__", "__TEXT__", "__NSTAT__", "__NALL__"):
        assert placeholder not in html
    assert "Czimber Márk – D1CU0N" in html


@pytest.mark.skipif(shutil.which("gjs") is None, reason="gjs (SpiderMonkey shell) not installed")
def test_javascript_runs(dashboard, tmp_path):
    html = dashboard.read_text(encoding="utf-8")
    i = html.rfind("<script>")
    js = html[i + 8:html.rfind("</script>")]
    p = tmp_path / "dash_test.js"
    p.write_text(PRE + js + POST, encoding="utf-8")
    r = subprocess.run(["gjs", str(p)], capture_output=True, text=True, timeout=600)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-3000:]
    assert "selectors ok" in out, out[-3000:]
    assert "Error" not in out, out[-3000:]
