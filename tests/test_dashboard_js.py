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
function mk(id){return {id:id,innerHTML:'',textContent:'',value:'',max:0,dataset:{},style:{},classList:{toggle(){}},onchange:null,oninput:null,onclick:null,on(){},_bound:false};}
const document={getElementById(id){ if(!_els[id]) _els[id]=mk(id); return _els[id];}, querySelectorAll(){return [];}};
const window={dispatchEvent(){}}; function Event(){}
function setTimeout(f){}
const Plotly={react(id,tr,lay){ _log.push([id,tr.length,(lay&&lay.title&&lay.title.text)||'']);}};
"""
POST = r"""
print('figures', _log.length);
for (const a of ['raw','clean','random1','tof8']) { st.align=a; q2(); q3(); }
for (const mt of ['delta1','plane_dev_m']) { st.metric=mt; q1(); q5(); }
st.seq=K.seq[0]; q1(); q3(); q4(); q5(); showFrame(0, st.model);
st.seq='all'; st.align='oracle'; st.metric='AbsRel'; q2b(); q5b();
// the 3D views must follow the sequence selector
const lastTitle = id => { const l = _log.filter(x=>x[0]===id); return l.length ? l[l.length-1][2] : ''; };
_els['selMetric'].value='AbsRel'; _els['selAlign'].value='oracle'; _els['selOVar'].value='affine_ls'; _els['selModel'].value=st.model; _els['lkMap'].value='oracle';
for (const s of K.seq) {
  _els['selSeq'].value = s; _els['selSeq'].onchange();
  const name = SL(s).split(' (')[0], pt = lastTitle('pc3d'), qt = lastTitle('q6_3d'), note = _els['q6_3dnote'].innerHTML;
  if (pt.indexOf(name) < 0) throw new Error('pc3d does not follow '+s+': '+pt);
  if (s.startsWith('tg_') && qt.indexOf(name) < 0) throw new Error('q6_3d does not follow '+s+': '+qt);
  if (s==='citrus' && note.indexOf('CitrusFarm') < 0) throw new Error('missing CitrusFarm note in Q6');
  if (s!=='citrus' && note !== '') throw new Error('unexpected Q6 note for '+s);
  print('seq', s, '|', pt, '|', qt);
}
print('q1_tab', _els['q1_tab'].innerHTML.length, 'imgs', _els['imgs'].innerHTML.length, 'pc3d', _log.filter(l=>l[0]==='pc3d').length);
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
