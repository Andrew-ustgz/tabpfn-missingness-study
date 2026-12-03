"""Assemble the English report from frozen experiment summaries and render its PDF."""
from pathlib import Path
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
import zipfile
from lxml import html as lxml_html

import numpy as np
import pandas as pd
import pymupdf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from analyze_significance import exact_signed_rank, holm

ASSETS = HERE / 'assets'
TABLES = HERE / 'tables'
QA = HERE / 'verification'
for folder in (ASSETS, TABLES, QA):
    folder.mkdir(exist_ok=True)
sources = {}

def read(relative):
    path = ROOT / relative
    sources[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path)

baseline = read('results/extensions/catboost_summary_overall.csv')
by_data = read('results/extensions/catboost_summary_by_dataset.csv')
dev = read('results/local_stability_20261120/summary.csv').rename(columns={'dataset': 'openml_id'})
external = read('results/external_validation_20261120/summary.csv')
external_pairs = read('results/external_validation_20261120/paired_differences.csv')
tests = read('results/significance/tests.csv')
test_pairs = read('results/significance/dataset_paired_differences.csv')
datasets = read('configs/datasets.csv')
pilot = read('results/local_pilot_20261120/results.csv')
for relative in ['local_pilot_20261120', 'local_stability_20261120', 'external_validation_20261120']:
    path = ROOT/'results'/relative/'verification.json'
    assert json.loads(path.read_text())['status'] == 'passed'
    sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()

def independent_p(differences):
    """Subset-sum distribution, independent of the original sign-product calculation."""
    values = [round(float(v), 12) for v in differences if round(float(v), 12) != 0]
    if not values:
        return 1.
    ranks = [2*sum(abs(e)<abs(d) for e in values)+sum(abs(e)==abs(d) for e in values)+1 for d in values]
    distribution = {0: 1}
    for rank in ranks:
        updated = dict(distribution)
        for total, count in distribution.items():
            updated[total+rank] = updated.get(total+rank, 0)+count
        distribution = updated
    total = sum(ranks)
    observed = sum(rank for rank, value in zip(ranks, values) if value > 0)
    return sum(count for score,count in distribution.items() if abs(2*score-total)>=abs(2*observed-total))/2**len(values)

for row in tests.itertuples():
    values = test_pairs.loc[test_pairs.test_id == row.test_id, 'delta']
    assert len(values) == 8 and independent_p(values) == row.p_exact
assert np.allclose(holm(tests.p_exact.tolist()), tests.p_holm_all30)

additional_tests = []
for rate in (.1, .5):
    for method, reference in [('threshold_tuned', 'native'), ('context_ensemble', 'native'), ('context_ensemble', 'native_12_estimators')]:
        selected = external[(external.train_missing_rate == rate) & (external.method == method) & (external.reference == reference)]
        p,w,r,n = exact_signed_rank(selected.delta_mean_pp.tolist())
        assert p == independent_p(selected.delta_mean_pp.tolist())
        additional_tests.append(dict(train_missing_rate=rate, test_missing_rate=.5, method=method, reference=reference,
            n_datasets=len(selected), n_nonzero=n, mean_delta_pp=selected.delta_mean_pp.mean(), W=w, rank_biserial=r, p_exact=p))
for row, corrected in zip(additional_tests, holm([row['p_exact'] for row in additional_tests])):
    row['p_holm6'] = corrected
additional_tests = pd.DataFrame(additional_tests)
assert additional_tests.p_holm6.eq(1).all()
additional_tests.to_csv(TABLES/'external_significance.csv', index=False)
for name,frame in [('benchmark_significance_all30',tests), ('benchmark_dataset_differences',test_pairs),
        ('external_effects',external),('external_split_differences',external_pairs),('development_effects',dev),
        ('benchmark_overall',baseline),('benchmark_by_dataset',by_data),('preprocessing_pilot',pilot)]:
    frame.to_csv(TABLES/f'{name}.csv',index=False)

# Check representative prose values against their numerical sources.
expected = {'tabpfn_native':79.04,'xgb_native':76.80,'rf_median':76.36,'catboost_native':72.38}
for name, value in expected.items():
    found = baseline[(baseline.config_id == name) & (baseline.missing_rate == .5)].iloc[0]
    assert round(100*found.balanced_accuracy_mean,2) == value
assert len(tests) == 30 and abs(tests.p_holm_all30.min()-.234375) < 1e-12

short = {1510:'wdbc',59:'ionosphere',40:'sonar',54:'vehicle',36:'segment',182:'satimage',1049:'pc4',
         1494:'qsar-biodeg',1464:'blood-transfusion',1467:'climate-crashes',1462:'banknote',60:'waveform-5000'}

def table(caption, headers, rows):
    return caption+'\n\n|'+'|'.join(headers)+'|\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('|'+ '|'.join(str(x) for x in row)+'|\n' for row in rows)+'\n'

rows=[]
for row in datasets.itertuples():
    rows.append([f'[{short[row.openml_id]} ({row.openml_id})](https://www.openml.org/d/{row.openml_id})',row.n_samples,row.n_features,row.n_classes,
                 f'{100*row.minority_class_size/row.n_samples:.1f}', 'Benchmark'])
extra_metadata = json.loads((ROOT/'data/external_validation/manifest.json').read_text())
for row in extra_metadata:
    d=row['openml_id']
    rows.append([f'[{short[d]} ({d})](https://www.openml.org/d/{d})', row['n_samples'],row['n_features'],row['n_classes'],
                 f"{100*min(row['class_counts'])/row['n_samples']:.1f}",'Additional'])
displays={'datasets':table('Table 1. Source dataset characteristics before masking. The smallest-class percentage is descriptive; all records use OpenML version 1.',
        ['Dataset (OpenML ID)','Rows','Features','Classes','Smallest class (%)','Role'],rows)}

def effect_rows(ids, method, rate, control=False):
    rows=[]
    for d in ids:
        frame=dev if d in (1049,54) else external
        selected=frame[(frame.openml_id==d)&(frame.method==method)&(frame.train_missing_rate==rate)]
        r=selected[selected.reference=='native'].iloc[0]
        item=[short[d],f'{r.reference_ba_mean:.2f}',f'{r.method_ba_mean:.2f}',f'{r.delta_mean_pp:+.2f} ± {r.delta_std_pp:.2f}']
        if control:
            c=selected[selected.reference=='native_12_estimators'].iloc[0]
            item.append(f'{c.delta_mean_pp:+.2f} ± {c.delta_std_pp:.2f}')
        item.append(f'{r.positive}/{r.tied}/{r.negative}')
        rows.append(item)
    return rows

threshold_rows=[]
for rate in (.5,.1):
    for row in effect_rows([1049,1464,1467,1462],'threshold_tuned',rate):
        threshold_rows.append([row[0],f'{int(rate*100)}/50']+row[1:])
displays['threshold']=table('Table 2. Threshold results. Native and tuned columns are mean BA (%); gains are paired mean ± SD in pp. The final column counts positive/tied/negative splits. Pc4 is a development dataset.',
        ['Dataset','Train/test (%)','Native','Tuned','Gain ± SD','+/=/-'],threshold_rows)
headers=['Dataset','Native BA','Ensemble BA','Gain vs 4 ± SD','Gain vs 12 ± SD','+/=/- vs 4']
displays['context']=table('Table 3. Context ensembles under 10%/50% missingness. Scores are BA (%), paired gains are pp, and each row uses five splits. Vehicle is a development dataset.',
        headers,effect_rows([54,1464,1467,1462,60],'context_ensemble',.1,True))
displays['context_matched']=table('Table C2. Matched 50%/50% context-ensemble controls, with the same units and counts as Table 3.',headers,
        effect_rows([54,1464,1467,1462,60],'context_ensemble',.5,True))
rows=[]
for contrast,label in [('xgb_native','TabPFN − XGBoost'),('rf_median','TabPFN − RF'),('catboost_native','TabPFN − CatBoost')]:
    r=tests[(tests.family=='performance')&(tests.missing_rate==.5)&(tests.contrast==contrast)].iloc[0]
    rows.append([label,8,f'{r.mean_delta:+.2f}',f'{r.statistic:g}',f'{r.p_exact:.6f}',f'{r.p_holm_all30:.6f}'])
displays['benchmark_tests']=table('Table 4. Exact paired Wilcoxon tests at 50% matched missingness. Gain is mean BA difference (pp) across eight dataset units; Holm adjustment uses the full 30-test family.',
        ['Contrast','Datasets','Gain (pp)','W','Raw p','Holm p (30)'],rows)
rows=[]
for r in additional_tests.itertuples():
    label='Threshold vs native' if r.method=='threshold_tuned' else ('Context vs 4' if r.reference=='native' else 'Context vs 12')
    rows.append([f'{int(r.train_missing_rate*100)}/50',label,f'{r.n_datasets}/{r.n_nonzero}',f'{r.mean_delta_pp:+.2f}',f'{r.W:g}',f'{r.p_exact:.3f}',f'{r.p_holm6:.3f}'])
displays['external_tests']=table('Table 5. All six exploratory additional-dataset tests. N/m gives total/nonzero dataset units; gain is mean paired BA difference in pp. All six Holm-adjusted p-values are 1.000.',
        ['Train/test (%)','Contrast','N/m','Gain','W','Raw p','Holm p (6)'],rows)
rows=[]
for d in datasets.openml_id:
    group=by_data[(by_data.openml_id==d)&(by_data.missing_rate==.5)]
    rows.append([short[d]]+[f'{100*group[group.config_id==name].iloc[0].balanced_accuracy_mean:.2f}'
        for name in ['tabpfn_native','xgb_native','rf_median','catboost_native']])
displays['per_dataset']=table('Table C1. Mean balanced accuracy (%) at 50% matched missingness in the original benchmark. Each cell averages five holdouts.',
        ['Dataset','TabPFN','XGBoost','RF + median','CatBoost'],rows)

equations={
 'pretrain':r'\theta^*=\arg\min_\theta\;\mathbb{E}_{(D_{\mathrm{tr}},D_q)\sim\Pi}\!\left[-\sum_{(x,y)\in D_q}\log q_\theta(y\mid x,D_{\mathrm{tr}})\right]',
 'predict':r'p_c=q_\theta(y_*=c\mid x_*,D_{\mathrm{tr}}),\qquad\hat y_*=\arg\max_c p_c',
 'ba':r'\mathrm{BA}=\frac{1}{K}\sum_{k=1}^{K}\frac{\mathrm{TP}_k}{\mathrm{TP}_k+\mathrm{FN}_k}',
 'threshold':r't^*=\arg\max_{t\in\mathcal{T}}\mathrm{BA}_{\mathrm{val}}(t),\qquad\hat y_*=\mathbf{1}[p_1\geq t^*]',
 'context':r'\bar p_c=\frac{1}{3}\sum_{b=0}^{2}q_\theta(y_*=c\mid x_*,D_{\mathrm{tr}}^{(b)})',
 'preprocessing':r'a^*=\arg\max_{a\in\mathcal{A}}\mathrm{BA}_{\mathrm{val}}(a)'}
plt.rcParams.update({'mathtext.fontset':'stix','font.family':'DejaVu Serif'})
for i,(name,tex) in enumerate(equations.items(),1):
    fig=plt.figure(figsize=(8.6,.7))
    fig.text(.5,.5,'$'+tex+'$',ha='center',va='center',fontsize=18,color='#172b3c')
    fig.text(.98,.5,f'({i})',ha='right',va='center',fontsize=12)
    fig.savefig(ASSETS/f'eq_{name}.png',dpi=240,bbox_inches='tight',pad_inches=.1)
    fig.savefig(ASSETS/f'eq_{name}.svg',bbox_inches='tight',pad_inches=.1)
    plt.close(fig)
(HERE/'equations.tex').write_text('\n\n'.join('\\[\n'+tex+f' \\tag{{{i}}}\n\\]' for i,tex in enumerate(equations.values(),1)),encoding='utf-8')
for name in ['02_benchmark','03_threshold_effects','04_context_effects','05_threshold_tradeoff','06_preprocessing_selection']:
    for suffix in ('.png','.pdf'):
        path=ROOT/'poster/figures'/f'{name}{suffix}'
        shutil.copy2(path,ASSETS/path.name)
        sources[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()

template=(HERE/'report_template.md').read_text(encoding='utf-8')
md=template
render=template
for key,content in displays.items():
    md=md.replace('{{TABLE:'+key+'}}',content)
    render=render.replace('{{TABLE:'+key+'}}',content)
for i,(key,tex) in enumerate(equations.items(),1):
    md=md.replace('{{EQ:'+key+'}}',f'$$\n{tex} \\tag{{{i}}}\n$$')
    with Image.open(ASSETS/f'eq_{key}.png') as im:
        height=460*im.height/im.width
    render=render.replace('{{EQ:'+key+'}}',f'<div class="equation"><img src="assets/eq_{key}.png" width="460" height="{height:.1f}" /></div>')
pattern=r'\{\{FIG:([^|]+)\|([^}]+)\}\}'
md=re.sub(pattern,lambda m:f'![{m[2]}](assets/{m[1]}.png)\n\n{m[2]}',md)
def html_figure(m):
    with Image.open(ASSETS/f'{m[1]}.png') as im:
        width=min(478,230*im.width/im.height)
        height=width*im.height/im.width
    return f'<div class="figure"><img src="assets/{m[1]}.png" width="{width:.0f}" height="{height:.1f}" /><p class="caption">{html.escape(m[2])}</p></div>'
render=re.sub(pattern,html_figure,render)
assert '{{' not in md and '{{' not in render
(HERE/'TabPFN_Report.md').write_text(md,encoding='utf-8')
(HERE/'render_input.md').write_text(render,encoding='utf-8')
pandoc=shutil.which('pandoc') or str(Path.home()/'AppData/Local/Pandoc/pandoc.exe')
subprocess.run([pandoc,str(HERE/'render_input.md'),'-f','markdown+raw_html','-t','html5','-o',str(HERE/'TabPFN_Report.html')],check=True,capture_output=True)
css='''
@font-face {font-family: Report; src: url(times.ttf);}
@font-face {font-family: Report; src: url(timesbd.ttf); font-weight: bold;}
@font-face {font-family: Report; src: url(timesi.ttf); font-style: italic;}
body {font-family: Report; font-size: 10.6pt; line-height: 1.28; color: #172330; margin: 0; padding: 0;}
header {display: none;}
h1 {font-size: 23pt; line-height: 1.1; color: #183d59; margin-top: 0; margin-bottom: 10pt;}
h2 {font-size: 14pt; line-height: 1.15; margin-top: 15pt; margin-bottom: 7pt; color: #183d59; page-break-after: avoid;}
h3 {font-size: 11.4pt; line-height: 1.15; margin-top: 12pt; margin-bottom: 5pt; color: #183d59; page-break-after: avoid;}
p {margin-top: 0; margin-bottom: 7pt; orphans: 3; widows: 3;}
a {color: #215e91; text-decoration: none;}
code {font-family: monospace; font-size: 8.3pt;}
table {border-collapse: collapse; font-size: 8.7pt; width: 100%; margin: 6pt 0 10pt 0; page-break-inside: avoid;}
th {background-color: #e7eef4; font-weight: bold; text-align: left;}
td,th {padding: 5pt 4pt; border-bottom: .4pt solid #c6d0d9; vertical-align: top;}
.figure {text-align: center; margin: 10pt 0 12pt 0; page-break-inside: avoid;}
.figure img {display: block; margin: 0 auto;}
.caption {text-align: left; font-size: 9pt; line-height: 1.2; margin-top: 6pt; color: #405568;}
.equation {text-align: center; margin: 6pt 0 9pt; page-break-inside: avoid;}
'''
html_content=(HERE/'TabPFN_Report.html').read_text(encoding='utf-8')
html_content='<html><head><meta charset="utf-8"><title>Adapting TabPFN to Missing Data and Class Imbalance</title><style>'+css+'</style></head><body>'+html_content+'</body></html>'
(HERE/'TabPFN_Report.html').write_text(html_content,encoding='utf-8')
archive=pymupdf.Archive(str(HERE))
archive.add('C:/Windows/Fonts')
page_rect=pymupdf.Rect(0,0,595.276,841.89)
content_rect=pymupdf.Rect(48,47,547.276,796)
temporary=QA/'report_unstamped.pdf'
writer=pymupdf.DocumentWriter(str(temporary))
nodes=list(lxml_html.fromstring(html_content).find('body'))
blocks=[]
index=0
while index<len(nodes):
    node=nodes[index]
    content=lxml_html.tostring(node,encoding='unicode')
    # Keep a table together with its explanatory caption.
    if node.tag=='p' and node.text_content().startswith('Table ') and index+1<len(nodes) and nodes[index+1].tag=='table':
        index+=1
        content+=lxml_html.tostring(nodes[index],encoding='unicode')
    block_html='<html><body>'+content+'</body></html>'
    measurement=pymupdf.Story(html=block_html,user_css=css,archive=archive)
    more,filled=measurement.place(content_rect)
    assert not more, 'A block exceeds the page height'
    blocks.append({'html':block_html,'height':pymupdf.Rect(filled).y1-content_rect.y0,'tag':node.tag,'text':node.text_content()})
    index+=1
page_count=1
device=writer.begin_page(page_rect)
y=content_rect.y0
toc=[]
for index,block in enumerate(blocks):
    needed=block['height']
    if block['tag'] in ('h1','h2','h3'):
        for following in blocks[index+1:]:
            needed+=following['height']
            if following['tag'] not in ('h1','h2','h3'):
                break
    if y+needed>content_rect.y1 and y>content_rect.y0:
        writer.end_page()
        device=writer.begin_page(page_rect)
        page_count+=1
        y=content_rect.y0
    if block['tag']=='h2':
        toc.append([1,block['text'],page_count])
    story=pymupdf.Story(html=block['html'],user_css=css,archive=archive)
    more,filled=story.place(pymupdf.Rect(content_rect.x0,y,content_rect.x1,content_rect.y1))
    assert not more
    story.draw(device)
    y=pymupdf.Rect(filled).y1+3
writer.end_page()
writer.close()
document=pymupdf.open(temporary)
document.set_toc(toc)
for i,page in enumerate(document):
    if i:
        page.insert_text((48,29),'TABPFN | MISSING DATA AND CLASS IMBALANCE',fontsize=7.3,color=(.30,.38,.45))
        page.draw_line((48,35),(547,35),color=(.75,.80,.84),width=.4)
    page.insert_text((48,817),'Data Mining Project Report | Working draft | 3 December 2026',fontsize=7.3,color=(.35,.40,.45))
    page.insert_text((510,817),f'{i+1} / {len(document)}',fontsize=7.3,color=(.35,.40,.45))
document.set_metadata({'title':'Adapting TabPFN to Missing Data and Class Imbalance','subject':'Missing-data benchmark and lightweight adaptation study','keywords':'TabPFN, missing values, balanced accuracy, thresholds, context ensemble'})
document.subset_fonts()
pdf=HERE/'TabPFN_Report.pdf'
document.save(pdf,garbage=4,deflate=True)
document.close()

# Extract text and render every page, then create contact sheets for visual inspection.
document=pymupdf.open(pdf)
text='\n'.join(page.get_text() for page in document).replace('\xa0',' ')
assert all(term in text for term in ['Abstract','References','Appendix C','79.04','0.234375','1.000'])
assert '\ufffd' not in text and '{{' not in text
(QA/'extracted_text.txt').write_text(text,encoding='utf-8')
thumbnails=[]
for i,page in enumerate(document):
    pix=page.get_pixmap(matrix=pymupdf.Matrix(1.35,1.35),alpha=False)
    path=QA/f'page_{i+1:02}.png'
    pix.save(path)
    im=Image.open(path).convert('RGB')
    im.thumbnail((298,421))
    tile=Image.new('RGB',(318,451),'#dbe2e8')
    tile.paste(im,((318-im.width)//2,8))
    ImageDraw.Draw(tile).text((10,433),f'Page {i+1}',fill='black')
    thumbnails.append(tile)
for start in range(0,len(thumbnails),9):
    batch=thumbnails[start:start+9]
    sheet=Image.new('RGB',(954,451*((len(batch)+2)//3)),'white')
    for j,im in enumerate(batch):
        sheet.paste(im,((j%3)*318,(j//3)*451))
    sheet.save(QA/f'contact_{start//9+1}.png')

manifest={'sources_sha256':sources,'checkpoint_sha256':'cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49',
 'writing_skill':{'url':'https://github.com/K-Dense-AI/claude-scientific-writer/blob/main/.claude/skills/scientific-writing/SKILL.md',
 'github_blob_sha':'bb4741e7264302bc5cee6cc1a42e521117728b2a','version':'2.1','retrieved':'2026-12-03',
 'local_sha256':hashlib.sha256((HERE/'research_notes/scientific-writing.SKILL.md').read_bytes()).hexdigest()},
 'review_status':'Automated numerical and layout checks; human scientific review not asserted.',
 'report_pages':len(document),'word_count_markdown':len(re.findall(r'\b[\w]+(?:[\x27-][\w]+)*\b',md)),
 'exact_tests_independently_checked':36,'benchmark_holm_family':30,'external_holm_family':6,
 'pdf_sha256':hashlib.sha256(pdf.read_bytes()).hexdigest()}
(HERE/'provenance.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
checks={'status':'passed','pages':len(document),'all_36_exact_tests_checked':True,'holm_checked':True,
        'prior_experiment_verifications_passed':True,'text_extraction_passed':True,
        'all_pages_rendered':True,'visual_review':'pending'}
(QA/'checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
print(json.dumps({'pages':len(document),'words':manifest['word_count_markdown'],'pdf_mb':round(pdf.stat().st_size/1e6,2),'tests_checked':36}))
