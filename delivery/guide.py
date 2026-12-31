"""Generate the human-facing guide only after the frozen test and real MP4 audit."""
from pathlib import Path
from string import Template
import json
from .materials import ROOT,VIDEO,DATAID,ZIPID
from .bundle import get,save,digest
from .review_report import CN

def metric_rows(summary):
    out=[]
    for group,label in [('real','实拍 8 类'),('blender','仿真 4 类'),('all','全部 12 类')]:
        m=summary['scores']['cuda'][group]
        out.append(f"| {label} | {m['tp']} / {m['gt']} | {m['fp']} | {m['fn']} | {m['precision']:.2%} | {m['recall']:.2%} | {m['ap50']:.2%} | {m['map50_95']:.2%} | {m['mean_px']:.3f} | {m['p95_px']:.3f} |")
    return '\n'.join(out)

def speed_rows(latency):
    lines=[]
    for name,metric,label in [('cuda','end_to_end_ms','ONNX Runtime CUDA · 整帧'),
            ('graph','end_to_end_ms','CUDA Graph FP16 · 整帧'),('graph','gpu_ms','CUDA Graph · 仅设备内图执行')]:
        if name not in latency:continue
        stat=latency[name][metric]
        lines.append(f"| {label} | {stat['p50']:.3f} | {stat['p95']:.3f} | {latency[name]['n']} |")
    return '\n'.join(lines)

def video_rows(audit):
    def tc(t):return f'{int(t)//60:02d}:{int(t)%60:02d}'
    return '\n'.join(f"| {tc(r['start_s'])}–{tc(r['end_s'])} | {r['id']} | 约 {r['id'][0]} m | {CN[r['expected']]} | {r['frames']} | {r['empty']} | {r['missing_expected']} | {r['mismatch_frames']} |" for r in audit['sources'])

def generate(root):
    spec=get(root/'release.json')
    doc=get(root/'evidence/test/summary.json')
    timings=get(root/'evidence/test/latency.json')
    pred=get(root/'evidence/selection.json')
    demo=root/'demo'/VIDEO
    audit=get(demo.with_suffix('.audit.json'))
    v=audit['video'];r=audit['summary']
    if v['sha256']!=digest(demo) or audit['log_sha256']!=digest(demo.with_suffix('.jsonl')):
        raise ValueError('MP4 or JSONL does not match audit')
    if spec['model']['sha256']!=audit['model_sha256'] or audit['split']!='test':
        raise ValueError('wrong model or wrong video partition')
    if v['decoded']!=1440 or v['seconds']!=48. or v['fps']!=30:raise ValueError('incomplete demo')
    if spec['model']!=doc['model'] or pred['selected']!=spec['candidate']:raise ValueError('mismatched model')
    examples=[json.loads(s) for s in (root/'evidence/example_predictions.jsonl').read_text().splitlines()]
    if len(examples)!=12:raise ValueError('example coverage')
    found=set(d['class_id'] for row in examples for d in row['detections'])
    if found!=set(range(12)):raise ValueError('example misses a class')
    weights=spec['detector'].split('/')[1]
    recorded=get(root/'evidence/training/summary.json')[weights]
    parity=doc['parity']['cuda_vs_graph']
    bg=get(root/'evidence/backgrounds.json')
    mac=get(root/'evidence/precision_audit.json')['val_cuda_vs_mac_val_cpu']
    same=get(root/'evidence/replay/val.audit.json')
    if bg['model_sha256']!=spec['model']['sha256'] or same['model_sha256']!=bg['model_sha256']:
        raise ValueError('extra observations from another model')
    table=Template(Path('delivery/guide.md').read_text())
    values=dict(video=VIDEO,first=video_rows(audit),metrics=metric_rows(doc),times=speed_rows(timings),
        model=spec['metadata']['variant'],width=spec['model']['detector_width'],threshold=f"{spec['model']['threshold']:.2f}",
        selected=spec['candidate'],parameters=f"{spec['parameters_after_folding']:,}",reason=pred['note'],
        run=weights,checkpoint=spec['epoch'],train_params=f"{recorded['parameters']:,}",
        relative=spec['detector'],onnx=spec['model']['sha256'],zip=ZIPID,data=DATAID,
        size=f"{v['bytes']/1e6:.1f}",presence=r['frames']-r['missing_expected'],empty=r['empty'],
        wrong=r['mismatch_frames'],extra=r['mismatch'],same_miss=same['summary']['missing_expected'],
        same_wrong=same['summary']['mismatch_frames'],bgcount=len(bg['frames']),bgfp=bg['detections'],
        graph_pairs=parity['pairs'],graph_extra=parity['unmatched_b'],graph_missed=parity['unmatched_a'],
        graph_p95=f"{parity['p95_corner_delta_px']:.4f}",mac_pairs=mac['pairs'],mac_p95=f"{mac['p95_corner_delta_px']:.4f}",
        mac_extra=mac['unmatched_b'],mac_missed=mac['unmatched_a'])
    (root/'README.md').write_text(table.substitute(values),encoding='utf8')
if __name__=='__main__':generate(ROOT)
