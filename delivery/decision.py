"""Tabulate independent synthetic stress tests alongside the validation-only comparisons."""
import csv
from pathlib import Path
from .materials import ROOT,SWEEP,copy,get,save

def summarize_pairs(info):
    metrics=('gt','tp','fp','fn','map50_95','f1','mean_px','p95_px')
    stats={str(k):{m:info[str(k)]['overall'][m] for m in metrics} for k in [0,20,40]}
    for k in ('gt','tp','fp','fn'):
        if stats['0'][k]!=stats['20'][k]+stats['40'][k]:raise ValueError('inconsistent pair counts')
    return stats

def make_csv(path,rows,paired,selected):
    if {r['id'] for r in rows}!=set(paired) or selected not in paired:raise ValueError('candidate mismatch')
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow(['入选','组合 ID','训练版本','检查点轮数','推理宽度','阈值','验证异常数','实拍 mAP50–95','仿真 mAP50–95',
                      '实拍平均角点误差 px','弱光 F1','水平拖影 F1','降采样 F1','提亮 F1','同屏 20px F1','同屏 40px F1',
                      '同屏 mAP50–95','整帧 P50 ms','整帧 P95 ms'])
        for r in rows:
            p=summarize_pairs(paired[r['id']])
            out.writerow(['是' if r['id']==selected else '',r['id'],r['name'],r['epoch'],r['width'],r['threshold'],r['errors'],
               r['map'],r['sim'],r['error'],r['dim'],r['blur'],r['down2'],r['bright'],p['20']['f1'],p['40']['f1'],
               p['0']['map50_95'],r['ms'],r['p95']])

def finish(root):
    p=get(SWEEP/'paired/results.json')
    protocol=get(SWEEP/'paired/protocol.json')
    if protocol['split']!='val' or len(protocol['pairs'])!=288:raise ValueError('pair protocol')
    if len({i for pair in protocol['pairs'] for i in pair['images']})!=576:raise ValueError('reused source')
    evidence=root/'evidence'
    for rel in ['paired/results.json','paired/protocol.json','paired_code.sha256']:copy(SWEEP/rel,evidence/rel)
    all_rows=get(evidence/'all_combinations.json')
    chosen=all_rows['selected']
    metrics=summarize_pairs(p[chosen])
    make_csv(root/'comparison.csv',all_rows['candidates'],p,chosen)
    line=(f"在额外的 288 张红蓝同屏合成验证图中，目标高度约 20 和 40 像素时，所选模型的 F1 分别为 {metrics['20']['f1']:.2%} 和 {metrics['40']['f1']:.2%}。")
    visible=get(evidence/'selection.json')
    if line not in visible['note']:visible['note']+=' '+line
    save(evidence/'selection.json',visible)
    text='''# 红蓝同屏验证

只从验证集取样。每个红方类别与每个蓝方类别组成一对，共 36 种组合。每种取 8 组，每组用两张不同的参考图，合计使用 576 张互不重复的验证图片。同一视频的画面可能相关。每组的两个来源均保留全部标注，最多可有四块装甲板。

每组把目标平均侧边高度缩放到约 20 或 40 像素，随机平移并旋转不超过 7 度，交替左右阵营。两个画面各占一半，单独变换标注坐标，模型仍对整幅 1920 × 1080 图像执行一次完整前向。目标高度是全幅输入上的尺寸。分辨率变化和拼接会引入画质损失，场景中也有填充区域，因此不能视作实拍多人同场表现。

''' + line + '''

protocol.json 给出分组、源图编号、旋转角和位置扰动。results.json 中的键 0、20、40 分别为全部、约 20 像素、约 40 像素。全部组合的汇总见包根目录 comparison.csv，F1 和 mAP 使用 0 到 1 之间的小数。
'''
    (evidence/'paired/README.md').write_text(text,encoding='utf8')
    return metrics
if __name__=='__main__':print(finish(ROOT))
