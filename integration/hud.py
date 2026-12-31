"""OpenCV instrumentation on the actual detector input. No temporal interpolation."""
from functools import lru_cache
import os

import cv2 as cv
import numpy as np

from train_quad import NAMES
from train_quad.video_predict import outline

WHITE = (252, 250, 248)
MUTED = (200, 184, 161)
LINE = (85, 69, 56)
INK = (29, 20, 13)
GREEN = (149, 242, 113)
GOLD = (75, 207, 255)
CYAN = (246, 218, 90)
RED = (99, 99, 255)
BLUE = (255, 177, 80)
CJK = '/System/Library/Fonts/STHeiti Medium.ttc'
LATIN = '/System/Library/Fonts/SFNS.ttf'


@lru_cache(maxsize=40)
def _face(latin, size):
    import freetype
    file = os.environ.get('RM27_LATIN' if latin else 'RM27_CJK', LATIN if latin else CJK)
    face = freetype.Face(file,index=int(file==CJK))
    face.set_pixel_sizes(0,size)
    return face


@lru_cache(maxsize=2048)
def _glyph(ch, size):
    import freetype
    face = _face(ord(ch)<128 or ch in '°≈×−',size)
    if not face.get_char_index(ord(ch)):
        raise ValueError(f'the active typeface lacks {ch!r}')
    face.load_char(ch,freetype.FT_LOAD_RENDER)
    g = face.glyph
    b = g.bitmap
    pixels = np.asarray(b.buffer,np.uint8).reshape(b.rows,abs(b.pitch))[:,:b.width]
    return pixels,g.bitmap_left,g.bitmap_top,round(g.advance.x/64.)


def width(s, size):
    return sum(_glyph(ch,size)[3] for ch in s)


@lru_cache(maxsize=512)
def _text(s, size, bold):
    layer = np.zeros((size*2,width(s,size)+size),np.uint8)
    x = size//2
    for ch in s:
        pixels, dx, dy, advance = _glyph(ch,size)
        top, left = size-dy, x+dx
        h,w = pixels.shape
        target = layer[top:top+h,left:left+w]
        np.maximum(target,pixels,out=target)
        x += advance
    if bold:
        layer = cv.dilate(layer,np.ones((2,2),'uint8'))
    return layer


def put(im, s, x, y, size=22, color=WHITE, *, bold=False, right=False, center=False):
    mask = _text(s,size,bold)
    h,w = mask.shape
    x -= size//2 + ((w-size) if right else (w-size)//2 if center else 0)
    y -= size
    top,left = max(0,y),max(0,x)
    bot,end = min(im.shape[0],y+h),min(im.shape[1],x+w)
    if top>=bot or left>=end:
        return
    a = mask[top-y:bot-y,left-x:end-x].astype(np.float32)/255
    patch = im[top:bot,left:end]
    # Alpha blend antialiased glyphs over the source image without touching its exterior.
    cv.blendLinear(np.full_like(patch,color),patch,a,1-a,dst=patch)


def _card(view, left, w, accent, top=26, h=304):
    area = view[top:top+h,left:left+w]
    cv.addWeighted(area,.10,np.full_like(area,INK),.90,0,dst=area)
    area[:3,:] = LINE
    area[:3,:62] = accent
    area[56:57,18:-18] = LINE
    return area


def patch_views(image, corners):
    # FYT-style auxiliary ROI. Keep the new board's 17:15 LED geometry.
    dst = np.float32([[6,6],[91,6],[91,81],[6,81]])
    m = cv.getPerspectiveTransform(np.float32(corners),dst)
    roi = cv.warpPerspective(image,m,(98,88),borderMode=cv.BORDER_REPLICATE)
    gray = cv.cvtColor(roi,cv.COLOR_BGR2GRAY)
    _,bw = cv.threshold(gray,0,255,cv.THRESH_BINARY|cv.THRESH_OTSU)
    return roi,cv.cvtColor(bw,cv.COLOR_GRAY2BGR)


def _name(cls):
    team,number = NAMES[cls].split('_')
    return (('红方' if team=='red' else '蓝方')+' '+
            {'base':'基地','outpost':'前哨站','7':'7  哨兵'}.get(number,number))


def _status(view,row):
    camera = row['camera']
    real = camera['kind']=='estimated'
    modern = 'board_2027' in row
    card = _card(view,28,510,GREEN,h=304 if real else 360)
    put(card,'RM 2027',21,39,28,GREEN,bold=True)
    title='实拍复核' if modern else '实拍回放'
    put(card,title if real else 'Blender 仿真',163,39,24,bold=True)
    put(card,f"{row['section']:02d} / {8 if real else 16:02d}     {row['time_s']:05.2f} s",488,39,21,MUTED,right=True)
    if real:
        put(card,f"素材标称  ≈ {camera['nominal_m']} m",21,95,25,bold=True)
        put(card,f"{camera['lens_mm']} mm    未标定",488,95,23,GOLD,right=True)
    else:
        from sim.bench_path import CLIPS
        put(card,CLIPS[row['section']-1],21,95,24,CYAN)
        put(card,f"f  {camera['focal_px']:.0f} px",488,95,23,CYAN,right=True)
    count = len(row['tdt'])
    paired = sum(bool(ids) for ids in row['vehicle_panels'])
    cars = len(row['vehicles'])
    put(card,f'T-DT   整车候选 {cars}   含板车框 {paired}',21,138,22)
    time = row['car_ms']
    put(card,'未运行' if time is None else f'{time:.1f} ms',488,138,22,MUTED,right=True)
    put(card,f'YOLO11   四角检测 {count}',21,178,22)
    put(card,f"{row['inference_ms']:.1f} ms",488,178,22,GREEN,right=True)
    put(card,'FYT   板面姿态估计',21,218,22)
    put(card,f"{row['pose_ms']:.2f} ms",488,218,22,MUTED,right=True)
    card[240:241,20:-20] = LINE
    put(card,'开火指令',21,282,24,MUTED)
    put(card,'未记录',488,282,25,GOLD,bold=True,right=True)
    if not real:
        valid=sum(o['eligible'] for o in row['objects'])
        matched=sum(m is not None for m in row['matches'])
        right=sum(m is not None and m['same_class'] for m in row['matches'])
        card[301:302,20:-20]=LINE
        put(card,f'可评板 {valid}     配对 {matched}     同类 {right}',21,339,22,WHITE)
        put(card,'真值对照',488,339,21,CYAN,right=True)


def _axes_crop(image,box,corners,pose,accent):
    side = int(np.clip(round(max(box[2:]-box[:2])*1.55),44,1080))
    origin = np.clip(np.rint((box[:2]+box[2:]-side)/2).astype(int),0,[1920-side,1080-side])
    x,y = origin
    patch = cv.resize(image[y:y+side,x:x+side],(208,208),interpolation=cv.INTER_CUBIC)

    def local(points):
        return (np.asarray(points)-origin+.5)*(208/side)-.5

    a,b = np.rint(local(box.reshape(2,2))).astype(int)
    cv.rectangle(patch,a,b,accent,1,cv.LINE_AA)
    outline(patch,local(corners),4)
    if pose:
        # Plus marks show the independently reprojected model, not new observations.
        for p in np.rint(local(pose['reprojected'])).astype(int):
            cv.drawMarker(patch,p,WHITE,cv.MARKER_CROSS,7,1,cv.LINE_AA)
        center,*tips = np.rint(local(pose['axes'])).astype(int)
        for end,color in zip(tips,(RED,GREEN,BLUE),strict=True):
            for ink,line in [(INK,5),(color,3)]:
                cv.arrowedLine(patch,center,end,ink,line,cv.LINE_AA,tipLength=.21)
        cv.circle(patch,center,3,WHITE,-1,cv.LINE_AA)
    return patch


def board_summary(row,index):
    if 'matches' not in row:
        return None
    match=row['matches'][index]
    if match is None:
        return dict(state='unmatched')
    gt=row['objects'][match['gt_index']]
    status='ok' if row['pose'][index] else 'no_pose'
    if not match['same_class']:
        status='class_error'
    return dict(state=status,cls=gt['cls'],reference=f"{gt['range_m']:.3f} m",
                difference='—' if not row['pose'][index] else f"{match['range_error_cm']:.1f} cm",
                angle='—' if not row['pose'][index] else f"{match['normal_error_deg']:.1f}°")


def _reference(card,compare):
    card[302:303,18:-18]=LINE
    if compare['state']=='unmatched':
        put(card,'未匹配可评真值',20,340,22,GOLD)
        return
    wrong=compare['state']=='class_error'
    color=GOLD if wrong else CYAN
    name='真值 '+_name(compare['cls']).split()[0]+_name(compare['cls']).split()[1] if wrong else '仿真真值'
    put(card,name,19,340,20,color)
    put(card,compare['reference'],254,340,22,color,right=True)
    put(card,'距离差',277,340,20,MUTED)
    put(card,compare['difference'],447,340,22,WHITE,right=True)
    put(card,'法向差',476,340,20,MUTED)
    put(card,compare['angle'],634,340,22,right=True)


def _board(view,image,label,tdt,fyt,pose,left,compare=None,native=None,method=None):
    accent = BLUE if fyt['color'] else RED
    card = _card(view,left,656,accent,h=360 if compare else 304)
    if compare:
        _reference(card,compare)
    put(card,label,19,40,28,accent,bold=True)
    put(card,_name(tdt['cls']),63,39,25,bold=True)
    put(card,f"{fyt['confidence']:.1%}",235,39,23,CYAN)
    uncertain=compare is not None and compare['state']!='ok'
    put(card,'估距',399,39,22,GOLD if uncertain else MUTED)
    put(card,f"{pose['range_m']:.2f} m" if pose else '无解',633,41,32,GOLD if uncertain else GREEN,bold=True,right=True)
    corners = np.array(fyt['landmarks'])[[2,3,5,0]]
    card[76:284,18:226] = _axes_crop(image,np.array(tdt['box']),corners,pose,accent)
    color,binary = patch_views(image,corners)
    if native:
        from .board2027 import number_image
        binary=cv.cvtColor(number_image(native['binary_hex']),cv.COLOR_GRAY2BGR)
        if native['review'] and native['review']['adopted']:
            put(card,'复核',325,38,18,GOLD)
    card[76:164,240:338] = color
    card[196:284,240:338] = binary
    put(card,'校正 / 二值',289,187,16,MUTED,center=True)
    if not pose:
        put(card,'板面姿态无解',364,117,23,GOLD)
        return
    for j,(key,name,c) in enumerate([('yaw_deg','偏航',GREEN),('pitch_deg','俯仰',RED),('roll_deg','横滚',BLUE)]):
        y = 98+j*38
        card[y-15:y+1,361:365]=c
        put(card,name,378,y,22)
        put(card,f"{pose[key]:+.1f}°",634,y,25,right=True)
    card[193:194,360:-21] = LINE
    put(card,'重投影误差',361,230,21,MUTED)
    put(card,f"{pose['mean_error_px']:.2f} px",634,230,22,right=True)
    gap = pose['gap_px']
    warn = gap is not None and gap<.15
    hint={'mount':'安装角择解','continuity':'相邻帧择解','upright':'竖直参考','edge':'侧板复核'}.get(method,'双解接近' if warn else '次解差距')
    put(card,hint,361,272,21,GOLD if warn else MUTED)
    gap_text = '单解' if gap is None else f'{gap:.3f} px'
    if warn and round(gap,3)==.15:
        gap_text = '< 0.150 px'
    put(card,gap_text,634,272,22,GOLD if warn else WHITE,right=True)


def _cars(view,row):
    labels=[]
    for car,ids in zip(row['vehicles'],row['vehicle_panels'],strict=True):
        l,t,r,b = np.rint(car['box']).astype(int)
        color = (BLUE if row['fyt'][ids[0]]['color'] else RED) if ids else (215,218,215)
        cv.rectangle(view,(l,t),(r,b),color,2 if ids else 1,cv.LINE_AA)
        s = f"T-DT {car['score']:.0%}" + ('' if ids else ' ?')
        labels.append(((int(l),int(t),int(r),int(b)),s,color))
    return labels


def _compact(view,image,row,rank,i,width):
    fyt,box,pose=row['fyt'][i],row['tdt'][i],row['pose'][i]
    ref=board_summary(row,i)
    accent=BLUE if fyt['color'] else RED
    card=_card(view,554+rank*(width+12),width,accent,h=360)
    put(card,chr(65+rank),17,39,26,accent,bold=True)
    put(card,_name(box['cls']),51,39,22,bold=True)
    put(card,f"{fyt['confidence']:.0%}",width-16,39,21,CYAN,right=True)
    corners=np.array(fyt['landmarks'])[[2,3,5,0]]
    patch=_axes_crop(image,np.array(box['box']),corners,pose,accent)
    side=125 if width<390 else 150
    card[72:72+side,14:14+side]=cv.resize(patch,(side,side),interpolation=cv.INTER_AREA)
    if pose:
        for j,(text,key) in enumerate([('偏航','yaw_deg'),('俯仰','pitch_deg'),('横滚','roll_deg')]):
            y=99+j*42
            put(card,text,side+29,y,19,MUTED)
            put(card,f"{pose[key]:+.1f}°",width-15,y,21,right=True)
    else:
        put(card,'无解',side+27,118,21,GOLD)
    put(card,'估距',16,245,21,MUTED)
    put(card,f"{pose['range_m']:.2f} m" if pose else '无解',width-15,245,26,GOLD if ref and ref['state']!='ok' else GREEN,right=True,bold=True)
    if ref and ref['state']!='unmatched':
        cls=ref['cls']
        wrong=ref['state']=='class_error'
        put(card,'真值 '+''.join(_name(cls).split()[:2]) if wrong else '仿真真值',16,288,20,GOLD if wrong else CYAN)
        put(card,ref['reference'],width-15,288,22,CYAN,right=True)
        card[303:304,16:-16]=LINE
        put(card,'距离差',16,340,18,MUTED)
        put(card,ref['difference'],width//2+1,340,19,right=True)
        put(card,'法向差',width//2+14,340,18,MUTED)
        put(card,ref['angle'],width-14,340,19,right=True)
    elif ref:
        put(card,'未匹配可评真值',16,295,21,GOLD)


def tags_cross(a,b,pad=6):
    """Rectangles are closed pixel intervals, with breathing room for the outline."""
    return not (a[2]+pad<b[0] or b[2]+pad<a[0] or a[3]+pad<b[1] or b[3]+pad<a[1])


def place_tag(box,w,h,reserved,*,below=False):
    """Choose the nearest available free slot. No label may cover an observed board."""
    l,t,r,b=map(int,box)
    x,y=(l+r)//2,(t+b)//2
    left=max(4,min(1916-w,x-w//2))
    upper,lower=t-h-15,b+15
    first,second=(lower,upper) if below else (upper,lower)

    def proposals():
        yield left,first
        yield left,second
        for offset in (0,h+9,2*(h+9),3*(h+9)):
            for side in (l-w-16,r+16):
                for dy in ({0} if offset==0 else (-offset,offset)):
                    yield side,y-h//2+dy
            for yy in (upper-offset,lower+offset):
                yield left,yy
        # Relocate a tag if an entire cluster and the HUD occupy the above slots.
        for yy in sorted(range(398,1077-h,h+9),key=lambda value:abs(value-y)):
            for xx in sorted(range(8,1917-w,w+10),key=lambda value:abs(value-left)):
                yield xx,yy

    for a,c in proposals():
        candidate=(a,c,a+w,c+h)
        if (4<=a and a+w<=1916 and 4<=c and c+h<=1076
                and not any(tags_cross(candidate,z) for z in reserved)):
            return candidate
    raise ValueError('no free label slot in camera image')


def _bbox(points):
    q=np.rint(points).astype(int)
    return tuple(map(int,(*q.min(0),*q.max(0))))


def _tag(view,box,reserved,s,tint,ink,*,below=False,size=20,connect=True):
    w,h=width(s,size)+22,size+14
    label=place_tag(box,w,h,reserved,below=below)
    x,y,x1,y1=label
    if connect:
        l,t,r,b=box
        mid=((l+r)//2,(t+b)//2)
        edge=(max(x,min(x1,mid[0])),max(y,min(y1,mid[1])))
        tip=(max(l,min(r,edge[0])),max(t,min(b,edge[1])))
        # In crowded views omit the leader if it would cross another label or plate.
        if not any(rect!=box and cv.clipLine((rect[0],rect[1],rect[2]-rect[0]+1,
                rect[3]-rect[1]+1),edge,tip)[0] for rect in reserved):
            cv.line(view,edge,tip,tint,1,cv.LINE_AA)
    cv.rectangle(view,(x,y),(x1,y1),INK,-1)
    cv.rectangle(view,(x,y),(x+4,y1),tint,-1)
    put(view,s,x+12,y+size+4,size,ink)
    reserved.append(label)


def display(image,row):
    if row['fire_command'] is not None:
        raise ValueError('this offline viewer has no command stream')
    view=image.copy()
    cars=_cars(view,row)
    cv.circle(view,(960,540),5,(0,0,255),2,cv.LINE_AA)
    indices=sorted(range(len(row['tdt'])),key=lambda i:row['tdt'][i]['box'][0])
    simulated='matches' in row
    reserved=[(0,0,1920,386 if simulated else 330),(953,533,967,547)]
    _status(view,row)
    if simulated:
        matched={m['gt_index'] for m in row['matches'] if m is not None}
        missed=[obj for i,obj in enumerate(row['objects']) if obj['eligible'] and i not in matched]
        for obj in missed:
            q=np.rint(obj['q']).astype(np.int32)
            cv.polylines(view,[q],True,INK,4,cv.LINE_AA)
            cv.polylines(view,[q],True,GOLD,2,cv.LINE_AA)
            reserved.append(_bbox(q))
        if not indices:
            card=_card(view,554,488,GOLD,h=108)
            put(card,'本帧未检出装甲板',22,39,24,GOLD)
            put(card,'可评真值用黄色轮廓标记',22,90,21,MUTED)
    reserved.extend(_bbox(t['points']) for t in row['tdt'])
    for order,i in enumerate(indices):
        label=chr(65+order)
        tdt,fyt,pose=row['tdt'][i],row['fyt'][i],row['pose'][i]
        corners=np.array(fyt['landmarks'])[[2,3,5,0]]
        outline(view,corners,3)
        compare=board_summary(row,i)
        status=compare['state'] if compare else 'ok'
        hint={'unmatched':'未匹配','class_error':'错类','no_pose':'无解'}.get(status)
        details=f"{label}   {_name(tdt['cls'])}   {fyt['confidence']:.0%}"
        if hint:
            details+='   '+hint
        _tag(view,_bbox(corners),reserved,details,BLUE if fyt['color'] else RED,GOLD if hint else CYAN)
        if len(indices)>2 and simulated and order<4:
            n=min(len(indices),4)
            _compact(view,image,row,order,i,(1342-12*(n-1))//n)
        elif order<2:
            _board(view,image,label,tdt,fyt,pose,554+order*674,compare,
                   row['board_2027'][i] if 'board_2027' in row else None,
                   row['chosen_by'][i] if 'chosen_by' in row else None)
    if simulated:
        for obj in missed:
            s=f"漏检   {_name(obj['cls'])}    {obj['range_m']:.2f} m"
            _tag(view,_bbox(obj['q']),reserved,s,GOLD,GOLD,below=True,size=19)
    for box,name,color in cars:
        _tag(view,box,reserved,name,color,color,below=True,size=18)
    return view
