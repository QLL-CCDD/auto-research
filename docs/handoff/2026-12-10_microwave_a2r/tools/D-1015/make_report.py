import base64, io
from pathlib import Path
from PIL import Image

def b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()

def jpg(path, w=1500):
    im = Image.open(path).convert("RGB")
    if im.width > w:
        im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()

def video(path, caption):
    return (f'<figure><video controls autoplay muted loop playsinline src="data:video/mp4;base64,{b64(path)}"></video>'
            f"<figcaption>{caption}</figcaption></figure>")

def img(path, caption):
    return f'<figure><img src="data:image/jpeg;base64,{jpg(path)}"><figcaption>{caption}</figcaption></figure>'

html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>按微波炉启动键 · 建库前确认</title>
<style>body{{font-family:-apple-system,"PingFang SC","Noto Sans CJK SC",sans-serif;max-width:1000px;margin:0 auto;padding:16px;line-height:1.7;color:#222}}
h1{{font-size:1.5em}}h2{{font-size:1.15em;border-left:4px solid #8a5a36;padding-left:8px;margin-top:1.6em}}
video,img{{width:100%;border-radius:6px}}figure{{margin:12px 0}}figcaption{{color:#666;font-size:.9em}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:6px 10px;text-align:left}}
.box{{background:#faf5ef;border-radius:8px;padding:10px 16px}}</style></head><body>
<h1>双臂按微波炉启动键 · 建库前确认（2026-12-10 更新：新摆放框）</h1>
<div class="box"><b>结论：</b>脚本专家在<b>新的、大得多的摆放范围</b>内过线（宽范围 380 / 384 = 99.0%），请确认两件事后开建起点库：
① 在原资产的面板上补一个可按的启动键；② 起点的分布范围。起点库和强化学习都还没开始。</div>
<p>动作：门关着并锁住、碗在转盘上；右臂合拢两指，对准面板上的启动键按下去，松手后整只手退到面板外 10 厘米以上。左臂不动。</p>
<h2>专家实拍（三段，960×720 路径追踪）</h2>
{video("rv5s/nominal_yaw-97_success.mp4", "标准摆放（偏航 −97°）：指尖对准绿色启动键按下、弹回、撤离（右上角小图是俯视）。")}
{video("rv5s/yaw-132_x0.64y-0.48_success.mp4", "范围一端：微波炉偏航 −132°、偏向右侧：同样一次按到。")}
{video("rv5s/yaw-66_x0.64y-0.38_success.mp4", "范围另一端：微波炉偏航 −66°：同样一次按到。")}
<h2>结果</h2>
<table><tr><th>检查</th><th>结果</th></tr>
<tr><td>标准摆放</td><td>64 / 64 成功</td></tr>
<tr><td>随机摆放（新框，三批共 384 次）</td><td>380 / 384 = 99.0%（4 次未在时限内完成，其余成功），p95 14.4 秒，两臂无碰撞</td></tr>
<tr><td>乱动机械臂</td><td>0% 成功</td></tr></table>
<h2>覆盖范围：新旧对比</h2>
<table><tr><th>项</th><th>旧框</th><th>新框</th></tr>
<tr><td>摆放面积</td><td>±5 × ±3 厘米</td><td>约 13 倍（前后 0.50–0.82 米，左右 0.54 米宽）</td></tr>
<tr><td>朝向范围</td><td>19°</td><td>75°（−135° 到 −60°）</td></tr>
<tr><td>占规定工作区比例（工具口径）</td><td>0.1%</td><td>5.2%</td></tr></table>
<figure><img src="data:image/jpeg;base64,{jpg("v5b/wide/placement_heatmap.png")}"><figcaption>新框内 384 次随机摆放的成功分布：绿点成功，红叉为 4 次未完成，集中在最远处边缘。</figcaption></figure>
<h2>请确认 ①：补的启动键</h2>
<p>原资产的启动键只是面板上的印刷图案，按不动。我在印字的同一位置补了一个带弹簧的按键（行程 3 毫米，按到底约 3.6 牛），
表面贴的是原图案的那一块；微波炉其余部分没改。面板上另有一个显示屏位置的指示点，让策略知道“已经启动了”。
做法与电饭煲煮饭键一致。门开着去按的 16 次都没有启动。</p>
<h2>请确认 ②：起点分布</h2>
{img("bank_preview.png", "拟建 8000 条起点（aug=0.0）：微波炉位置、朝向、碗、启动键的分布，以及专家轨迹上三类起点的大致占比。")}
{img("v5b/workspace_layout.png", "占地俯视图：绿框为新摆放框，微波炉扫过的范围离两个底座至少 0.203 米。")}
<p><b>说明：</b>四道微波炉题共用同一套摆放；新框已按物理可达取到最大范围，未为凑成功率收窄。</p>
<p>Issue 编号：#1015<br>PR 编号：#1105</p>
</body></html>"""
out = Path("按微波炉启动键-建库前确认-2026-12-10.html")
out.write_text(html, encoding="utf-8")
import re
text = re.sub(r"<style.*?</style>|data:[^\"]+|<[^>]+>", "", html, flags=re.S)
print(out, round(out.stat().st_size / 1e6, 2), "MB; text chars", len(re.sub(r"\s", "", text)))
