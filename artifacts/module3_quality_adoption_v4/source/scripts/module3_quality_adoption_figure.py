"""Render the explicitly user-adopted v4 without rewriting the original experiment figure."""

from pathlib import Path
import html

from PIL import Image, ImageDraw, ImageFont


def main():
    from multimodal_ecommerce.dress_inference import read
    source = Path("artifacts/module3_dress_quality_v2")
    root = Path("artifacts/module3_quality_adoption_v4")
    decision = read(source / "decision.json")
    adoption = read(root / "user_acceptance.json")
    if decision["selected"] != "G0_quality" or adoption["basis"] != "explicit_user_acceptance":
        raise ValueError("This diagram requires the user's explicit v4 adoption")
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (1600, 1090), "#ffffff")
    draw = ImageDraw.Draw(im)
    font_path = Path("/System/Library/Fonts/Supplemental/Songti.ttc")
    font = lambda size: ImageFont.truetype(str(font_path), size=size)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1090" viewBox="0 0 1600 1090">',
           '<defs><marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8Z" fill="#718096"/></marker></defs>',
           '<rect width="1600" height="1090" fill="white"/>']

    def text(x, y, content, size=23, fill="#24364b", anchor="mm"):
        draw.text((x, y), content, font=font(size), fill=fill, anchor=anchor)
        ta = "middle" if anchor == "mm" else "start"
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{ta}" dominant-baseline="central" font-family="Songti SC, Noto Serif CJK SC, serif">{html.escape(content)}</text>')

    def rect(box, fill, stroke="#cbd5df", radius=15):
        draw.rounded_rectangle(box, radius=radius, fill=fill, outline=stroke, width=2)
        x0,y0,x1,y1=box
        svg.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>')

    def node(box, lines, fill="#e8f1fb", stroke="#93afcd", size=23):
        rect(box,fill,stroke)
        x0,y0,x1,y1=box
        for i,line in enumerate(lines):
            text((x0+x1)/2,(y0+y1)/2+(i-(len(lines)-1)/2)*30,line,size)

    def arrow(points):
        draw.line(points,fill="#718096",width=3)
        x,y=points[-1];px,py=points[-2]
        if x != px:
            s=1 if x>px else -1
            draw.polygon([(x,y),(x-10*s,y-5),(x-10*s,y+5)],fill="#718096")
        else:
            s=1 if y>py else -1
            draw.polygon([(x,y),(x-5,y-10*s),(x+5,y-10*s)],fill="#718096")
        coords=" ".join(f"{x},{y}" for x,y in points)
        svg.append(f'<polyline points="{coords}" fill="none" stroke="#718096" stroke-width="3" marker-end="url(#arrow)"/>')

    text(800,44,"模块三：已采用v4的当前开发主线",34)
    text(800,88,"预训练大模型＋服饰适配 · 三大类优先 · 原512／500／5000张真实推理",22,"#66788a")
    rect((35,125,1565,345),"#f8fafc","#d4dfe9",20)
    text(65,158,"当前默认v4：已采用质量分档评分，推理只接收图像",24,anchor="lm")
    node((65,205,225,300),["原始图像"])
    node((270,205,520,300),["GroundingDINO","真实检测与候选框"])
    node((565,205,815,300),["原生HQ-SAM","HQ-only轮廓"])
    node((860,205,1215,300),["上装／下装MLP16评分","连衣裙十阈值质量评分"],"#e6f3ec","#96b7a5")
    node((1260,205,1535,300),["三类实例分割结果","框、mask、类别与分数"],"#e6f3ec","#96b7a5")
    for a,b in [(225,270),(520,565),(815,860),(1215,1260)]:arrow([(a,252),(b,252)])

    rect((35,380,1565,1020),"#fcfcfd","#d4dfe9",20)
    text(65,415,"采用依据：六组开发对照与原5000图真实回归完成后，用户接受三项共同小幅提高",24,anchor="lm")
    node((65,545,295,660),["原512张训练图","原500张开发图"])
    node((335,545,600,660),["真实检测","HQ-SAM共享图像编码"])
    node((650,480,905,555),["G0：原始提示框"],size=22)
    node((650,575,905,650),["G5：仅连衣裙","提示框宽高＋5%"],size=22)
    node((650,670,905,745),["G10：仅连衣裙","提示框宽高＋10%"],size=22)
    node((955,545,1235,660),["二元／十阈值质量评分","仅拟合连衣裙线性头"],"#e6f3ec","#96b7a5",22)
    node((1280,545,1535,660),["六组开发对照","种子42选型 · 7复验"],"#fff2dd","#d6b77d",22)
    arrow([(295,603),(335,603)])
    for y in (518,613,708):
        arrow([(600,603),(625,603),(625,y),(650,y)])
        arrow([(905,y),(930,y),(930,603),(955,603)])
    arrow([(1235,603),(1280,603)])

    node((1100,820,1535,930),["冻结唯一诊断候选G0_quality","原5000图重新检测、编码与分割"],size=22)
    node((600,820,1035,930),["独立评测，预测入口不读GT","连衣裙三项小幅提高，轮廓不变"],"#fff2dd","#d6b77d",22)
    node((65,820,535,930),["三项共同小幅提高，用户明确采用","默认升级v4，保留v3对照"],"#e6f3ec","#96b7a5",23)
    arrow([(1408,660),(1408,820)])
    arrow([(1100,875),(1035,875)])
    arrow([(600,875),(535,875)])
    text(800,980,"上装／下装结果不变 · 不拼接上下装mask · 不改类别 · 不使用保留1000图或test",21,"#66788a")
    text(800,1055,"原自动升级条件未通过；用户接受共同小幅收益采用v4，原实验记录及v3保留。",22,"#536b64")
    svg.append("</svg>")
    (out / "module3_quality_mainline.svg").write_text("\n".join(svg)+"\n",encoding="utf-8")
    im.save(out / "module3_quality_mainline.png")
    print(out / "module3_quality_mainline.svg")
    print(out / "module3_quality_mainline.png")


if __name__ == "__main__":
    main()
