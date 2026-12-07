from pathlib import Path
import json
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path('/Users/macbook/Documents/Multimodal_E-commerce')
OUT = ROOT / 'docs/reports/20261129_模块三连衣裙两轮优化汇报.docx'
repair = json.loads((ROOT/'artifacts/module3_dress_repair_v1/evaluation/formal/metrics.json').read_text())
quality = json.loads((ROOT/'artifacts/module3_dress_quality_v2/evaluation/formal/metrics.json').read_text())
doc = Document()
sec = doc.sections[0]
sec.page_width,sec.page_height = Cm(21),Cm(29.7)
sec.top_margin=sec.bottom_margin=Cm(1.9)
sec.left_margin=sec.right_margin=Cm(2.1)
sec.footer_distance=Cm(.9)

def font(obj, bold=None):
    obj.font.name='Arial';obj.font.size=Pt(10.5);obj.font.color.rgb=RGBColor(0,0,0)
    if bold is not None: obj.font.bold=bold
    if hasattr(obj,'_element'):
        pr=obj._element.get_or_add_rPr()
        rf=pr.find(qn('w:rFonts'))
        if rf is None: rf=OxmlElement('w:rFonts');pr.insert(0,rf)
        for attr in list(rf.attrib):
            if 'Theme' in attr:del rf.attrib[attr]
        for k,v in [('ascii','Arial'),('hAnsi','Arial'),('eastAsia','宋体'),('cs','Arial')]: rf.set(qn('w:'+k),v)

for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
    st=doc.styles[name];font(st)
    f=st.paragraph_format;f.line_spacing=1;f.space_before=Pt(0);f.space_after=Pt(0)
    if name in ['Title','Heading 1','Heading 2']:st.font.bold=True
for st in doc.styles:
    if st.type in [1,2]:
        font(st)
        pp=st.element.find(qn('w:pPr'))
        if pp is not None:
            for b in list(pp.findall(qn('w:pBdr'))):pp.remove(b)

def para(text,bold=False,indent=True,align=None,after=6):
    p=doc.add_paragraph();p.paragraph_format.first_line_indent=Pt(21) if indent else Pt(0)
    p.paragraph_format.line_spacing=1;p.paragraph_format.space_after=Pt(after)
    if align is not None:p.alignment=align
    font(p.add_run(text),bold);return p

def head(text):
    p=doc.add_paragraph(text,'Heading 1');p.paragraph_format.space_before=Pt(7);p.paragraph_format.space_after=Pt(8)
    p.paragraph_format.keep_with_next=True
    for r in p.runs:font(r,True)
    return p

def table(headers, rows, widths=None):
    t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    if widths:
        for c,w in zip(t.columns,widths):c.width=Cm(w)
    for cell,s in zip(t.rows[0].cells,headers):cell.text=s
    for row in rows:
        for cell,s in zip(t.add_row().cells,row):cell.text=str(s)
    pr=t._tbl.tblPr
    borders=OxmlElement('w:tblBorders')
    for edge in ['top','left','bottom','right','insideH','insideV']:
        e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
    pr.append(borders)
    for i,row in enumerate(t.rows):
        cant=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(cant)
        if i==0:
            repeat=OxmlElement('w:tblHeader');row._tr.get_or_add_trPr().append(repeat)
        for j,c in enumerate(row.cells):
            if widths:c.width=Cm(widths[j])
            c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cp=c._tc.get_or_add_tcPr();m=OxmlElement('w:tcMar')
            for edge in ['top','bottom','left','right']:
                e=OxmlElement('w:'+edge);e.set(qn('w:w'),'75');e.set(qn('w:type'),'dxa');m.append(e)
            cp.append(m)
            sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'E6EDF5' if i==0 else ('F5F7FA' if i%2==0 else 'FFFFFF'));cp.append(sh)
            for p in c.paragraphs:
                p.paragraph_format.space_after=Pt(0);p.paragraph_format.line_spacing=1
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.CENTER
                for r in p.runs:font(r,i==0)
    doc.add_paragraph().paragraph_format.space_after=Pt(2)
    return t

def page():doc.add_page_break()
def pct(x):return f'{100*x:.2f}%'

# Page 1
p=doc.add_paragraph('模块三连衣裙两轮优化汇报','Title');p.alignment=WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after=Pt(8)
for r in p.runs:font(r,True)
para('阶段成果与后续优化建议    2026年11月29日',indent=False,align=WD_ALIGN_PARAGRAPH.CENTER,after=12)
head('一 目前结论与汇报范围')
para('围绕上级提出的“连衣裙是否被识别成上衣和裙子”这一问题，我们沿用预训练大模型与服饰适配的方向，完成两轮同规模实验。第一轮为连衣裙增加专门的评分方法，提升明显；第二轮进一步细化评分，并对扩大分割提示框进行对照，最终采用原框下的精细评分版本v4。')
para('同一5000张图上，连衣裙AP累计提高5.04个百分点，AP50累计提高6.33个百分点，AP75累计提高6.15个百分点，上装和下装指标保持不变。两轮收益均来自候选排序改善；尚未修复整件错类、检测漏检或轮廓边界。')
table(['指标','两轮前','第一轮 v3','第二轮 v4','累计变化'],[
    [label,pct(repair['baseline']['per_class']['3'][key]),pct(repair['candidate']['per_class']['3'][key]),pct(quality['candidate']['per_class']['3'][key]),f"+{100*(quality['candidate']['per_class']['3'][key]-repair['baseline']['per_class']['3'][key]):.2f}点"]
    for label,key in [('连衣裙AP','ap'),('连衣裙AP50','ap50'),('连衣裙AP75','ap75')]
    ]+[['总体AP',pct(repair['baseline']['mean_ap']),pct(repair['candidate']['mean_ap']),pct(quality['candidate']['mean_ap']),f"+{100*(quality['candidate']['mean_ap']-repair['baseline']['mean_ap']):.2f}点"]], [3.2,2.5,2.7,2.7,2.7])
para('AP综合考察不同轮廓重合要求下的表现；AP50的重合要求较宽，AP75更严格。AP同时受预测排序影响，数值上涨不一定代表分割边缘更准确。采用项目内十阈值、101点评测，非完整COCO协议。表中“点”指百分点，变化按未四舍五入数据计算。')
head('二 数据规模与技术环境')
table(['用途','每轮图片数','使用方式'],[['训练子集','512','只训练轻量评分头'],['开发集','500','比较方案并冻结唯一候选'],['已知回归集','5000','同图整体对照及错误分析']],[3.0,2.8,8.0])
para('每轮都按原清单完成6012张真实大模型推理；有检测候选时运行HQ-SAM编码与分割，空检测如实保留。官方划分未变，500与5000张图均已曝光，不能作为未见数据成绩；保留1000张和官方test未使用。')
para('技术栈为GroundingDINO Tiny、官方原生HQ-SAM ViT-B（HQ-only）及分类别轻量评分头。本机macOS ARM、CPU运行，Python 3.12.16、PyTorch 2.8.0、torchvision 0.23.0。大模型权重冻结，本轮未租服务器。',after=0)

# Page 2
page();head('三 第一轮优化 让连衣裙的正确候选排在前面')
para('原链路已经能生成不少完整连衣裙轮廓，但用于排序的检测分数并不总能反映“类别是否正确、分割是否合格”。因此第一轮先不动框、类别和mask，只为连衣裙增加轻量评分头，判断哪个候选更值得排在前面。')
para('训练仅使用512张官方train图片产生的真实候选。对每个候选提取36维图像和区域特征，以“类别正确且mask IoU达到0.5”为正例训练。最终分数由原检测分数与新评分各占一半组成；上装、下装继续沿用原评分头。')
para('我们比较了线性评分、较复杂的小型神经网络评分（MLP16），以及允许连衣裙与上下装之间改类的两种方案。固定种子42选型，种子7检查改善方向，均训练100轮。模型输入不接收真实标注，标注只用于训练监督和独立评测。')
table(['500图开发方案','连衣裙AP','连衣裙AP50','原开发条件'],[
['线性评分 D1','38.05%','51.97%','通过并选用'],['MLP16评分','37.69%','50.22%','通过'],['改类阈值0.8','37.95%','52.11%','未通过'],['改类阈值0.9','38.02%','51.92%','通过']],[4.9,3.0,3.0,2.9])
para('线性评分的连衣裙AP最高，且实现更简单，因此冻结为唯一候选。0.8阈值的改类方案使上下装退步；0.9阈值较保守，但连衣裙AP仍略低于线性评分。最终未启用类别纠正，也未把上下装mask合并。')
table(['5000图指标','优化前','第一轮 v3','变化'],[
    [label,pct(repair['baseline']['per_class']['3'][key]),pct(repair['candidate']['per_class']['3'][key]),f"+{100*(repair['candidate']['per_class']['3'][key]-repair['baseline']['per_class']['3'][key]):.2f}点"]
    for label,key in [('连衣裙AP','ap'),('连衣裙AP50','ap50'),('连衣裙AP75','ap75')]], [4.5,3.0,3.0,3.3])
para('第一轮开发集、5000图均通过预设条件，种子7改善方向一致，采用为v3。5000图中连衣裙仍为1398个标注目标、3475个预测候选，优化前后数量完全相同。')
para('这一轮的价值是把已有正确结果更好地利用起来，而不是找回了原先没有检出的衣物。漏检、错误类别和轮廓不足的数量没有因此减少，后续仍需分别解决。')

# Page 3
page();head('四 第二轮优化 评分更细是否能进一步改善')
para('第二轮在v3基础上同时验证两个问题：第一，能否让评分更接近真实轮廓质量；第二，检测框略紧时，适当放宽给HQ-SAM的提示框，能否补回裙摆和袖口。再次对原6012张图真实运行两套大模型，没有用上一轮缓存代替新推理。')
para('评分从“是否达到0.5重合度”改为“在0.50至0.95共10个阈值中通过多少个”。轮廓越精确，训练目标越高。分割提示框分别使用原框G0、宽高扩大5%的G5和扩大10%的G10，组合成六组有限对照；检测框本身不变。')
table(['500图开发方案','连衣裙AP','AP50','AP75'],[
['G0 原框＋二元评分','38.05%','51.97%','43.04%'],['G0 原框＋质量分档','38.25%','51.78%','43.33%'],['G5 扩框＋二元评分','37.03%','52.05%','41.41%'],['G5 扩框＋质量分档','37.29%','51.96%','41.77%'],['G10 扩框＋二元评分','35.47%','51.34%','39.45%'],['G10 扩框＋质量分档','35.88%','51.74%','39.71%']],[6.1,2.55,2.55,2.6])
para('扩框对少数图片有效，但整体不划算。在140件开发集连衣裙中，扩大5%后最佳轮廓IoU有43件提高、71件降低；扩大10%后有29件提高、85件降低。平均轮廓质量均下降，因此没有统一扩大提示框。')
para('按预先排序规则冻结原框质量分档G0_quality，在5000图完成对照：连衣裙AP提高0.3086个百分点，AP50提高0.0287个百分点，AP75提高0.3716个百分点。它保留全部框、类别、mask和候选集合，只改变分数。')
para('这一轮没有通过原自动升级条件：三项增幅均未达到1个百分点，500图开发AP50略降，种子7复验也未全部同向。随后根据明确采用决定，接受已知5000图上三项共同小幅上涨，将其设为当前v4；原未通过记录保留。该结果尚不能证明泛化收益稳定。')
para('轮廓独立核查中，5000图逐目标最佳同类IoU仍为0.7321，Dice仍为0.7855，覆盖率仍为84.41%。第二轮完整队列约5.47小时；公开推理入口核对完成，47项相关测试通过。')
para('跨图排序的改善可以提高整体AP，即使单图轮廓完全相同。因此本轮不以“边界变精细”作为结论；下一步应转向现有候选中的错类问题。',after=0)

# Page 4
page();head('五 剩余问题与下一阶段建议')
para('当前三大类指标中，连衣裙仍是最弱一类：v4的AP为43.04%，低于上装52.15%和下装45.60%；AP50为59.58%，也低于上装73.81%和下装74.33%。下一阶段继续以连衣裙为重点，同时保护上下装已有成绩。')
table(['5000图连衣裙诊断','目标或事件数','含义'],[
['缺少正确且轮廓达标候选','218／1398','当前未被正确候选覆盖'],['上述目标中已有整件错类候选','185','轮廓已够好，类别错误'],['缺少覆盖整件的候选框','22','需针对性补充整件检测'],['疑似上下装拆分事件','327','仅为几何筛查'],['缺少正确候选且疑似拆分','22','应逐图核查确认']],[6.0,2.7,5.1])
para('这些诊断事件可重叠，不能相加，也不等同于AP的一对一漏检数量。185件约占218件的85%，说明整件错类值得优先处理；327个疑似拆分不能直接视为327件确认错误。正常叠穿、多人图与真实上下装搭配都可能触发几何规则。')
para('建议第一步先做整件类别核验。以当前v4为冻结基线，从train中整理“整件连衣裙被标成上装或下装”的候选，并补足真实上下装搭配、叠穿等容易误改的负例。先仅改类别，不改框和mask，对照验证是否能修复上述185件中的一部分；旧D2已出现退步，不能直接把它重新打开。')
para('第二步再处理缺少整件候选的场景。仅对固定触发条件成立的图片增加整件连衣裙文本检测，并由HQ-SAM重新分割。单独比较补检前后，检查是否找回整件裙装，以及是否把真实上衣加半身裙误认为连衣裙；不靠上下位置关系直接拼接mask。')
para('第三步完成整体确认。建议继续沿用原512张train、500张开发图和5000张已知回归图；每轮需要运行大模型的实验均保留真实调用收据。在开发图选定唯一方案后冻结，5000图只作回归；若要判断泛化，再单独启用保留1000图，提前锁定规则，不在其上继续调参。')
para('建议与上级确认：是否优先推进整件类别核验，再做补检；是否继续接受小幅收益，还是预设最小增幅；对误把真实上下装判成连衣裙，容忍度应多低。指标报告同时列连衣裙AP、AP50、AP75、错类修复数、误改数，以及上装和下装的变化。')
para('依据为两轮本地实验报告、完整指标与v4采用记录，路径分别位于artifacts下的module3_dress_repair_v1、module3_dress_quality_v2、module3_quality_adoption_v4。代码与报告已同步GitHub module3-dev；main README已同步最新主线。',after=0)

# Running page numbers. All type is 12 pt, Chinese Song and Latin Arial.
f=sec.footer.paragraphs[0];f.alignment=WD_ALIGN_PARAGRAPH.CENTER
font(f.add_run('第 '));r=f.add_run();font(r)
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');r._r.addnext(field)
font(f.add_run(' 页'))
doc.core_properties.title='模块三连衣裙两轮优化汇报'
doc.core_properties.subject='同规模真实推理结果与后续优化建议'
doc.core_properties.author=''
OUT.parent.mkdir(parents=True,exist_ok=True)
doc.save(OUT)
print(OUT)
