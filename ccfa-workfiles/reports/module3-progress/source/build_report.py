"""Current module-three briefing from sealed results; reuse the existing report renderer."""
from pathlib import Path
import hashlib, json, math, re, subprocess, sys
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.graphics.shapes import Drawing,Rect,String,Line,Polygon
from reportlab.graphics import renderPDF
from reportlab.lib.colors import HexColor

ROOT=Path(__file__).resolve().parents[4]
W=Path(__file__).resolve().parents[1];B=W/'build';B.mkdir(parents=True,exist_ok=True)
OUT=ROOT/'docs/reports/模块三阶段汇报.docx';OUT.parent.mkdir(exist_ok=True)
RUNTIME=Path(sys.argv[1])
ART=ROOT/'artifacts/module3_ap50_formal_v1'
M=json.loads((ART/'metrics.json').read_text(encoding='utf-8'))
assert json.loads((ART/'state.json').read_text(encoding='utf-8'))['status']=='completed'
pdfmetrics.registerFont(TTFont('Arial','/System/Library/Fonts/Supplemental/Arial.ttf'))
pdfmetrics.registerFont(TTFont('Song','/System/Library/Fonts/Supplemental/Songti.ttc',subfontIndex=4))
blue='#426B91';teal='#287E76';ink='#202B35'
def txt(d,x,y,s,size=10.5,color=ink,center=True):
 spans=[(a,'Arial' if ord(a[0])<128 else 'Song') for a in re.findall(r'[\x00-\x7f]+|[^\x00-\x7f]+',s)]
 width=sum(pdfmetrics.stringWidth(a,f,size) for a,f in spans);pos=x-width/2 if center else x
 for a,f in spans:
  d.add(String(pos,y,a,fontName=f,fontSize=size,fillColor=HexColor(color)));pos+=pdfmetrics.stringWidth(a,f,size)
def route(d,points,color=blue,dash=False,arrow=True):
 for a,b in zip(points,points[1:]):d.add(Line(*a,*b,strokeColor=HexColor(color),strokeWidth=.9,strokeDashArray=[4,3] if dash else None))
 if arrow:
  a,b=points[-2:];angle=math.atan2(b[1]-a[1],b[0]-a[0]);l=5
  d.add(Polygon([*b,b[0]-l*math.cos(angle-.45),b[1]-l*math.sin(angle-.45),b[0]-l*math.cos(angle+.45),b[1]-l*math.sin(angle+.45)],fillColor=HexColor(color),strokeColor=None))
def node(d,x,y,w,h,labels,kind='blue'):
 fill,edge={'blue':('#EEF4FA',blue),'teal':('#EAF5F1',teal),'gray':('#F3F5F7','#7A8792')}[kind]
 d.add(Rect(x,y,w,h,rx=4,ry=4,fillColor=HexColor(fill),strokeColor=HexColor(edge),strokeWidth=.8))
 for i,label in enumerate(labels):
  width=sum(pdfmetrics.stringWidth(a,'Arial' if ord(a[0])<128 else 'Song',10.5) for a in re.findall(r'[\x00-\x7f]+|[^\x00-\x7f]+',label))
  assert width<=w-12,(label,width,w)
  txt(d,x+w/2,y+h/2+(len(labels)-1)*7.5-3.5-i*15,label)
def savefig(d,name):
 renderPDF.drawToFile(d,str(B/(name+'.pdf')))
 subprocess.run([str(RUNTIME/'bin/override/pdftoppm'),'-singlefile','-r','240','-png',str(B/(name+'.pdf')),str(B/name)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
d=Drawing(480,350)
node(d,12,256,84,44,['输入原图','只输入图片'])
node(d,120,256,146,44,['服饰检测','GroundingDINO'])
node(d,294,256,160,44,['高质量分割','HQ-SAM  HQ-only'])
route(d,[(96,278),(120,278)]);route(d,[(266,278),(294,278)]);txt(d,280,306,'原图与框')
node(d,120,178,334,44,['提取36项图像与预测特征','原分数 短语分数 轮廓形状 颜色与质量'])
route(d,[(54,256),(54,200),(120,200)]);txt(d,85,208,'像素')
route(d,[(193,256),(193,222)]);txt(d,252,237,'类别与原分数')
route(d,[(374,256),(374,222)]);txt(d,409,237,'轮廓')
node(d,12,92,136,46,['上装质量评分','两种分数各占一半'],'teal')
node(d,165,92,136,46,['下装质量评分','两种分数各占一半'],'teal')
node(d,318,92,136,46,['连衣裙保留原分','不使用评分头'],'gray')
route(d,[(193,178),(193,158)],teal,arrow=False);route(d,[(80,158),(233,158)],teal,arrow=False)
route(d,[(80,158),(80,138)],teal);route(d,[(233,158),(233,138)],teal)
route(d,[(193,300),(193,320),(470,320),(470,115),(454,115)],'#7A8792',dash=True);txt(d,340,329,'连衣裙沿用原分数',color='#586570')
node(d,120,10,334,42,['输出三大类服饰结果','位置 轮廓 最终分数与来源'],'gray')
for x in (80,233,386):route(d,[(x,92),(x,72)],teal,arrow=False)
route(d,[(80,72),(386,72)],teal,arrow=False);route(d,[(287,72),(287,52)],teal)
savefig(d,'architecture')
d=Drawing(480,190)
node(d,12,145,140,38,['训练图像','官方训练集512张'])
node(d,171,145,140,38,['固定候选与区域特征','检测分割模型冻结'])
node(d,330,145,140,38,['训练两个评分头','只用训练数据'],'teal')
route(d,[(152,164),(171,164)]);route(d,[(311,164),(330,164)])
node(d,12,98,140,28,['训练标注'],'gray')
route(d,[(152,112),(400,112),(400,145)],teal,dash=True);txt(d,276,117,'构造学习目标',color=teal)
node(d,12,63,140,28,['验证标注'],'gray')
route(d,[(152,77),(400,77),(400,50)],blue,dash=True);txt(d,276,82,'只用于独立评测')
node(d,12,12,140,38,['原5000张验证图','清单保持不变'])
node(d,171,12,140,38,['当前主线生成预测','只读取图像'])
node(d,330,12,140,38,['独立评测','总体 逐类 分组'])
route(d,[(152,31),(171,31)]);route(d,[(311,31),(330,31)])
savefig(d,'evaluation_logic')

D=Document();sec=D.sections[0];sec.page_width=Inches(8.2677165);sec.page_height=Inches(11.6929134)
sec.top_margin=Inches(.72);sec.bottom_margin=Inches(.70);sec.left_margin=Inches(.8);sec.right_margin=Inches(.8)
sec.header_distance=Inches(.3);sec.footer_distance=Inches(.3)
for st in D.styles:
 if st.type==1 or st.type==2:
  st.font.name='Arial';st.font.size=Pt(10.5);st.font.color.rgb=__import__('docx').shared.RGBColor(0,0,0)
  rp=st.element.get_or_add_rPr();rf=rp.find(qn('w:rFonts'))
  if rf is None:rf=OxmlElement('w:rFonts');rp.insert(0,rf)
  for k,v in [('ascii','Arial'),('hAnsi','Arial'),('eastAsia','SimSun'),('cs','Arial')]:rf.set(qn('w:'+k),v)
normal=D.styles['Normal'];normal.paragraph_format.line_spacing=1;normal.paragraph_format.space_after=Pt(0);normal.paragraph_format.space_before=Pt(0);normal.paragraph_format.first_line_indent=Pt(21)
for n in ['Title','Heading 1','Heading 2','Caption']:
 st=D.styles[n];st.font.size=Pt(10.5);st.paragraph_format.line_spacing=1;st.paragraph_format.space_before=Pt(6 if n.startswith('Heading') else 0);st.paragraph_format.space_after=Pt(4 if n.startswith('Heading') else 0);st.paragraph_format.first_line_indent=Pt(0)
D.styles['Title'].font.bold=True
for n in ['Heading 1','Heading 2']:D.styles[n].font.bold=True

def fmt_run(r,bold=False):
 r.font.name='Arial';r.font.size=Pt(10.5);r.bold=bold
 rf=r._element.get_or_add_rPr().find(qn('w:rFonts'))
 if rf is None:rf=OxmlElement('w:rFonts');r._element.get_or_add_rPr().insert(0,rf)
 for k,v in [('ascii','Arial'),('hAnsi','Arial'),('eastAsia','SimSun'),('cs','Arial')]:rf.set(qn('w:'+k),v)
 return r

def para(text,style=None,indent=True):
 p=D.add_paragraph(style=style);fmt_run(p.add_run(text))
 p.paragraph_format.line_spacing=1;p.paragraph_format.space_after=Pt(0)
 if indent:
  p.paragraph_format.first_line_indent=Pt(21)
  ind=p._p.get_or_add_pPr().find(qn('w:ind'))
  ind.set(qn('w:firstLineChars'),'200')
 else:p.paragraph_format.first_line_indent=Pt(0)
 return p

def head(s):
 p=para(s,'Heading 1',False);p.runs[0].bold=True;return p

def figure(name,caption):
 p=D.add_paragraph();p.paragraph_format.first_line_indent=Pt(0);p.paragraph_format.space_before=Pt(4);p.paragraph_format.space_after=Pt(0);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
 p.add_run().add_picture(str(B/(name+'.png')),width=Pt(480));p.paragraph_format.keep_with_next=True
 p=para(caption,'Caption',False);p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.space_after=Pt(4)

def table(headers,rows,widths):
 t=D.add_table(rows=1, cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
 for c,w in zip(t.columns,widths):c.width=Inches(w)
 for vals,cells in [(headers,t.rows[0].cells)]+[(row,t.add_row().cells) for row in rows]:
  ishead=vals is headers
  for i,(v,c) in enumerate(zip(vals,cells)):
   c.width=Inches(widths[i]);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   tc=c._tc.get_or_add_tcPr();border=OxmlElement('w:tcBorders')
   for k in ['top','left','bottom','right']:
    z=OxmlElement('w:'+k);z.set(qn('w:val'),'single');z.set(qn('w:sz'),'4');z.set(qn('w:color'),'D9D9D9');border.append(z)
   tc.append(border)
   mar=OxmlElement('w:tcMar')
   for k in ['top','left','bottom','right']:
    z=OxmlElement('w:'+k);z.set(qn('w:w'),'65');z.set(qn('w:type'),'dxa');mar.append(z)
   tc.append(mar)
   if ishead:
    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'EAF0F8');tc.append(sh)
   p=c.paragraphs[0];p.paragraph_format.first_line_indent=Pt(0);p.paragraph_format.line_spacing=1;p.paragraph_format.space_after=Pt(0);p.alignment=WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
   fmt_run(p.add_run(str(v)),ishead)
 for row in t.rows:
  trpr=row._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
 t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
 para('',indent=False)
 return t

def newpage():D.add_page_break()

p=para('模块三开发进度汇报','Title',False);p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.runs[0].bold=True
p=para('截至2026年11月27日  当前版本 H1_AP50',indent=False);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
head('一 当前进度与主要结论')
para('模块三已经形成可运行的三大类服饰分割主线，并完成同一批5000张图片的更新与评测。当前方案先寻找衣服，再描出轮廓，最后分别调整上装、下装结果的可靠性排序。总体AP达到45.25%，上装AP50为73.81%、下装为74.33%，两项均超过同图旧Mask R-CNN。新方法已进入默认工程入口。')
para('目前完成的是上装、下装、连衣裙三大类的定位、分割与评测。13类二级识别、语言引导局部定位、服饰属性和证据问答仍属于后续工作，不能把三大类链路跑通等同于模块三全部能力已经交付。')
p=para('表1 相同5000张图片上的整体与重点指标','Caption',False);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
rows=[]
for key,label in [('legacy','旧Mask R-CNN'),('grounded','预训练融合 B0'),('H1','HQ-only原评分 H1'),('H1_AP50','当前主线 H1_AP50')]:
 m=M[key];rows.append([label,f"{m['mean_ap']:.2%}",f"{m['ap50']:.2%}",f"{m['per_class']['1']['ap50']:.2%}",f"{m['per_class']['2']['ap50']:.2%}"])
table(['方案','总体AP','总体AP50','上装AP50','下装AP50'],rows,[2.28,1.0967,1.0967,1.0967,1.0965])
para('相对原预训练融合基线B0，当前总体AP提高7.21个百分点，上装AP50提高16.06个百分点，下装提高5.60个百分点。所有数字来自相同5000张图片和8192个服饰目标，500张开发图的成绩另行保留，没有复制成5000图结果。')
head('开发主线如何逐步收敛')
para('前期使用Mask R-CNN完成数据整理、训练恢复、独立预测和评测等工程工作。此后按上级建议，开发方向调整为“预训练大模型＋服饰适配、先做好顶层三大类”，继续复用已经整理好的数据与评测程序。旧模型停止追加训练，保留为历史参照。')
para('预训练融合方案的总体AP有所提高，但上装AP50和部分下装指标下降。提示词与类别打分聚合的对照没有达到升级条件，因此进一步拆开检查检测、轮廓和排序。先采用HQ-only输出保留较好的轮廓，再用官方训练标注学习分类别评分，逐步解决高分结果不够可靠的问题。')
para('评分方法在固定500张开发图上通过两个随机起点的复验后，按最新决定直接合并默认主线，跳过保留1000图确认，并完成原5000图更新。这一阶段没有重新训练大模型，也没有在5000图上重新挑选评分模型或调整混合比例。')

newpage();head('二 技术栈环境与数据')
para('当前链路的三项分工比较清晰：检测模型负责“衣服在哪里、属于哪一大类”，分割模型负责“轮廓覆盖哪些像素”，小评分头负责“哪些已有结果更值得排在前面”。评分不修改已有框、类别或分割轮廓。')
p=para('表2 当前主线技术栈','Caption',False);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
table(['层次','实际组件','承担的工作'],[
 ['开发与计算','Python 3.12.16\nPyTorch 2.8.0','组织推理、评分和工程入口'],
 ['模型加载','Transformers 4.57.1\ntorchvision 0.23.0\ntimm 1.0.22','加载与运行已有视觉模型'],
 ['服饰检测','GroundingDINO Tiny','输出服饰框、类别与原分数'],
 ['高质量分割','原生HQ-SAM ViT-B\nHQ-only输出','根据原图和候选框生成轮廓'],
 ['分类别评分','上装、下装各一个MLP16','仅1218个学习参数，调整排序'],
 ['数据与评测','NumPy 2.5.3\nPillow 12.3.0\nJSONL与压缩NPZ','保存清单、轮廓、收据及指标']
],[1.15,2.52,2.9967])
para('运行记录为macOS 15.6.1、arm64架构，本机48GiB内存、14个物理CPU核。本次5000图使用四个独立进程、每进程两线程，实际经过84.07分钟完成。单进程历史峰值内存约5.69GiB，未把四进程峰值相加当作实测总峰值。')
para('本批处理复用已有检测框，只重算HQ-only轮廓与评分。各进程处理时间累计约5.54小时，与84.07分钟的实际经过时间是两种口径，均不能直接当作完整在线单图推理速度。')
p=para('表3 官方数据划分保持不变','Caption',False);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
table(['官方划分','图像数量','当前用途'],[['训练集','191,961','其中189,381张通过当前质量筛选'],['验证集','32,153','开发比较与效果评测'],['测试集','62,629','无本地标注，本轮未使用']],[1.2,1.3,4.1667])
para('训练与验证约为85.7%与14.3%，没有重新随机切分。训练集中2580张图片未进入当前可用范围，原文件和问题记录保留。原13类标注映射为上装、下装、连衣裙三大类，原始标签、多边形、遮挡、视角与来源信息仍可追溯。')
para('本次评分只使用官方train内固定512张图，含848个服饰目标；500张开发图用于选型，历史5000图用于主线应用与诊断。保留1000图没有运行，官方test没有参与训练、选型或推理。')

newpage();head('三 当前开发逻辑结构')
para('图1展示实际默认推理链路。原图先经过服饰检测和高质量分割，得到每个候选的框、类别、原分数与轮廓，再提取形状、颜色等区域特征。上装与下装分别进入自己的评分头，连衣裙直接沿用原检测分数。')
figure('architecture','图1 当前主线的中文逻辑结构')
para('上装和下装的最终分数由原检测分数与学习分各占一半组成。学习目标来自真实训练标注：把类别正确、轮廓重合达到50%的候选排得更靠前。原生分割质量分只是输入特征之一，没有未经学习就直接与检测分数相乘。')
para('评分阶段保留原候选集合、框、类别、轮廓和实例顺序，不再次做筛框或截断。连衣裙不进入评分头，因此相对同图H1的AP、AP50、AP75保持完全一致。可靠结果靠前能够提高AP，但不能找回原本未检出的衣服，也不能直接纠正错类。')
para('工程默认入口仍是scripts/module3_selected.py，默认读取configs/module3_selected_v2.json；既支持单张图片，也支持多张图片。原H1配置与B0复现入口保留，新结果保存到独立目录，旧数字与旧报告不被改写。')

newpage();head('四 实验设计与效果对比')
para('训练侧只拟合两个很小的评分网络，检测和分割模型保持冻结。每类比较线性评分与16单元小网络，使用42、7两个随机种子，各固定训练100轮；标准化参数仅从训练图计算。两个种子都改善后才保留该类候选，最终两类均选择小网络，并统一导出种子42，没有逐类挑最高的种子。')
figure('evaluation_logic','图2 训练标注与验证标注的使用位置')
para('500张开发图中，上装AP50从55.75%升至69.20%，下装从69.69%升至75.24%；另一种子分别为69.16%、75.34%。随后直接在原5000图应用冻结方法：复用原检测，真实重算HQ-only轮廓，再分别计算原评分H1与新主线的成绩。')
p=para('表4 相同5000图上的分类别结果','Caption',False);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
rows=[]
for category,label in [('1','上装'),('2','下装'),('3','连衣裙')]:
 for metric in ('ap','ap50','ap75'):
  rows.append([label,metric.upper()]+[f"{M[k]['per_class'][category][metric]:.2%}" for k in ('legacy','grounded','H1','H1_AP50')])
table(['类别','指标','旧监督模型','预训练B0','HQ-only H1','当前主线'],rows,[.72,.69,1.3142,1.3142,1.3142,1.3141])
para('AP综合50%至95%多档轮廓重合要求，AP50使用50%门槛，AP75更严格，三项均越高越好，不能当作简单识别正确率。这里采用项目内评测器，与完整官方COCO协议有区别；旧监督模型与预训练链路的缩放和筛选设置不同，属于完整方案比较。H1与当前主线则固定同一轮廓与类别，隔离了评分头的贡献。')

newpage();head('五 工程交付与后续方向')
p=para('表5 当前工程交付状态','Caption',False);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
table(['交付项','状态','实际证据'],[
 ['统一数据与清单','已完成','v2数据、官方划分与文件指纹保留'],
 ['默认主线合并','已完成','v2入口与已评测候选的输出精确一致'],
 ['5000图应用','已完成','5000张图、8192个GT、14249个预测'],
 ['相关回归','通过','30项相关测试及静态检查通过'],
 ['缓存恢复','通过','禁止重推理和训练后，5012份文件不变'],
 ['二级识别与问答','待开发','13类、局部定位、属性与问答尚未交付']
],[1.58,.78,4.3067])
para('5000份新预测的框、类别、短语和原分数均与旧检测缓存精确一致，所有轮廓为本次真实生成的HQ-only输出。另核对一张历史图片，使用检测缓存与完整默认主线重新推理的所有输出完全一致。恢复核验用时14.09秒，只复用已经提交的结果，不能当作首次处理耗时。')
para('评分头相对同图H1使上装AP50提高14.77个百分点、下装提高4.78个百分点。前100个高分预测中的正确匹配数，上装由59增至90，下装由92增至97，说明本次收益主要来自更可靠的排序。整体轮廓IoU为0.71976、Dice为0.77389，框IoU为0.76754；评分顺序会轻微影响一对一匹配统计，不能据此说评分头画出了新的轮廓。')
para('当前重点目标已经改善，但下装AP75为47.24%，仍比同图旧模型48.31%低1.07个百分点。漏检、错类与局部边界问题也继续存在。5000图是此前已用于分析的诊断集，当前结果反映这一范围内的表现；完整32153张验证集评测、独立未见数据确认和正式业务验收仍未开展。')
para('后续继续沿用当前主线，先区分剩余问题来自检测覆盖、类别判断还是轮廓，再安排相应的服饰适配；随后推进13类二级识别、语言局部定位、FashionAI八类属性与证据约束问答。按当前决定，不重新安排已经取消的1000图确认。')
head('主要证据与工程入口')
para('5000图指标、质量和运行记录位于artifacts/module3_ap50_formal_v1/，核心文件为metrics.json、quality_receipt.json、run_receipt.json和resume_receipt.json。512张训练及500张开发图的前序记录位于artifacts/module3_ap50_v1/。')
para('统一进度见docs/module3_status.md，当前运行方式见docs/module3_mainline.md。历史模型、前序实验与原基线Word报告保留。此次工作在本地完成，尚未上传GitHub。')
# Header/footer, all 10.5pt, Arial latin + SimSun east Asia.
h=sec.header.paragraphs[0];h.paragraph_format.first_line_indent=Pt(0);h.alignment=WD_ALIGN_PARAGRAPH.RIGHT;fmt_run(h.add_run('模块三阶段汇报'))
f=sec.footer.paragraphs[0];f.paragraph_format.first_line_indent=Pt(0);f.alignment=WD_ALIGN_PARAGRAPH.CENTER
fmt_run(f.add_run('第 '));rr=fmt_run(f.add_run());fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');rr._r.addnext(fld);fmt_run(f.add_run(' 页'))
# Prevent default theme/extra heading font sizes, enable single spacing everywhere.
for part in [D.part,sec.header.part,sec.footer.part]:
 for rp in part.element.iter(qn('w:rPr')):
  for key in ['sz','szCs']:
   z=rp.find(qn('w:'+key))
   if z is None:z=OxmlElement('w:'+key);rp.append(z)
   z.set(qn('w:val'),'21')
D.core_properties.title='模块三开发进度汇报';D.core_properties.subject='截至2026年11月27日的主线合并与5000图实测进度';D.core_properties.author='';D.core_properties.comments=''
for part in [D.part,sec.header.part,sec.footer.part]:
 for elem in list(part.element.iter(qn('w:pBdr'))):elem.getparent().remove(elem)
for elem in list(D.styles.element.iter(qn('w:pBdr'))):elem.getparent().remove(elem)
for part in [D.part,sec.header.part,sec.footer.part]:
 for rf in part.element.iter(qn('w:rFonts')):
  for attr in list(rf.attrib):
   if attr.endswith('Theme'):del rf.attrib[attr]
for rf in D.styles.element.iter(qn('w:rFonts')):
 for attr in list(rf.attrib):
  if attr.endswith('Theme'):del rf.attrib[attr]
D.save(OUT)

sources=[ART/name for name in ('metrics.json','state.json','run_receipt.json','quality_receipt.json','resume_receipt.json','environment.json')]
sources.append(ROOT/'data/module3_segmentation_official_v2/scan_report.json')
record=dict(output=str(OUT.relative_to(ROOT)),intended_pages=5,source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},font_size_pt=10.5,word_chinese='SimSun',word_english='Arial',figure_chinese='Songti SC Regular preview fallback',body_first_line_chars=2,line_spacing=1,figures=['architecture.pdf','evaluation_logic.pdf'])
(B/'content_receipt.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(W/'source/design-notes.txt').write_text('Current 5000-image method and result update; existing report drawing code reused. Chinese graph labels and data/GT separation follow docs/module3_architecture.md and actual APIs. All figure text 10.5pt at 480pt physical insertion width; DOCX SimSun/Arial, firstLineChars=200, single spacing. No new experiments. Current source values are traced in build/content_receipt.json.\n',encoding='utf-8')
print(OUT)
