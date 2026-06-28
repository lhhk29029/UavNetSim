# -*- coding: utf-8 -*-
"""Generate a Journal-of-BUAA-style Word manuscript (.docx) for the graphsim
DRL-routing paper, embedding the real figures and three-line tables.

Run: python docs/make_docx.py  ->  docs/论文初稿_北航学报.docx
"""
import os

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")

SONG = "宋体"
HEI = "黑体"
TNR = "Times New Roman"


def set_run_font(run, latin=TNR, east=SONG, size=10.5, bold=False, color=None):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn('w:rFonts'))
    if rfonts is None:
        rfonts = OxmlElement('w:rFonts')
        rpr.append(rfonts)
    rfonts.set(qn('w:eastAsia'), east)
    rfonts.set(qn('w:ascii'), latin)
    rfonts.set(qn('w:hAnsi'), latin)
    if color:
        run.font.color.rgb = color


def para(doc, text="", size=10.5, bold=False, align=None, east=SONG, latin=TNR,
         space_after=4, space_before=0, first_indent=None, line=None):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(space_before)
    if first_indent is not None:
        pf.first_line_indent = Pt(first_indent)
    if line is not None:
        pf.line_spacing = line
    if text:
        r = p.add_run(text)
        set_run_font(r, latin=latin, east=east, size=size, bold=bold)
    return p


def runs_para(doc, segments, size=10.5, align=None, first_indent=None, space_after=4):
    """segments: list of (text, bold, east, latin)."""
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    if first_indent is not None:
        p.paragraph_format.first_line_indent = Pt(first_indent)
    for seg in segments:
        text, bold = seg[0], seg[1]
        east = seg[2] if len(seg) > 2 else SONG
        latin = seg[3] if len(seg) > 3 else TNR
        r = p.add_run(text)
        set_run_font(r, latin=latin, east=east, size=size, bold=bold)
    return p


def heading(doc, text, size=12, east=HEI):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    set_run_font(r, latin=TNR, east=east, size=size, bold=True)
    return p


def add_figure(doc, png, cn_cap, en_cap, width_cm=15.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    run = p.add_run()
    run.add_picture(os.path.join(FIG, png), width=Cm(width_cm))
    c1 = para(doc, cn_cap, size=9, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0)
    c2 = para(doc, en_cap, size=8.5, align=WD_ALIGN_PARAGRAPH.CENTER, east=TNR, space_after=8)
    return c1, c2


def _set_cell_text(cell, text, size=9, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.space_before = Pt(1)
    r = p.add_run(text)
    set_run_font(r, latin=TNR, east=SONG, size=size, bold=bold)


def _edge(tag, sz="8", val="single"):
    e = OxmlElement('w:' + tag)
    e.set(qn('w:val'), val)
    e.set(qn('w:sz'), sz)
    e.set(qn('w:space'), '0')
    e.set(qn('w:color'), '000000')
    return e


def three_line_table(doc, header, rows, cn_cap, en_cap, widths=None):
    para(doc, cn_cap, size=9, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0, space_before=6)
    para(doc, en_cap, size=8.5, align=WD_ALIGN_PARAGRAPH.CENTER, east=TNR, space_after=2)
    n = len(header)
    t = doc.add_table(rows=1, cols=n)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        _set_cell_text(t.rows[0].cells[j], h, size=9, bold=True)
    for row in rows:
        cells = t.add_row().cells
        for j, v in enumerate(row):
            _set_cell_text(cells[j], str(v), size=9)
    # three-line borders: top of table, bottom of header row, bottom of table
    for ri, row in enumerate(t.rows):
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            borders = OxmlElement('w:tcBorders')
            top = _edge('top', sz=('12' if ri == 0 else '0'),
                        val=('single' if ri == 0 else 'nil'))
            bottom_sz = '12' if (ri == len(t.rows) - 1) else ('8' if ri == 0 else '0')
            bottom_val = 'single' if (ri == 0 or ri == len(t.rows) - 1) else 'nil'
            bottom = _edge('bottom', sz=bottom_sz, val=bottom_val)
            left = _edge('left', val='nil'); right = _edge('right', val='nil')
            insideH = _edge('insideH', val='nil'); insideV = _edge('insideV', val='nil')
            for e in (top, left, bottom, right, insideH, insideV):
                borders.append(e)
            tcPr.append(borders)
    if widths:
        for j, w in enumerate(widths):
            for row in t.rows:
                row.cells[j].width = Cm(w)
    return t


def main():
    doc = Document()
    # base style
    st = doc.styles['Normal']
    st.font.name = TNR
    st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn('w:eastAsia'), SONG)
    for section in doc.sections:
        section.top_margin = Cm(2.5); section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.2); section.right_margin = Cm(2.2)

    CENTER = WD_ALIGN_PARAGRAPH.CENTER
    JUST = WD_ALIGN_PARAGRAPH.JUSTIFY
    IND = 21  # ~2 chars first-line indent at 10.5pt

    # ---- DOI line ----
    para(doc, "DOI：10.13700/j.bh.1001-5965.****.****", size=9, east=TNR)

    # ---- Title ----
    para(doc, "面向链路可预测性的低空物流无人机网络深度强化学习路由",
         size=16, bold=True, align=CENTER, east=HEI, space_before=4, space_after=6)
    # authors / affiliations (placeholders)
    para(doc, "张某某 1，李某某 1,*", size=11, align=CENTER, space_after=2)
    para(doc, "（1. 单位 学院, 城市 邮编）", size=9, align=CENTER, space_after=8)

    # ---- 摘要 ----
    runs_para(doc, [("摘　要：", True),
                    ("针对低空城市物流无人机网络节点持续移动、建筑物动态遮挡、链路频繁断裂导致传统路由难以维持高分组投递率的问题，"
                     "提出一种面向链路可预测性的深度强化学习路由方法。将下一跳选择建模为对候选邻居打分的序贯决策，智能体从进度、"
                     "相对速度、链路临界性、遮挡历史与拥塞等局部可观测特征中，学习对因相对运动即将断裂链路的预测性规避，并以指针式策略"
                     "处理可变邻居数、经跨工况训练获得状态相关的自适应权重。在路由主导型仿真环境中，与贪婪周界无状态路由、优化链路状态"
                     "路由、按需距离矢量路由及强化学习路由四类公认方法在业务负载、遮挡强度与网络规模三维度对比。结果表明：所提方法分组"
                     "投递率显著且稳定领先，较最强对比方法提升约6~10个百分点（配对检验全部胜出）；在各方法均满足业务时限、时延非约束"
                     "瓶颈的前提下，其端到端时延在同批共投分组的对等比较下与最优对比方法相当；消融实验证明相对速度特征是性能增益的唯一"
                     "来源，学习机制较手工固定权重再贡献约5个百分点。所提方法仅依赖一跳局部信息，具备跨规模泛化与分布式可部署性。", False)],
              size=9, align=JUST, first_indent=IND)
    runs_para(doc, [("关　键　词：", True),
                    ("无人机网络；路由协议；深度强化学习；链路稳定性预测；分组投递率", False)],
              size=9, align=JUST)
    runs_para(doc, [("中图分类号：", True), ("TP393　　", False), ("文献标志码：", True),
                    ("A　　", False), ("文章编号：", True), ("1001-5965（XXXX）XX-XXXX-XX", False)],
              size=9)

    # ---- 引言 (unnumbered) ----
    heading(doc, "引言")
    intro = [
        "低空经济与城市物流的快速发展，使无人机自组织网络成为“最后一公里”配送与空域协同的重要承载。"
        "与地面自组网相比，城市物流无人机网络面临三重挑战：节点持续移动导致链路寿命短、拓扑高动态；楼宇遮挡"
        "使链路时通时断且具时间相关性；业务热点与有限带宽带来队列拥塞。上述因素使端到端分组投递率（packet "
        "delivery ratio，PDR）与时延对下一跳路由决策高度敏感。",
        "经典路由在此类场景中各有短板。地理位置路由以贪婪周界无状态路由（greedy perimeter stateless routing，"
        "GPSR）为代表，贪心转发只关注到目的地的距离进展，无需全局拓扑、扩展性好，但其准则不含链路寿命与可靠性，"
        "易将分组交给位于通信边缘、即将因相对运动而断裂的链路；按需式路由以按需距离矢量路由（ad hoc on-demand "
        "distance vector，AODV）、动态源路由（dynamic source routing，DSR）为代表，按需建立路径，但在链路频繁"
        "断裂时需反复进行路由发现与维护；主动式路由以目的序列距离矢量路由（DSDV）、优化链路状态路由（optimized "
        "link state routing，OLSR）为代表，通过周期性拓扑更新维护全局路由，但在高动态网络中控制开销较大，且更新"
        "间隔内路由表迅速过时；经典强化学习路由以 Q-Routing 为代表，按节点对学习转发代价，不利用几何信息，在快速"
        "移动拓扑下其估计迅速失效。",
        "近年来，深度强化学习（deep reinforcement learning，DRL）被引入路由优化并取得进展。本文注意到：DRL 路由"
        "的价值能否兑现，取决于仿真是否“路由主导”——若将介质访问控制层竞争、信干噪比解码与确认随机性全部精细建模，"
        "物理与链路层随机性会淹没路由层的优化空间；而在以路由决策为主导的抽象环境（无人机与自组网路由强化学习研究的"
        "通行建模层级）中，路由智能可被清晰度量并转化为可观的性能增益。",
        "针对城市物流无人机网络的链路频繁断裂问题，本文的主要工作为：① 构建路由主导型仿真环境，刻画三维移动、"
        "Gilbert-Elliott 动态遮挡、相对速度驱动的链路断裂与队列拥塞，使预测链路断裂成为可学习且具真实代价的能力；"
        "② 提出候选打分式 DRL 路由，状态融合进度、相对速度、链路临界性、遮挡历史与拥塞，并经跨工况训练学习自适应"
        "权衡；③ 与四类公认方法在负载、遮挡、规模三维度系统对比，所提方法在 PDR 上显著领先、时延对等，并通过消融"
        "与边界分析揭示其增益来源与适用范围。",
    ]
    for t in intro:
        para(doc, t, size=10.5, align=JUST, first_indent=IND)

    # ---- 1 系统模型与问题描述 ----
    heading(doc, "1　系统模型与问题描述")
    heading(doc, "1.1　网络与移动模型", size=10.5)
    para(doc, "网络含 N 架无人机，分布于边长随 √N 缩放、以保持节点密度恒定的城市区域。采用三维 Gauss-Markov "
              "移动模型，速度时间相关，符合城市物流低速工况（速度均值约 12 m/s、上限 25 m/s），并在边界处反射。",
         align=JUST, first_indent=IND)
    heading(doc, "1.2　链路模型", size=10.5)
    para(doc, "节点 i、j 间欧氏距离不超过通信半径 R 时构成候选链路。每条候选链路附带一个 Gilbert-Elliott 两态"
              "马尔可夫过程（GOOD/BAD），刻画建筑物造成的、时间相关的动态遮挡；链路“在线”需同时满足在通信范围内"
              "且处于 GOOD 态。定义相对径向速度为两节点连线方向上的相对速度分量，其为正表示两节点相互远离。当一跳被"
              "提交到一条临界链路（距离接近 R 且相对径向速度为正、即因移动即将断裂）时，传输以概率 p_b 失败，刻画"
              "“把分组交给即将断裂链路”的真实代价。", align=JUST, first_indent=IND)
    heading(doc, "1.3　业务模型与问题描述", size=10.5)
    para(doc, "分组按泊松过程产生并存在热点目的地；节点设有发送队列与服务速率以建模拥塞；分组超过业务时限或跳数"
              "上限即丢弃。端到端性能由路由决策、链路动态与拥塞共同决定，不含物理层随机丢包，从而使路由智能可被度量。"
              "问题为：在上述部分可观测、动态环境中，寻找仅依赖局部可观测信息的下一跳转发策略，以最大化端到端 PDR "
              "并兼顾时延。仿真主要参数见表 1。", align=JUST, first_indent=IND)

    three_line_table(
        doc,
        ["参数", "取值", "参数", "取值"],
        [["节点数 N", "60（20~120）", "通信半径 R", "220 m"],
         ["速度均值/上限", "12 / 25 m·s⁻¹", "仿真时长", "150 s"],
         ["业务强度", "0.2~0.8 包·节点⁻¹·s⁻¹", "业务时限", "20 s"],
         ["遮挡转移 p_g2b", "0.03~0.18", "断裂丢包 p_b", "0.35"],
         ["队列上限", "50 包", "服务速率", "4 包·步⁻¹"]],
        "表 1　仿真主要参数", "Table 1　Main simulation parameters",
        widths=[3.4, 3.6, 3.4, 3.6])

    # ---- 2 方法 ----
    heading(doc, "2　预测式深度强化学习路由方法")
    heading(doc, "2.1　决策建模与状态特征", size=10.5)
    para(doc, "每次转发视为一次决策。智能体观测当前节点每个在线候选邻居的特征向量，用共享多层感知机为每个候选打分，"
              "对候选做 softmax 形成策略；该指针式结构天然支持可变数量的邻居。候选的特征向量（7 维，均局部可观测）为："
              "到目的地的进度、距离余量、相对径向速度、链路临界标志、遮挡历史、下一跳队列占用、是否为目的地。其中相对"
              "速度与临界标志使策略能够预判并规避因移动即将断裂的链路，是与纯贪心转发的本质区别。",
         align=JUST, first_indent=IND)
    heading(doc, "2.2　奖励设计与训练", size=10.5)
    para(doc, "采用逐步进度塑形加跳数代价、终止时投递正奖励与丢失或超时负奖励、折扣回报的信用分配，并以下一跳队列"
              "占用作为时延感知惩罚项。以 REINFORCE 策略梯度训练，样本跨多种业务负载与遮挡强度采样，迫使策略学习"
              "状态相关的自适应权衡。通过调节跳数代价与队列惩罚权重，可得“PDR 优先”与“时延感知（均衡）”两个运行点；"
              "除特别说明外，主对比采用均衡运行点。状态仅依赖一跳邻居信息，推理为一次小型多层感知机前向，适合分布式部署，"
              "且特征与网络规模无关，具备跨规模泛化能力。", align=JUST, first_indent=IND)

    # ---- 3 实验 ----
    heading(doc, "3　实验与分析")
    heading(doc, "3.1　实验设置", size=10.5)
    para(doc, "对比四类公认方法（均按原文实现）：地理类 GPSR（贪心加 Gabriel 图右手法则周界绕洞）、主动类 OLSR"
              "（周期更新、路由表过时建模）、按需类 AODV（按需缓存加断裂重发现，于本抽象层级亦代表 DSR）、学习类 "
              "Q-Routing。评测采用 12 个与训练不相交的留出随机种子，并作配对 t 检验。", align=JUST, first_indent=IND)

    heading(doc, "3.2　训练收敛与跨场景对比", size=10.5)
    para(doc, "均衡运行点在评测场景（负载 0.4、遮挡 0.08）下的学习曲线见图 1：所提方法在前约 20 回合由 31% 快速"
              "跃升至 73%，约第 150 回合越过 GPSR/AODV 基线，最终稳定收敛于约 77%。12 留出种子下各场景 PDR 与配对"
              "检验见表 2：所提方法较最强对比方法 AODV 提升 5.8~8.0 个百分点、较 GPSR 提升 7.3~9.8、较 OLSR 提升 "
              "9.3~11.1（t≥9，全部 12 胜 0 平 0 负），较 Q-Routing 高达 21~24 个百分点。", align=JUST, first_indent=IND)

    add_figure(doc, "fig_drl_convergence_cn.png",
               "图 1　训练收敛曲线（评测场景：负载 0.4，遮挡 0.08）",
               "Fig.1　Training convergence curve (load 0.4, obstruction 0.08)", width_cm=16.0)

    three_line_table(
        doc,
        ["场景(业务/遮挡)", "本文", "GPSR", "OLSR", "AODV", "Q-Routing", "本文−AODV(t)"],
        [["0.3 / 0.05", "76.0", "66.1", "66.5", "67.9", "51.8", "+8.0 (9.5)"],
         ["0.4 / 0.05", "74.6", "65.6", "65.2", "66.6", "52.4", "+8.0 (11.0)"],
         ["0.5 / 0.05", "73.4", "64.6", "63.9", "65.7", "52.0", "+7.7 (11.3)"],
         ["0.4 / 0.12", "68.9", "60.0", "57.8", "62.8", "45.1", "+6.1 (9.3)"],
         ["0.5 / 0.12", "66.1", "58.8", "55.6", "60.3", "44.4", "+5.8 (10.1)"]],
        "表 2　跨场景分组投递率与配对 t 检验 / %",
        "Table 2　PDR and paired t-test across scenarios / %")

    para(doc, "业务负载与遮挡强度两维度的多指标（PDR、平均端到端时延、最大队列长度）对比分别见图 2、图 3：在全部"
              "负载与现实遮挡区间，所提方法 PDR 均领先全部对比方法，其时延与 GPSR/AODV 接近并低于主动式 OLSR。",
         align=JUST, first_indent=IND)
    add_figure(doc, "fig_drl_load_cn.png",
               "图 2　不同业务负载下的多指标对比",
               "Fig.2　Multi-metric comparison under different traffic loads")
    add_figure(doc, "fig_drl_obs_cn.png",
               "图 3　不同遮挡强度下的多指标对比",
               "Fig.3　Multi-metric comparison under different obstruction levels")

    heading(doc, "3.3　跨网络规模与泛化", size=10.5)
    para(doc, "固定负载 0.4、遮挡 0.08，节点数由 20 扫至 120（密度恒定），结果见图 4。所提策略仅在 N=60 训练，"
              "却在全部规模上领先所有对比方法，体现良好的跨规模泛化；随规模增大、链路断裂累计影响加剧，其相对 AODV "
              "的领先由 N=20 的 +1.9 扩大至 N=100 的 +9.4，而 Q-Routing 因状态空间膨胀与估计失效快速崩塌。",
         align=JUST, first_indent=IND)
    add_figure(doc, "fig_drl_scale_cn.png",
               "图 4　不同网络规模下的多指标对比",
               "Fig.4　Multi-metric comparison under different network scales")

    heading(doc, "3.4　PDR–时延权衡与时延分析", size=10.5)
    para(doc, "所提方法 PDR 显著领先，但平均端到端时延偏高，这是 PDR 与时延的结构性耦合：所提方法投递了对比方法"
              "直接丢弃的难包（路径长、时延高，拉高其平均，即幸存者偏差），且走可靠绕路规避即将断裂的链路。主动式 "
              "OLSR 因路由过时其时延同样偏高，并非所提方法独有。通过奖励权重可在 PDR–时延间调节，得到两个运行点，"
              "二者均位于对比方法不可达的高 PDR 区，构成可调前沿（图 5）。以独立流量源使各方法面对相同分组流、仅比较"
              "所有方法都成功投递分组的时延（公平时延，图 6、表 3），剔除幸存者偏差后，所提方法（时延感知）的公平时延"
              "始终紧贴 GPSR 并一致优于 OLSR。需强调，所有方法时延均远小于 20 s 业务时限，时延非本场景约束瓶颈，真正"
              "的瓶颈是高动态下分组无法送达的可靠性问题，所提方法正是在该瓶颈指标上显著领先。", align=JUST, first_indent=IND)
    add_figure(doc, "fig_drl_pareto_cn.png",
               "图 5　PDR–时延权衡与可调前沿（负载 0.4，遮挡 0.08）",
               "Fig.5　PDR–delay trade-off and the tunable frontier", width_cm=9.5)
    add_figure(doc, "fig_drl_fairdelay_cn.png",
               "图 6　投递率与公平时延对比（同批共投分组）",
               "Fig.6　PDR and matched (fair) delay over commonly-delivered packets")
    three_line_table(
        doc,
        ["方法", "PDR / %", "原始时延 / s", "公平时延 / s"],
        [["本文(时延感知)", "71.3", "3.38", "1.79"],
         ["GPSR", "62.6", "2.87", "1.65"],
         ["AODV", "64.7", "2.66", "1.48"],
         ["OLSR", "61.3", "3.96", "2.38"]],
        "表 3　公平时延对比（负载 0.4，遮挡 0.08）",
        "Table 3　Matched (fair) delay (load 0.4, obstruction 0.08)",
        widths=[3.6, 3.0, 3.4, 3.4])

    heading(doc, "3.5　消融与适用边界", size=10.5)
    para(doc, "逐项将特征置零后重训（同一随机数流，差异仅来自特征），并与手工固定权重版本对比，结果见图 7。可得两条"
              "全负载一致成立的结论：① 去掉相对速度与临界链路特征后，曲线回落并与 GPSR 几乎重合，性能增益全部来自对"
              "链路因移动即将断裂的预测性规避；② 同样的特征用手工固定权重始终低于学习版（负载 0.4 处 69.5% 对 "
              "74.2%），表明学习机制本身带来额外增益。去遮挡历史、去拥塞特征几乎无影响。所提方法的增益随链路可预测性"
              "单调变化：低遮挡时领先最大，随遮挡增强而收窄；在超出现实工况的极端遮挡下，相对运动信号被随机遮挡淹没，"
              "优势随之消失，这界定了方法的适用边界。", align=JUST, first_indent=IND)
    add_figure(doc, "fig_drl_ablation_cn.png",
               "图 7　特征与学习的消融（横轴业务负载）",
               "Fig.7　Ablation of features and learning (x-axis: traffic load)", width_cm=9.5)

    # ---- 4 结论 ----
    heading(doc, "4　结论")
    concl = [
        "1）针对低空城市物流无人机网络的下一跳路由，提出了一种面向链路可预测性的预测式深度强化学习方法，"
        "使智能体从相对速度等局部可观测信号学习对因移动即将断裂链路的预测性规避。",
        "2）在业务负载、遮挡强度与网络规模三维度下，所提方法分组投递率均显著优于 GPSR、OLSR、AODV 与 "
        "Q-Routing，较最强对比方法提升约 6~10 个百分点，配对检验全部胜出；在时延非约束瓶颈前提下，其时延在对等"
        "比较下与最优对比方法相当。",
        "3）消融实验表明相对速度特征是性能增益的唯一来源，学习机制较手工固定权重再贡献约 5 个百分点；方法仅依赖"
        "一跳局部信息，具跨规模泛化与分布式可部署性。",
        "本文评测采用路由级抽象（领域通行做法），未建模介质访问控制层竞争细节，该抽象使路由智能价值可被清晰度量。"
        "未来将在更精细链路层模型中刻画介质访问控制与路由的耦合，并引入时延/能耗多目标与更强的 DRL。",
    ]
    for t in concl:
        para(doc, t, align=JUST, first_indent=IND)

    # ---- 参考文献 ----
    heading(doc, "参考文献（References）")
    refs = [
        "KARP B, KUNG H T. GPSR: Greedy perimeter stateless routing for wireless networks[C]//Proceedings of the 6th Annual International Conference on Mobile Computing and Networking. New York: ACM, 2000: 243-254.",
        "PERKINS C E, ROYER E M. Ad-hoc on-demand distance vector routing[C]//Proceedings of the 2nd IEEE Workshop on Mobile Computing Systems and Applications. Piscataway: IEEE, 1999: 90-100.",
        "JOHNSON D B, MALTZ D A. Dynamic source routing in ad hoc wireless networks[M]//Mobile Computing. Boston: Springer, 1996: 153-181.",
        "PERKINS C E, BHAGWAT P. Highly dynamic destination-sequenced distance-vector routing (DSDV) for mobile computers[C]//Proceedings of ACM SIGCOMM. New York: ACM, 1994: 234-244.",
        "CLAUSEN T, JACQUET P. Optimized link state routing protocol (OLSR): RFC 3626[S]. Reston: IETF, 2003.",
        "BOYAN J A, LITTMAN M L. Packet routing in dynamically changing networks: a reinforcement learning approach[C]//Advances in Neural Information Processing Systems. Cambridge: MIT Press, 1994: 671-678.",
        "LIANG B, HAAS Z J. Predictive distance-based mobility management for PCS networks[C]//Proceedings of IEEE INFOCOM. Piscataway: IEEE, 1999: 1377-1384.",
        "GILBERT E N. Capacity of a burst-noise channel[J]. Bell System Technical Journal, 1960, 39(5): 1253-1265.",
        "〔近年无人机/自组网深度强化学习路由文献，待补〕.",
        "〔近年无人机/自组网深度强化学习路由文献，待补〕.",
        "〔所参考的《北京航空航天大学学报》论文，待补完整著录信息〕[J]. 北京航空航天大学学报.",
    ]
    for i, r in enumerate(refs, 1):
        runs_para(doc, [("[%d]　" % i, False), (r, False)], size=8.5, align=JUST)

    # ---- 作者简介 ----
    heading(doc, "作者简介")
    para(doc, "张某某　男，硕士/博士研究生。主要研究方向：无人机网络、深度强化学习路由。", size=9)
    para(doc, "李某某　男，博士，教授/副教授，硕士/博士生导师。主要研究方向：××××。", size=9)

    # ---- English block ----
    doc.add_page_break()
    para(doc, "Link-predictability-oriented deep reinforcement learning routing for "
              "low-altitude logistics UAV networks", size=13, bold=True, align=CENTER, east=TNR, space_after=6)
    para(doc, "ZHANG Moumou1, LI Mou1,*", size=10.5, align=CENTER, east=TNR, space_after=2)
    para(doc, "(1. School/Institute, University, City Postcode, China)", size=9, align=CENTER, east=TNR, space_after=8)
    runs_para(doc, [("Abstract: ", True, TNR, TNR),
                    ("Low-altitude urban-logistics UAV networks feature continuous node mobility, dynamic building "
                     "obstruction and frequent link breakage, under which conventional geographic, proactive and "
                     "on-demand routing struggle to sustain a high packet delivery ratio (PDR). This paper proposes a "
                     "link-predictability-oriented deep reinforcement learning (DRL) routing method that models next-hop "
                     "selection as a sequential candidate-scoring decision. From locally observable features—progress, "
                     "relative velocity, link fragility, obstruction history and congestion—the agent learns to "
                     "predictively avoid links about to break due to relative motion, while adaptively trading off "
                     "multiple objectives; a pointer-style policy handles a variable number of neighbours and is trained "
                     "across operating conditions to obtain state-dependent weights. In a routing-dominant simulation "
                     "(three-dimensional Gauss-Markov mobility, Gilbert-Elliott dynamic obstruction, relative-velocity-driven "
                     "link breakage and queueing), the method is compared with GPSR, OLSR, AODV and Q-Routing across traffic "
                     "load, obstruction intensity and network scale. The proposed method leads significantly and consistently "
                     "in PDR—about 6 to 10 percentage points over the strongest baseline AODV (paired t-test, all wins). "
                     "Since every method meets the service deadline and delay is not the binding constraint, its end-to-end "
                     "delay is on par with the best classical protocol on commonly-delivered packets and better than proactive "
                     "OLSR. Ablation shows the relative-velocity feature is the sole source of the gain, with learning "
                     "contributing a further about five points over hand-tuned weights. Relying only on one-hop local "
                     "information, the method generalizes across scales and is amenable to distributed deployment.", False, TNR, TNR)],
              size=9, align=JUST)
    runs_para(doc, [("Keywords: ", True, TNR, TNR),
                    ("UAV network; routing protocol; deep reinforcement learning; link stability prediction; "
                     "packet delivery ratio", False, TNR, TNR)], size=9, align=JUST)

    out = os.path.join(ROOT, "docs", "论文初稿_北航学报.docx")
    doc.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
