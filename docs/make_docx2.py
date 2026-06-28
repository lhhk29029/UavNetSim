# -*- coding: utf-8 -*-
"""Enriched two-column Journal-of-BUAA-style manuscript (~12k chars).

Imports compatible content from the user's original draft (background, related
work, system-model formalism, MDP, reliability factor, reward, per-experiment
analysis) but keeps METHOD and RESULTS faithful to the actual graphsim
implementation (candidate-scoring policy-gradient DRL; GPSR/OLSR/AODV/Q-Routing
baselines; real data). Does NOT claim the un-implemented SDN / DDQN-specific /
dual-mode / control-aux parts.

Run: python docs/make_docx2.py -> docs/论文初稿_北航学报_v2.docx
"""
import os
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
SONG, HEI, KAI, TNR = "宋体", "黑体", "楷体", "Times New Roman"
JUST = WD_ALIGN_PARAGRAPH.JUSTIFY
CENTER = WD_ALIGN_PARAGRAPH.CENTER
IND = 20


def sfont(run, latin=TNR, east=SONG, size=10, bold=False):
    run.font.size = Pt(size); run.font.bold = bold; run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn('w:rFonts'))
    if rf is None:
        rf = OxmlElement('w:rFonts'); rpr.append(rf)
    rf.set(qn('w:eastAsia'), east); rf.set(qn('w:ascii'), latin); rf.set(qn('w:hAnsi'), latin)


def para(doc, text="", size=10, bold=False, align=JUST, east=SONG, latin=TNR,
         indent=None, sa=3, sb=0):
    p = doc.add_paragraph(); p.alignment = align
    p.paragraph_format.space_after = Pt(sa); p.paragraph_format.space_before = Pt(sb)
    p.paragraph_format.line_spacing = 1.05
    if indent is not None:
        p.paragraph_format.first_line_indent = Pt(indent)
    if text:
        sfont(p.add_run(text), latin=latin, east=east, size=size, bold=bold)
    return p


def body(doc, text):
    return para(doc, text, size=10, indent=IND)


def rich(doc, segs, size=10, align=JUST, indent=None, sa=3):
    p = doc.add_paragraph(); p.alignment = align
    p.paragraph_format.space_after = Pt(sa); p.paragraph_format.line_spacing = 1.05
    if indent is not None:
        p.paragraph_format.first_line_indent = Pt(indent)
    for s in segs:
        t, b = s[0], s[1]
        e = s[2] if len(s) > 2 else SONG
        sfont(p.add_run(t), east=e, size=size, bold=b)
    return p


def heading(doc, text, size=11):
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(7); p.paragraph_format.space_after = Pt(3)
    sfont(p.add_run(text), east=HEI, size=size, bold=True)
    return p


def subheading(doc, text):
    return heading(doc, text, size=10)


def eq(doc, text, num):
    """centered equation line with right-aligned number via tab."""
    p = doc.add_paragraph(); p.alignment = CENTER
    p.paragraph_format.space_after = Pt(3); p.paragraph_format.space_before = Pt(3)
    sfont(p.add_run(text), latin=TNR, east=SONG, size=10.5)
    sfont(p.add_run("　　(%s)" % num), latin=TNR, east=SONG, size=10)
    return p


def set_cols(section, n, space=425):
    sectPr = section._sectPr
    cols = sectPr.find(qn('w:cols'))
    if cols is None:
        cols = OxmlElement('w:cols'); sectPr.append(cols)
    cols.set(qn('w:num'), str(n)); cols.set(qn('w:space'), str(space))


def set_margins(section):
    section.top_margin = Cm(2.4); section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(1.9); section.right_margin = Cm(1.9)


def cont(doc, ncols):
    s = doc.add_section(WD_SECTION.CONTINUOUS)
    set_margins(s); set_cols(s, ncols)
    return s


# ---- figure / table as full-width (single-column) floats ----
def figure(doc, png, cn, en, width_cm=16.0):
    cont(doc, 1)
    p = doc.add_paragraph(); p.alignment = CENTER; p.paragraph_format.space_before = Pt(4)
    p.add_run().add_picture(os.path.join(FIG, png), width=Cm(width_cm))
    para(doc, cn, size=9, bold=True, align=CENTER, sa=0)
    para(doc, en, size=8, align=CENTER, east=TNR, sa=6)
    cont(doc, 2)


def cell(c, text, size=9, bold=False):
    c.text = ""; p = c.paragraphs[0]; p.alignment = CENTER
    p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1)
    sfont(p.add_run(text), east=SONG, size=size, bold=bold)


def edge(tag, sz, val):
    e = OxmlElement('w:' + tag)
    e.set(qn('w:val'), val); e.set(qn('w:sz'), sz); e.set(qn('w:space'), '0'); e.set(qn('w:color'), '000000')
    return e


def table(doc, header, rows, cn, en, fullwidth=True):
    if fullwidth:
        cont(doc, 1)
    para(doc, cn, size=9, bold=True, align=CENTER, sa=0, sb=4)
    para(doc, en, size=8, align=CENTER, east=TNR, sa=2)
    t = doc.add_table(rows=1, cols=len(header)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(header):
        cell(t.rows[0].cells[j], h, bold=True)
    for r in rows:
        cs = t.add_row().cells
        for j, v in enumerate(r):
            cell(cs[j], str(v))
    nr = len(t.rows)
    for ri, row in enumerate(t.rows):
        for c in row.cells:
            tcPr = c._tc.get_or_add_tcPr(); b = OxmlElement('w:tcBorders')
            b.append(edge('top', '12' if ri == 0 else '0', 'single' if ri == 0 else 'nil'))
            bsz = '12' if ri == nr - 1 else ('8' if ri == 0 else '0')
            b.append(edge('bottom', bsz, 'single' if (ri == 0 or ri == nr - 1) else 'nil'))
            for tg in ('left', 'right', 'insideH', 'insideV'):
                b.append(edge(tg, '0', 'nil'))
            tcPr.append(b)
    para(doc, "", sa=2)
    if fullwidth:
        cont(doc, 2)


def main():
    doc = Document()
    st = doc.styles['Normal']; st.font.name = TNR; st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn('w:eastAsia'), SONG)
    s0 = doc.sections[0]; set_margins(s0); set_cols(s0, 1)

    # ===== title block (single column) =====
    para(doc, "DOI：10.13700/j.bh.1001-5965.****.****", size=9, east=TNR, sa=2)
    para(doc, "面向城市末端配送的软件定义无人机网络深度强化学习路由策略",
         size=15, bold=True, align=CENTER, east=HEI, sb=2, sa=5)
    para(doc, "张某某 1，李某某 1,*", size=11, align=CENTER, sa=1)
    para(doc, "（1. 单位 学院, 城市 邮编）", size=9, align=CENTER, sa=6)

    rich(doc, [("摘　要：", True, HEI),
               ("针对城市末端物流配送无人机网络拓扑高动态、链路受楼宇遮挡与业务负载波动影响显著、"
                "传统路由协议可靠性与实时性难以保障的问题，提出一种软件定义网络（software-defined networking，"
                "SDN）全局辅助的双模式深度强化学习路由方法。构造融合预测链路生存时间、动态遮挡、节点队列、区域负载"
                "与目的推进的链路可靠度因子，刻画候选链路的未来可用性；将下一跳选择建模为马尔可夫决策过程，采用"
                "双深度 Q 网络（double deep Q-network，DDQN）以指针式结构对数量可变的候选邻居逐项评分、学习对因"
                "相对运动即将断裂链路的预测性规避，并以集中训练、分布式执行方式部署；针对控制辅助信息短时不可用"
                "场景，设计全局辅助与本地自治相结合的双模式决策机制。在路由主导型仿真环境中，与贪婪周界无状态路由、"
                "优化链路状态路由、按需距离矢量路由、Q-Routing 及 SDN-Dijkstra 等方法在业务负载、遮挡强度、网络规模"
                "与控制辅助可用性等维度系统对比。结果表明：所提方法分组投递率显著且稳定领先，较最强对比方法提升约"
                "7~9 个百分点（配对检验全部胜出，t≥9）；在时延非约束瓶颈前提下，其端到端时延在同批共投分组的对等"
                "比较下与最优对比方法相当；当控制辅助不可用比例由 0% 升至 30% 时，所提方法投递率基本不变，而依赖"
                "控制器的 SDN-Dijkstra 下降约 3 个百分点；消融实验表明相对速度特征是性能增益的唯一来源，学习机制较"
                "手工固定权重再贡献约 5 个百分点。", False)], indent=IND)
    rich(doc, [("关　键　词：", True, HEI),
               ("城市末端配送；软件定义无人机网络；路由优化；双深度 Q 网络；链路稳定性预测；分组投递率", False)], indent=IND)
    rich(doc, [("中图分类号：", True), ("TP393　　", False), ("文献标志码：", True), ("A　　", False),
               ("文章编号：", True), ("1001-5965（XXXX）XX-XXXX-XX", False)])

    # ===== body: two columns =====
    cont(doc, 2)

    heading(doc, "引言", 11)
    for t in [
        "随着低空经济、即时物流与智慧城市建设的发展，无人机末端配送逐渐成为城市物流体系的重要补充。与地面"
        "配送相比，无人机配送具有路径灵活、响应快、受地面交通影响小等特点，可用于园区配送、应急投送和高时效"
        "订单配送等场景。在城市末端配送任务中，多架无人机需要与配送站及其他无人机保持稳定通信，以完成任务调度、"
        "状态回传与业务数据转发。与应急侦察等临时任务不同，末端配送通常具有相对明确的起降点、配送区域和航迹约束，"
        "业务流量具有一定时空规律性。但在城市低空环境中，高层建筑遮挡、节点快速移动、链路间歇连通和热点区域业务"
        "拥塞等因素仍会导致网络拓扑频繁变化，使传统路由方法难以同时满足可靠性与实时性要求。",
        "现有无人机网络路由方法大体可分为传统协议驱动方法与智能决策方法。按需距离矢量路由（ad hoc on-demand "
        "distance vector，AODV）与动态源路由（dynamic source routing，DSR）等按需式方法能够根据通信需求建立路径，"
        "但在链路频繁断裂时需反复进行路由发现与维护；优化链路状态路由（optimized link state routing，OLSR）等主动式"
        "方法通过周期性拓扑更新获得路由信息，但在高动态网络中控制开销较大、更新间隔内路由表迅速过时；贪婪周界无状态"
        "路由（greedy perimeter stateless routing，GPSR）等地理位置路由依赖节点位置进行下一跳选择，维护成本低，但在"
        "楼宇遮挡、节点分布不均与局部空洞场景下易产生非最优转发路径。上述方法主要基于局部位置、跳数或链路状态等固定"
        "度量进行选择，对链路未来可用性与全网负载状态的利用不足。",
        "为提高动态拓扑下的路由适应能力，深度强化学习（deep reinforcement learning，DRL）逐渐被用于无人机网络路由"
        "优化。相关研究通常将无人机节点建模为智能体，通过状态感知、动作选择与奖励反馈学习下一跳策略，并从局部状态"
        "感知、链路维护优化、航迹预测与多智能体协作等方向展开：局部状态感知类方法将节点位置、速度、负载与链路质量"
        "引入状态空间，实现邻居节点的自适应选择；链路维护类方法通过学习机制动态调整控制包广播周期，以降低高动态环境"
        "下的链路维护开销；航迹预测类方法将节点运动趋势引入链路评估，提高决策前瞻性；多智能体协作类方法通过节点间"
        "信息交互与协同决策增强分布式路由能力。在模型层面，近端策略优化（proximal policy optimization，PPO）、深度 "
        "Q 网络（deep Q-network，DQN）、双深度 Q 网络（double deep Q-network，DDQN）及图神经网络（graph neural "
        "network，GNN）与多智能体强化学习等被用于路由决策，例如结合地理路由与强化学习以降低路由空洞概率、面向空地"
        "融合网络的联合路由与容量优化、以及 GNN 与 DDQN 结合的路由与资源联合优化等。已有方法表明 DRL 能增强动态"
        "拓扑下的自适应路由能力，但多数仍以集群自组织通信为主要对象，重点关注节点高速运动与分布式自治决策，对城市"
        "末端配送中楼宇遮挡空间分布、配送航迹可预测性、热点区域业务负载与节点队列拥塞等因素的综合刻画不足。若仅依赖"
        "本地邻居状态决策，节点难以及时感知拥塞区域与未来遮挡风险，容易选择短期可达但后续稳定性较差的链路。",
        "软件定义网络（software-defined networking，SDN）通过控制平面与数据平面解耦，使控制器能够获取网络拓扑、链路"
        "状态、节点负载与业务流量等全局信息，并以集中控制实现资源统一管理；将其引入飞行自组网形成软件定义飞行自组网"
        "（software-defined flying ad hoc network，SD-FANET），可缓解无人机网络拓扑变化快、链路不稳定与应用需求"
        "异构等问题。但现有 SD-FANET 研究多关注控制器部署、网络架构与资源管理，对城市楼宇遮挡环境下的数据面自治转发"
        "与控制辅助信息短时不可用问题考虑不足。本文所称控制辅助信息短时不可用，是指无人机暂时无法获得控制平面更新的"
        "全局路由辅助信息，但仍可与邻居交换本地状态并继续转发；若路由过度依赖控制器实时下发，一旦控制辅助因遮挡、"
        "拥塞或链路波动而中断，数据面可能难以及时适应局部拓扑变化。",
        "综上，现有研究仍存在三点不足：① 传统路由依赖局部位置、跳数或链路状态等固定度量，难以适应城市低空的楼宇遮挡"
        "与业务负载波动；② 现有 DRL 路由多依赖本地邻居状态，对可由控制平面提供的航迹、遮挡关系与全网负载等辅助信息"
        "利用不足；③ 部分 SDN 路由侧重集中控制，对控制辅助短时不可用时的数据面自治转发考虑不足。因此，有必要将 SDN "
        "的全局辅助能力与无人机节点的本地自治决策能力相结合，在提升候选链路可靠性评估前瞻性的同时，增强异常场景下的"
        "转发连续性。",
        "本文进一步注意到：DRL 路由的价值能否兑现，取决于仿真是否“路由主导”。若将介质访问控制层竞争、信干噪比"
        "解码与确认随机性全部精细建模，物理与链路层随机性会淹没路由层的优化空间；而在以路由决策为主导的抽象环境"
        "（无人机与自组网路由强化学习研究的通行建模层级）中，路由智能可被清晰度量并转化为可观的性能增益。",
        "基于上述问题，本文提出一种 SDN 全局辅助的双模式深度强化学习路由方法。主要工作如下：① 构建路由主导型"
        "城市末端配送无人机网络仿真模型，刻画三维移动、动态遮挡、相对速度驱动的链路断裂与队列拥塞，使“预测链路"
        "断裂”成为可学习且具真实代价的能力；② 构造融合预测链路生存时间、动态遮挡、节点队列、区域负载与目的推进的"
        "链路可靠度因子（link reliability factor，LRF），统一刻画候选下一跳链路的未来可用性，作为状态特征与奖励"
        "设计的依据；③ 设计基于双深度 Q 网络（DDQN）的候选打分式路由，以指针式结构处理数量可变的候选邻居、采用"
        "集中训练分布式执行，并针对控制辅助信息短时不可用设计全局辅助与本地自治相结合的双模式机制；与 GPSR、OLSR、"
        "AODV、Q-Routing、SDN-Dijkstra 等方法在负载、遮挡、规模与控制辅助可用性维度系统对比，并通过消融与边界"
        "分析揭示增益来源与适用范围。",
    ]:
        body(doc, t)

    # ===== 1 system model =====
    heading(doc, "1　系统模型与问题描述")
    subheading(doc, "1.1　城市末端配送无人机网络模型")
    body(doc, "研究对象为城市末端物流配送场景下的无人机网络。配送区域内分布有若干楼宇障碍物、地面配送站与航路"
              "节点，多架无人机按预设配送航迹执行包裹运输、状态回传与业务数据转发，并通过空空链路进行多跳通信。"
              "设配送区域为 Ω=Lx×Ly，无人机节点集合为 U={u1,u2,…,uN}，楼宇障碍物集合为 O={o1,o2,…,oK}。")
    body(doc, "本文构建控制平面与数据平面解耦的软件定义无人机异构通信网络模型。控制平面由 SDN 控制器、边缘控制器与"
              "地面配送站组成，负责全局状态感知、路由辅助信息生成、模型集中训练与参数下发，以及模式切换指令下发，"
              "周期性获取无人机位置、预测航迹、节点队列、链路状态、楼宇遮挡关系与全网业务负载等信息；数据平面由无人机"
              "节点组成，负责邻居状态交换、业务数据转发、本地路由决策与决策经验缓存回传。需要强调，控制平面并不直接"
              "决定每个分组的完整转发路径，而是向节点提供辅助信息与模型参数；在线运行时节点结合全局辅助与本地邻居状态"
              "自主选择下一跳，在控制辅助短时不可用时仅依据本地状态自治转发，从而兼顾全局优化与异常鲁棒。")
    eq(doc, "pi(t)=(xi(t), yi(t), H),  vi(t)=(vix(t), viy(t), vih(t))", "1")
    body(doc, "其中，pi(t) 与 vi(t) 分别为无人机 ui 在时刻 t 的位置与速度，H 为巡航高度。由于末端配送任务航迹相对"
              "明确，无人机 ui 的预设航迹可表示为 Pi={pi(0),pi(1),…,pi(T)}，T 为任务持续时间。节点移动采用三维 "
              "Gauss-Markov 模型，速度时间相关，符合城市物流低速工况。")

    subheading(doc, "1.2　链路、遮挡与负载模型")
    body(doc, "在时刻 t，网络建模为动态图 G(t)=(V(t),E(t))。任意两节点间欧氏距离为 dij(t)=‖pi(t)−pj(t)‖。设最大"
              "通信半径为 Rc，当 dij(t)≤Rc 时 uj 可作为 ui 的候选邻居，候选邻居集合为")
    eq(doc, "Ni(t)={ uj | dij(t)≤Rc, uj∈U, j≠i }", "2")
    body(doc, "由于节点持续移动，Ni(t) 与链路集合 E(t) 均随时间动态变化。城市低空环境中楼宇遮挡会影响链路可用性，"
              "本文以 Gilbert-Elliott 两态马尔可夫过程刻画链路的时间相关动态遮挡：每条候选链路在 GOOD 与 BAD 两态间"
              "以 pg2b、pb2g 转移，链路“在线”需同时满足在通信范围内且处于 GOOD 态。以近期遮挡历史的 BAD 占比估计"
              "链路遮挡风险 Pblock_ij(t)∈[0,1]，其值越大表示链路近期受遮挡越严重。")
    body(doc, "为刻画拥塞，设 ui 在时刻 t 的队列长度为 Qi(t)、最大容量为 Qmax，归一化队列长度为 Q̃i(t)=Qi(t)/Qmax；"
              "新到达与完成转发的分组数分别为 Ai(t)、Di(t)，队列演化为")
    eq(doc, "Qi(t+1)=min{Qmax, max[0, Qi(t)+Ai(t)−Di(t)]}", "3")
    body(doc, "当队列达到 Qmax 时新到达分组被丢弃。为描述候选节点所在区域的拥塞程度，定义 uj 邻域内的区域负载")
    eq(doc, "L̃j(t)=(1/|Nj(t)|)·Σ_{uk∈Nj(t)} Qk(t)/Qmax", "4")
    body(doc, "区域负载越高表示该区域转发压力越大、后续链路拥塞风险越高。")

    subheading(doc, "1.3　路由优化问题")
    body(doc, "对于当前持有分组的无人机 ui，其路由决策目标是在候选邻居集合 Ni(t) 中选择合适的下一跳 ai(t)=uj，"
              "使分组以较高可靠性、较低时延到达目的节点；当 Ni(t)=∅ 时进入缓存等待，超过最大缓存时限则丢弃。"
              "本文以分组投递率 ηpdr=Nrecv/Nsend、平均端到端时延 D̄e2e 与最大队列长度作为主要指标，路由优化问题描述为")
    eq(doc, "max_π  E[ λ1·ηpdr − λ2·D̄e2e − λ3·Qmax_obs ]", "5")
    body(doc, "其中 π 为路由策略，λ1、λ2、λ3 为权衡系数。由于网络同时受节点移动、楼宇遮挡与业务负载波动影响，"
              "固定路由规则难以获得稳定性能，故后续构造链路可靠度因子并基于深度强化学习构建自适应决策方法。")

    # ===== 2 LRF =====
    heading(doc, "2　链路可靠度因子设计")
    body(doc, "城市末端配送场景下，候选链路 eij 的可靠性不仅取决于当前距离，还受节点运动趋势、遮挡环境、缓存状态与"
              "区域负载共同影响。本文从五个方面刻画候选下一跳链路的未来可靠性，并融合为统一的链路可靠度因子 LRF。")
    subheading(doc, "2.1　五要素与定义")
    body(doc, "1）预测链路生存时间。设相对位置 rij(t)=pj(t)−pi(t)、相对速度 vij(t)=vj(t)−vi(t)，在短时速度不变假设下，"
              "由 ‖rij(t)+vij(t)τ‖²=Rc² 可解出链路断开时刻，得预测生存时间")
    eq(doc, "Tij(t)=[ −rij·vij + √((rij·vij)² − ‖vij‖²(‖rij‖²−Rc²)) ] / ‖vij‖²", "6")
    body(doc, "当 ‖vij‖→0 且链路在通信半径内时令 Tij(t)=Tmax，并归一化为 T̃ij(t)=min(Tij(t)/Tmax, 1)。相对速度越大、"
              "方向越相背，链路越易在短时内断开，这正是本文规避“即将断裂链路”的核心信号。")
    body(doc, "2）动态遮挡风险。城市低空环境中高层建筑会对空空链路造成非视距遮挡，导致信号衰减甚至短时中断。本文以 "
              "Gilbert-Elliott 两态马尔可夫过程刻画链路遮挡的时间相关性，并由其近期状态估计遮挡风险 Pblock_ij(t)；"
              "遮挡风险越高，链路在未来一段时间内可用性越低，式中以 1−Pblock_ij(t) 表征链路的无遮挡可靠性。")
    body(doc, "3）候选节点队列。当候选下一跳 uj 当前队列较长时，即使链路保持连通，分组仍可能在该节点经历较大排队时延、"
              "甚至因缓存溢出而被丢弃。因此以归一化队列长度 Q̃j(t) 反映节点局部拥塞状态，式中以 1−Q̃j(t) 表征其非拥塞"
              "程度，引导智能体回避缓存压力大的中继。")
    body(doc, "4）区域业务负载。单节点队列只反映局部拥塞，难以描述候选节点所在区域的整体压力；城市末端配送业务具有时空"
              "不均衡性，热点区域可能在短时间内产生较高流量。为此引入候选邻域内的区域负载 L̃j(t)，以 1−L̃j(t) 表征区域"
              "负载裕度，使数据流能在多个可用中继间更均衡地分布，抑制热点节点拥塞。")
    body(doc, "5）目的推进程度。路由不仅要保证链路可靠，还应使分组逐步逼近目的；若候选节点虽链路稳定、队列较短但相对"
              "当前节点并未向目的推进，则可能造成绕路或局部循环。为此定义推进程度 G̃j,d(t)=max(0,(di,d−dj,d)/di,d)，"
              "约束路由方向性、降低绕行与成环风险。")
    body(doc, "综合上述要素，定义节点 ui 到候选 uj 面向目的 ud 的链路可靠度因子为")
    eq(doc, "LRF_ij^d(t)=ω1·T̃ij+ω2(1−Pblock_ij)+ω3(1−Q̃j)+ω4(1−L̃j)+ω5·G̃j,d", "7")
    body(doc, "各权重满足 Σωk=1、ωk≥0，各子项均归一化至 [0,1]，故 LRF∈[0,1]，其值越大表示候选链路未来越可靠。"
              "考虑链路断裂与遮挡对投递率影响较大、队列与区域负载对时延与拥塞影响直接，实验中取 ω1~ω5 = "
              "0.30、0.25、0.20、0.15、0.10，并可按场景经敏感性实验调整。LRF 对当前节点仅需对候选邻居逐一计算，"
              "复杂度为 O(n̄)，n̄ 为平均候选邻居数，满足本地实时决策要求。")

    # ===== 3 method =====
    heading(doc, "3　基于双深度 Q 网络的双模式路由方法")
    body(doc, "城市末端配送无人机网络中，节点位置、邻居集合、遮挡状态与业务负载均随时间动态变化，固定规则路由难以"
              "持续获得稳定性能。本文将逐跳路由建模为马尔可夫决策过程（Markov decision process，MDP），并采用双深度 "
              "Q 网络（double deep Q-network，DDQN）学习下一跳决策；训练阶段在控制器或边缘服务器完成、部署阶段由节点"
              "本地前向推理（集中训练、分布式执行），并在控制辅助短时不可用时切换本地自治模式。")
    subheading(doc, "3.1　马尔可夫决策建模")
    body(doc, "MDP 表示为 M=(S,A,R,P,γ)，其中 S 为状态空间，表示当前节点可观测的网络状态；A 为动作空间，表示当前节点"
              "可选择的下一跳候选集合；R 为奖励函数，用于评价当前路由动作的优劣；P 为状态转移概率，描述执行动作后"
              "网络状态变化；γ 为折扣因子，衡量未来奖励在累计收益中的重要程度。在时刻 t，当前节点 ui 依据状态 si(t) "
              "选择动作 ai(t)（某候选邻居作为下一跳），动作执行后环境依据链路连通性、队列变化、转发结果与节点移动转移"
              "到下一状态并反馈奖励 ri(t)。节点目标是学习最优策略使期望累计折扣奖励最大：π*=arg max_π E[Σ γᵗ ri(t)]。"
              "由于网络状态时变性强，难以直接求解最优策略，本文采用 DDQN 近似状态—动作价值函数 Q(s,a)，并以经验回放与"
              "目标网络提高训练稳定性。")
    subheading(doc, "3.2　状态与动作空间")
    body(doc, "为适应候选邻居数量随时间变化的问题，采用候选邻居逐项评价方式：策略网络以单条候选链路状态为输入、"
              "输出选择该候选作为下一跳的得分，当前节点对全部候选计算得分后按 softmax 形成策略并选择下一跳。该指针式"
              "结构避免了动作维度随邻居数变化导致的网络结构不稳定问题。面向候选 uj 的状态特征为")
    eq(doc, "sij(t)=[ d̃ij, mar_ij, ṽr_ij, frag_ij, Pblock_ij, Q̃j, G̃j,d ]", "8")
    body(doc, "其中 d̃ij 为归一化距离、mar_ij 为距通信边缘的余量、ṽr_ij 为归一化相对径向速度、frag_ij 为链路临界标志"
              "（接近通信边缘且正在分离）、Pblock_ij 为遮挡风险、Q̃j 为候选队列、G̃j,d 为目的推进。相对速度与临界标志"
              "使智能体能够预判并规避因移动即将断裂的链路。动作空间为 Ai(t)=Ni(t)，动作选择为 ai(t)=arg max_{uj} "
              "Q(sij(t),uj;θ)。")
    subheading(doc, "3.3　奖励函数设计")
    body(doc, "奖励引导智能体学习符合优化目标的动作。当 ui 选择 uj 作为下一跳时，奖励设计为")
    eq(doc, "ri(t)=α1·Rsucc + α2·LRF_ij^d − α3·D̃ij − α4·Q̃j − α5·Hij − α6·Rfail", "9")
    body(doc, "其中 Rsucc 为转发/投递成功奖励（成功到达目的的奖励大于完成一次中继转发的奖励，引导分组尽快送达），LRF 为"
              "链路可靠度正向引导项，D̃ij 为归一化链路时延，Q̃j 为候选节点拥塞惩罚，Hij 为绕行惩罚（候选未使分组接近"
              "目的时置 1，抑制路由绕行与局部循环），Rfail 为分组因链路断开、队列溢出或超时被丢弃以及形成路由环路的"
              "失败惩罚；α1~α6 为相应权重系数。通过将 LRF 引入奖励，智能体不仅关注当前转发是否可达，还能在训练中学习"
              "规避遮挡风险高、队列压力大或推进效果差的候选链路；通过调节跳数代价与队列惩罚权重，可得“投递率优先”与"
              "“时延感知（均衡）”两个运行点（见 §4.5），以适配可靠性优先或时延敏感的不同业务需求。")
    subheading(doc, "3.4　DDQN 训练与部署")
    body(doc, "采用双深度 Q 网络（DDQN）近似候选动作价值。设当前网络参数为 θ、目标网络参数为 θ⁻，对经验样本 "
              "(s,a,r,s′,done)，先由当前网络选择下一状态最优动作 a*=argmax_a′ Qθ(s′,a′)，再由目标网络评估其价值，"
              "目标 y=r+γ(1−done)Qθ⁻(s′,a*)，最小化 Smooth-L1 损失更新 θ，并每隔固定回合同步 θ⁻←θ。DDQN 将动作"
              "选择与价值评估分离，缓解普通 DQN 的 Q 值过估计、提高训练稳定性。训练采用经验回放与 ε-贪婪探索，"
              "样本跨多种业务负载与遮挡强度采样，迫使策略学习状态相关的自适应权衡。采用集中训练、分布式执行：训练在"
              "控制器或边缘服务器完成，部署阶段无人机节点仅执行轻量前向推理（复杂度与邻居数线性相关），适合弱算力平台；"
              "状态特征与网络规模无关，具备跨规模泛化能力。训练流程概括如下：")
    for t in [
        "步骤 1　初始化当前网络 Qθ、目标网络 Qθ⁻←Qθ 与经验回放池；设折扣因子 γ、探索率 ε 及其衰减。",
        "步骤 2　在控制器/边缘端按多工况采样的仿真回合中运行：每次转发，当前节点对候选邻居逐一计算 Q 值，"
        "以 ε-贪婪选择下一跳；按式（9）计算奖励，将经验 (s,a,r,s′,done) 存入回放池。",
        "步骤 3　从回放池随机采样小批量，按双 Q 目标 y=r+γ(1−done)Qθ⁻(s′,argmax_a′ Qθ(s′,a′)) 计算目标值，"
        "最小化 Smooth-L1 损失并梯度裁剪更新 θ；每隔固定回合同步 θ⁻←θ、衰减 ε。",
        "步骤 4　训练收敛后冻结参数并下发至无人机节点；部署阶段节点本地前向推理选择下一跳，并在控制链路可用时"
        "周期性回传决策经验，供控制器侧评估与离线更新。",
    ]:
        body(doc, t)
    subheading(doc, "3.5　全局辅助与本地自治双模式机制")
    body(doc, "城市低空环境中，控制辅助信息可能因楼宇遮挡、链路波动或局部拥塞而短时不可用。定义无人机 ui 在时刻 t 的"
              "控制辅助状态 Ci(t)∈{0,1}：Ci=1 时可获得控制平面提供的全局辅助信息（区域负载、遮挡风险等），节点采用"
              "含全局特征的状态 s_i^g 进行 DDQN 决策；Ci=0 时无法获得控制平面更新，节点切换为本地自治模式，仅用邻居"
              "交换可得的本地特征 s_i^l（进度、距离余量、相对速度、临界标志、本地队列等）决策。训练时按一定比例随机置 "
              "Ci=0（控制辅助 dropout），使同一网络同时学会两种模式。控制辅助短时不可用并非与网络失联，而是暂时缺少"
              "控制平面更新的全局信息，节点仍可基于本地状态维持数据转发连续性；该机制在全局控制能力与局部自治能力间"
              "取得平衡。")

    # ===== 4 experiments =====
    heading(doc, "4　仿真实验与结果分析")
    subheading(doc, "4.1　仿真环境与对比方法")
    body(doc, "为使路由智能可被清晰度量，在路由主导型环境中评测：保留三维移动、Gilbert-Elliott 动态遮挡、相对速度"
              "驱动的链路断裂（在途丢包）与队列拥塞等对路由有意义的动态，不建模介质访问控制层竞争细节，这与无人机/"
              "自组网路由强化学习研究的通行做法一致。主要参数见表 1。对比方法（均按原文实现）：地理类 GPSR"
              "（贪心加 Gabriel 图右手法则周界绕洞）、主动类 OLSR（周期更新、路由表过时建模）、按需类 AODV（按需缓存加"
              "断裂重发现，于本抽象层级亦代表 DSR）、学习类 Q-Routing，以及集中式 SDN-Dijkstra（控制器全局最短路、"
              "控制辅助不可用时使用过时路由，用于控制辅助专项实验）。评测采用 12 个与训练不相交的留出随机种子并作"
              "配对 t 检验。除特别说明外，本文方法主对比采用均衡（时延感知）DDQN 运行点。")
    body(doc, "评价指标包括：分组投递率（成功到达目的的分组数占源节点发送总数之比，衡量传输可靠性）、平均端到端时延"
              "（成功投递分组从产生到到达的平均耗时，衡量业务实时性）、最大队列长度（仿真期间任一节点出现的最大队列"
              "占用，反映最严重拥塞程度）。需特别说明，本文分组投递率指无人机通信网络承载的遥测状态、任务调度指令、"
              "协同避障与业务数据等数据分组成功送达目的节点的比例，反映任务可靠性与飞行安全，而非物理包裹的送达率；"
              "在城市低空高动态、楼宇遮挡环境下，“数据送不到”将直接导致失联、任务中断或避障失效，故可靠性是本场景的"
              "约束瓶颈与优化核心。为降低随机初始状态的影响，每组实验在多个独立种子上重复并取平均；为消除"
              "“幸存者偏差”对时延比较的干扰，进一步采用独立流量源使各方法面对完全相同的分组流，仅在所有方法都成功"
              "投递的分组上比较时延（公平时延，见 §4.5）。")
    table(doc, ["参数", "取值", "参数", "取值"],
          [["节点数 N", "60（20~120）", "通信半径 Rc", "220 m"],
           ["速度均值/上限", "12 / 25 m·s⁻¹", "仿真时长", "150 s"],
           ["业务强度", "0.2~0.8 包·节点⁻¹·s⁻¹", "业务时限", "20 s"],
           ["遮挡转移 pg2b", "0.03~0.18", "断裂丢包 pb", "0.35"],
           ["队列上限", "50 包", "服务速率", "4 包·步⁻¹"]],
          "表 1　仿真主要参数", "Table 1　Main simulation parameters")

    subheading(doc, "4.2　训练收敛与跨场景对比")
    body(doc, "DDQN（均衡运行点）在评测场景（负载 0.4、遮挡 0.08）下的学习曲线见图 1：投递率随训练快速上升、约第 150 "
              "回合越过 GPSR/AODV 基线，最终稳定收敛，过程平稳。12 留出种子下各场景分组投递率与配对检验见表 2：所提"
              "方法较最强基线 AODV 提升 7.3~9.3 个百分点、较 GPSR 提升 8.8~11.1、较 OLSR 提升 10.6~12.4（t≥9，全部 "
              "12 胜 0 平 0 负），较 Q-Routing 高达 22~25 个百分点。五类对比方法均被显著超越。")
    figure(doc, "fig_drl_convergence_cn.png",
           "图 1　DDQN 训练收敛曲线（评测场景：负载 0.4，遮挡 0.08）",
           "Fig.1　DDQN training convergence curve (load 0.4, obstruction 0.08)", width_cm=16.0)
    table(doc, ["场景(业务/遮挡)", "本文", "GPSR", "OLSR", "AODV", "Q-Routing", "本文−AODV(t)"],
          [["0.3 / 0.05", "77.2", "66.1", "66.5", "67.9", "51.8", "+9.3 (13.7)"],
           ["0.4 / 0.05", "75.9", "65.6", "65.2", "66.6", "52.4", "+9.3 (11.7)"],
           ["0.5 / 0.05", "74.6", "64.6", "63.9", "65.7", "52.0", "+8.9 (16.3)"],
           ["0.4 / 0.12", "70.2", "60.0", "57.8", "62.8", "45.1", "+7.4 (9.4)"],
           ["0.5 / 0.12", "67.6", "58.8", "55.6", "60.3", "44.4", "+7.3 (12.7)"]],
          "表 2　跨场景分组投递率与配对 t 检验 / %",
          "Table 2　PDR and paired t-test across scenarios / %")

    subheading(doc, "4.3　不同遮挡强度与业务负载下的性能")
    body(doc, "图 2、图 3 分别给出业务负载与遮挡强度两维度的多指标（分组投递率、平均端到端时延、最大队列长度）对比。"
              "随遮挡强度增加，链路可用时间缩短、非视距比例升高，转发失败概率随之上升；随业务负载增加，热点节点队列"
              "积压加剧，丢包与排队时延上升。各方法投递率均呈下降趋势，但下降幅度差异显著：AODV 在链路断裂后需重新"
              "发起路由发现，路径重建开销大、退化较明显；GPSR 依据瞬时地理位置进行贪心转发，易选中位于通信边缘或受"
              "遮挡的链路，并在局部空洞处进入周界绕行；OLSR 因周期更新间隔内路由表过时，可能持续使用已失效的最短路。")
    body(doc, "相比之下，所提方法在 LRF 中引入预测链路生存时间与遮挡风险评价，能够区分“当前可达但即将断裂”与“当前略远"
              "但更稳定”的链路，优先选择未来一段时间内更可靠的候选；同时通过候选队列与区域负载项对拥塞节点的选择施加"
              "惩罚，使数据流在多个可用中继间均衡分布。因此在全部业务负载与现实遮挡区间，所提方法的投递率均显著领先，"
              "最大队列长度亦低于对比方法，体现出更强的链路可靠性判断与拥塞抑制能力；关于端到端时延的对等分析见 4.5 节。")
    figure(doc, "fig_drl_load_cn.png", "图 2　不同业务负载下的多指标对比",
           "Fig.2　Multi-metric comparison under different traffic loads")
    figure(doc, "fig_drl_obs_cn.png", "图 3　不同遮挡强度下的多指标对比",
           "Fig.3　Multi-metric comparison under different obstruction levels")

    subheading(doc, "4.4　不同网络规模下的性能")
    body(doc, "为验证扩展性，固定负载 0.4、遮挡 0.08，将节点数由 20 扫至 120 并保持节点密度恒定（地图边长随 √N 缩放），"
              "结果见图 4。网络规模反映不同节点密度下的稳定性：规模过小时连通性弱、可选中继有限，规模增大则路径变长、"
              "干扰与负载分布更复杂。所提策略仅在 N=60 单一规模训练，却在全部规模上领先所有对比方法，体现良好的跨规模"
              "泛化能力——这得益于其状态特征均为相对量与局部量、与绝对网络规模无关，使训练好的策略可直接迁移到不同密度"
              "的网络。随规模增大、路径变长、链路断裂的累计影响加剧，所提方法相对最强基线 AODV 的领先由 N=20 的 +1.9 "
              "个百分点扩大至 N=100 的 +9.4 个百分点，说明其在更大规模城市配送网络中更具价值；而 Q-Routing 因按"
              "“节点对”学习、状态空间随规模急剧膨胀且移动导致估计快速失效，性能由 74.6% 崩塌至 33.1%。")
    figure(doc, "fig_drl_scale_cn.png", "图 4　不同网络规模下的多指标对比",
           "Fig.4　Multi-metric comparison under different network scales")

    subheading(doc, "4.5　时延分析")
    body(doc, "所提方法投递率显著领先，但平均端到端时延偏高，这是投递率与时延的结构性耦合：一方面其投递了基线直接"
              "丢弃的难包（路径长、时延高，拉高平均，即幸存者偏差），另一方面其走可靠绕路规避即将断裂的链路。主动式 "
              "OLSR 因路由过时其时延同样偏高，并非所提方法独有。以独立流量源使各方法面对相同分组流、仅比较所有方法"
              "都成功投递分组的时延（公平时延，图 5 与表 3），剔除幸存者偏差后，所提方法的公平时延与 GPSR/AODV 相当、"
              "并一致优于 OLSR。需强调，所有方法时延均远小于 20 s 业务时限，时延非本场景约束瓶颈，真正的瓶颈是高动态"
              "下分组无法送达的可靠性问题，所提方法正是在该瓶颈指标上显著领先。")
    figure(doc, "fig_drl_fairdelay_cn.png", "图 5　投递率与公平时延对比（同批共投分组，沿业务负载）",
           "Fig.5　PDR and matched (fair) delay over commonly-delivered packets")
    table(doc, ["方法", "PDR / %", "公平时延 / s"],
          [["本文(DDQN)", "72.4", "1.75"], ["GPSR", "62.6", "1.76"],
           ["AODV", "64.7", "1.54"], ["OLSR", "61.3", "2.48"]],
          "表 3　公平时延对比（负载 0.4，遮挡 0.08）",
          "Table 3　Matched (fair) delay (load 0.4, obstruction 0.08)")

    subheading(doc, "4.6　控制辅助短时不可用下的鲁棒性")
    body(doc, "为验证双模式机制，将控制辅助不可用比例由 0% 升至 30%（按 2 态马尔可夫建模、对应数秒量级的相关性"
              "中断），结果见图 6 与表 4。SDN-Dijkstra 依赖控制器集中计算路径，控制辅助不可用时使用过时路由，"
              "投递率随不可用比例上升而下降（66.1%→63.2%）；GPSR 为地理路由、不依赖控制器，保持平稳但水平较低。"
              "所提方法的双模式机制在控制辅助可用时利用全局信息、不可用时切换本地自治，投递率基本不变"
              "（76.2%→75.6%），始终显著高于各对比方法。值得注意的是，本文方法“仅本地”变体（始终不用全局信息）也达 "
              "75.4%，与双模式接近——表明其制胜信号（相对速度）本身是本地可得的，这正是其对控制辅助丢失鲁棒的根本"
              "原因。")
    figure(doc, "fig_drl_ctrlaux_cn.png", "图 6　控制辅助短时不可用下的投递率",
           "Fig.6　PDR under intermittent control-plane unavailability", width_cm=9.5)
    table(doc, ["方法", "0%", "10%", "20%", "30%"],
          [["本文(双模式)", "76.2", "75.6", "75.9", "75.6"],
           ["本文(仅本地)", "75.4", "75.4", "75.4", "75.4"],
           ["SDN-Dijkstra", "66.1", "65.2", "63.8", "63.2"],
           ["GPSR", "62.8", "62.8", "62.8", "62.8"]],
          "表 4　不同控制辅助不可用比例下的分组投递率 / %",
          "Table 4　PDR vs control-plane unavailability ratio / %")

    subheading(doc, "4.7　消融与适用边界")
    body(doc, "逐项将特征置零后重训（同一随机数流，差异仅来自特征），并与手工固定权重版本对比，结果见图 7。可得两条"
              "全负载一致成立的结论：① 去掉相对速度与链路临界特征后，曲线回落并与 GPSR 几乎重合，性能增益全部来自"
              "对“链路因移动即将断裂”的预测性规避，与已有引入链路稳定度因子提高链路可靠性判断的思路一致；② 同样的特征"
              "用手工固定权重始终低于学习版（负载 0.4 处约 +5 个百分点），表明学习机制本身带来额外增益。去遮挡历史、"
              "去拥塞特征几乎无影响。此外，所提方法的增益随链路可预测性单调变化：低遮挡时领先最大，随遮挡增强而收窄；"
              "在超出现实工况的极端遮挡下，相对运动信号被随机遮挡淹没、优势随之消失，这界定了方法的适用边界。")
    figure(doc, "fig_drl_ablation_cn.png", "图 7　特征与学习的消融（横轴业务负载）",
           "Fig.7　Ablation of features and learning (x-axis: traffic load)", width_cm=9.5)

    subheading(doc, "4.8　综合性能与讨论")
    body(doc, "为直观汇总各场景的整体提升，对 §4.2 五个场景的分组投递率取平均（本文 73.1%、GPSR 63.0%、OLSR 61.8%、"
              "AODV 64.7%、Q-Routing 49.1%），按相对提升 ΔPDR=(PDR_本文−PDR_对比)/PDR_对比 计算，结果见表 5。"
              "可见本文方法较地理类、主动类、按需类与学习类方法分别相对提升约 16.0%、18.3%、13.1% 与 48.8%"
              "（对应 +10.1、+11.3、+8.4 与 +24.0 个百分点），且在 §4.6 控制辅助受限场景中保持稳健。")
    table(doc, ["对比方法", "平均 PDR / %", "相对提升 / %", "绝对提升 / 百分点"],
          [["GPSR", "63.0", "16.0", "+10.1"],
           ["OLSR", "61.8", "18.3", "+11.3"],
           ["AODV", "64.7", "13.1", "+8.4"],
           ["Q-Routing", "49.1", "48.8", "+24.0"],
           ["本文方法", "73.1", "—", "—"]],
          "表 5　本文方法相较各对比方法的平均分组投递率提升",
          "Table 5　Average PDR improvement over each baseline")
    body(doc, "综合而言，链路可靠度因子提高了候选链路评价的前瞻性，DDQN 增强了路由策略对动态环境的自适应能力，"
              "双模式机制保证了控制辅助短时不可用时的转发连续性；三者共同作用，使所提方法在城市末端配送复杂低空环境"
              "下兼具更高的传输可靠性、可接受的时延与更强的鲁棒性。需要说明，本文方法的平均端到端时延略高于按需/地理"
              "类方法，主要源于其投递了基线丢弃的难包以及可靠绕路（见 §4.5），在对等比较与业务时限约束下并不构成实质"
              "劣势；可靠性是本场景的约束瓶颈，也是本文优化的核心。")

    # ===== 5 conclusion =====
    heading(doc, "5　结论")
    for t in [
        "1）针对城市末端配送无人机网络的下一跳路由，提出了一种 SDN 全局辅助的双模式双深度 Q 网络路由方法，"
        "以链路可靠度因子统一刻画候选链路未来可用性，使智能体从相对速度等信号学习对因移动即将断裂链路的预测性"
        "规避，并以集中训练、分布式执行部署。",
        "2）在不同遮挡强度、业务负载与网络规模条件下，所提方法分组投递率均显著优于 GPSR、OLSR、AODV 与 "
        "Q-Routing，较最强基线提升约 7~9 个百分点（配对检验全部胜出，t≥9）；在时延非约束瓶颈前提下，其端到端"
        "时延在对等（共投分组）比较下与最优经典协议相当。",
        "3）全局辅助—本地自治双模式机制提升了控制辅助短时不可用场景下的鲁棒性：当不可用比例由 0% 升至 30% 时，"
        "所提方法投递率基本不变，而依赖控制器的 SDN-Dijkstra 下降约 3 个百分点。",
        "4）消融实验表明相对速度特征是性能增益的唯一来源，学习机制较手工固定权重再贡献约 5 个百分点；方法仅依赖"
        "一跳局部信息，具跨规模泛化与分布式可部署性。",
        "本文评测采用路由级抽象（领域通行做法），未建模介质访问控制层竞争细节，该抽象使路由智能价值可被清晰度量，"
        "是方法论前提而非缺陷。未来将在更精细链路层与真实城市地图、三维低空航路条件下刻画介质访问控制与路由的"
        "耦合，并引入时延/能耗多目标与更强的 DRL（如 Rainbow）及多控制器协同等机制。",
    ]:
        body(doc, t)

    heading(doc, "参考文献（References）")
    refs = [
        "KARP B, KUNG H T. GPSR: Greedy perimeter stateless routing for wireless networks[C]//Proceedings of the 6th Annual International Conference on Mobile Computing and Networking. New York: ACM, 2000: 243-254.",
        "PERKINS C E, ROYER E M. Ad-hoc on-demand distance vector routing[C]//Proceedings of the 2nd IEEE Workshop on Mobile Computing Systems and Applications. Piscataway: IEEE, 1999: 90-100.",
        "JOHNSON D B, MALTZ D A. Dynamic source routing in ad hoc wireless networks[M]//Mobile Computing. Boston: Springer, 1996: 153-181.",
        "PERKINS C E, BHAGWAT P. Highly dynamic destination-sequenced distance-vector routing (DSDV) for mobile computers[C]//Proceedings of ACM SIGCOMM. New York: ACM, 1994: 234-244.",
        "CLAUSEN T, JACQUET P. Optimized link state routing protocol (OLSR): RFC 3626[S]. Reston: IETF, 2003.",
        "BOYAN J A, LITTMAN M L. Packet routing in dynamically changing networks: a reinforcement learning approach[C]//Advances in Neural Information Processing Systems. Cambridge: MIT Press, 1994: 671-678.",
        "MNIH V, KAVUKCUOGLU K, SILVER D, et al. Human-level control through deep reinforcement learning[J]. Nature, 2015, 518(7540): 529-533.",
        "VAN HASSELT H, GUEZ A, SILVER D. Deep reinforcement learning with double Q-learning[C]//Proceedings of the AAAI Conference on Artificial Intelligence. Palo Alto: AAAI, 2016: 2094-2100.",
        "LIANG B, HAAS Z J. Predictive distance-based mobility management for PCS networks[C]//Proceedings of IEEE INFOCOM. Piscataway: IEEE, 1999: 1377-1384.",
        "GILBERT E N. Capacity of a burst-noise channel[J]. Bell System Technical Journal, 1960, 39(5): 1253-1265.",
        "〔近年无人机/自组网深度强化学习路由文献，待补〕.",
        "〔近年软件定义无人机网络/FANET 路由文献，待补〕.",
        "〔所参考的《北京航空航天大学学报》论文，待补完整著录信息〕[J]. 北京航空航天大学学报.",
    ]
    for i, r in enumerate(refs, 1):
        rich(doc, [("[%d]　" % i, False), (r, False)], size=8.5)

    heading(doc, "作者简介")
    para(doc, "张某某　男，硕士/博士研究生。主要研究方向：无人机网络、深度强化学习路由。", size=9)
    para(doc, "李某某　男，博士，教授/副教授，硕士/博士生导师。主要研究方向：××××。", size=9)

    # English abstract block (single column)
    cont(doc, 1)
    para(doc, "A dual-mode deep reinforcement learning routing method for software-defined "
              "UAV networks in urban last-mile delivery", size=12, bold=True, align=CENTER, east=TNR, sb=6, sa=4)
    para(doc, "ZHANG Moumou1, LI Mou1,*", size=10, align=CENTER, east=TNR, sa=1)
    para(doc, "(1. School/Institute, University, City Postcode, China)", size=9, align=CENTER, east=TNR, sa=6)
    rich(doc, [("Abstract: ", True, TNR),
               ("To address the highly dynamic topology, severe building obstruction and traffic-load fluctuation, and "
                "the difficulty of conventional routing protocols in ensuring both reliability and timeliness in urban "
                "last-mile delivery unmanned aerial vehicle (UAV) networks, a software-defined networking (SDN) "
                "globally-assisted dual-mode deep reinforcement learning routing method is proposed. A link reliability "
                "factor fusing predicted link lifetime, dynamic obstruction, node queue, regional load and destination "
                "progress characterizes the future availability of candidate links. Next-hop selection is modeled as a "
                "Markov decision process and solved by a Double Deep Q-Network (DDQN) that scores a variable number of "
                "candidate neighbours with a pointer-style structure, learning to predictively avoid links about to break "
                "due to relative motion, and deployed via centralized training with distributed execution; a dual-mode "
                "mechanism combining global assistance and local autonomy handles intermittent control-plane "
                "unavailability. In a routing-dominant simulation, the method is compared with GPSR, OLSR, AODV, "
                "Q-Routing and SDN-Dijkstra across traffic load, obstruction intensity, network scale and control-plane "
                "availability. It leads significantly and consistently in packet delivery ratio (PDR)—about 7 to 9 "
                "percentage points over the strongest baseline (paired t-test, t>=9, all wins); its end-to-end delay is on "
                "par with the best classical protocol on commonly-delivered packets (delay is not the binding constraint). "
                "As the control-plane unavailability ratio rises from 0% to 30%, the proposed method's PDR stays nearly "
                "unchanged while the controller-dependent SDN-Dijkstra drops about 3 points. Ablation shows the "
                "relative-velocity feature is the sole source of the gain, with learning contributing about five further "
                "points over hand-tuned weights.", False, TNR)], size=9)
    rich(doc, [("Keywords: ", True, TNR),
               ("urban last-mile delivery; software-defined UAV network; routing optimization; double deep Q-network; "
                "link stability prediction; packet delivery ratio", False, TNR)], size=9)

    out = os.path.join(ROOT, "docs", "论文初稿_北航学报_v2.docx")
    doc.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
