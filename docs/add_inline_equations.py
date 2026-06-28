# -*- coding: utf-8 -*-
"""Convert curated INLINE equations (those that read as equations) into native
Word OMML, inserted mid-paragraph by run-splitting; surrounding prose preserved.
Bare single variables are intentionally left as text. Idempotent.
"""
import os
from lxml import etree
import latex2mathml.converter
from docx import Document
from docx.shared import Pt
from docx.oxml import parse_xml
from docx.oxml.ns import qn

DOCX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "论文初稿_北航学报_v2.docx")
XSL = r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL"
_XSLT = etree.XSLT(etree.parse(XSL))
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
SONG = "宋体"

# exact inline substring (as it appears in the docx) -> LaTeX
MAP = [
    ("G̃j,d(t)=max(0,(di,d(t)−dj,d(t))/di,d(t))",
     r"\tilde{G}_{j,d}(t)=\max(0,\ (d_{i,d}(t)-d_{j,d}(t))/d_{i,d}(t))"),
    ("T̃ij(t)=min(Tij(t)/Tmax, 1)",
     r"\tilde{T}_{ij}(t)=\min(T_{ij}(t)/T_{max},\ 1)"),
    ("dij(t)=‖pi(t)−pj(t)‖", r"d_{ij}(t)=\lVert p_i(t)-p_j(t)\rVert"),
    ("Q̃i(t)=Qi(t)/Qmax", r"\tilde{Q}_i(t)=Q_i(t)/Q_{max}"),
    ("ηpdr=Nrecv/Nsend", r"\eta_{pdr}=N_{recv}/N_{send}"),
    ("rij(t)=pj(t)−pi(t)", r"r_{ij}(t)=p_j(t)-p_i(t)"),
    ("vij(t)=vj(t)−vi(t)", r"v_{ij}(t)=v_j(t)-v_i(t)"),
    ("G(t)=(V(t),E(t))", r"G(t)=(V(t),E(t))"),
    ("M=(S,A,R,P,γ)", r"M=(S,A,R,P,\gamma)"),
    ("Tij(t)=Tmax", r"T_{ij}(t)=T_{max}"),
    ("Ai(t)=Ni(t)", r"A_i(t)=N_i(t)"),
    ("ai(t)=uj", r"a_i(t)=u_j"),
    ("Ni(t)=∅", r"N_i(t)=\varnothing"),
    ("Σωk=1", r"\sum_k \omega_k=1"),
]


def omath(latex):
    mm = latex2mathml.converter.convert(latex)
    out = _XSLT(etree.fromstring(mm.encode("utf-8"))).getroot()
    if out.tag == "{%s}oMathPara" % M:
        out = out.find("{%s}oMath" % M)
    return parse_xml(etree.tostring(out))


def song_run(p, text):
    r = p.add_run(text)
    r.font.name = "Times New Roman"; r.font.size = Pt(10)
    r._element.get_or_add_rPr().append(parse_xml(
        '<w:rFonts xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" w:eastAsia="%s"/>' % SONG))
    return r


def main():
    doc = Document(DOCX)
    n_par, n_eq = 0, 0
    for p in doc.paragraphs:
        if p._p.findall(".//{%s}oMath" % M):   # already has equations -> skip
            continue
        text = p.text
        if "=" not in text:
            continue
        matches = []
        for sub, latex in MAP:
            i = text.find(sub)
            while i >= 0:
                matches.append((i, i + len(sub), latex))
                i = text.find(sub, i + len(sub))
        if not matches:
            continue
        matches.sort()
        filt, last = [], -1
        for s, e, l in matches:
            if s >= last:
                filt.append((s, e, l)); last = e
        # rebuild paragraph: keep pPr, drop runs, interleave text + oMath
        for ch in list(p._p):
            if ch.tag == qn("w:r"):
                p._p.remove(ch)
        pos = 0
        for s, e, l in filt:
            if s > pos:
                song_run(p, text[pos:s])
            p._p.append(omath(l))
            n_eq += 1
            pos = e
        if pos < len(text):
            song_run(p, text[pos:])
        n_par += 1
    doc.save(DOCX)
    print("converted %d inline equations across %d paragraphs" % (n_eq, n_par))


if __name__ == "__main__":
    main()
