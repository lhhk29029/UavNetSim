# -*- coding: utf-8 -*-
"""Replace the plain-text display equations in the manuscript with native Word
(OMML) equations, editable in Word's equation editor and one-click convertible
to MathType (MathType -> Convert Equations -> Word equations to MathType).

LaTeX -> MathML (latex2mathml) -> OMML (Office MML2OMML.XSL) -> inserted into the
existing .docx, preserving all other edits (incl. the user's title change).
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

# LaTeX for each numbered display equation (must match the manuscript content)
EQS = {
    1: r"p_i(t)=(x_i(t),\ y_i(t),\ H),\ \ v_i(t)=(v_i^{x}(t),\ v_i^{y}(t),\ v_i^{h}(t))",
    2: r"N_i(t)=\{\,u_j \mid d_{ij}(t)\le R_c,\ u_j\in U,\ j\ne i\,\}",
    3: r"Q_i(t+1)=\min\{Q_{max},\ \max[0,\ Q_i(t)+A_i(t)-D_i(t)]\}",
    4: r"\tilde{L}_j(t)=\frac{1}{|N_j(t)|}\sum_{u_k\in N_j(t)}\frac{Q_k(t)}{Q_{max}}",
    5: r"\max_{\pi}\ E\left[\lambda_1\eta_{pdr}-\lambda_2\bar{D}_{e2e}-\lambda_3 Q_{max}\right]",
    6: r"T_{ij}(t)=\frac{-r_{ij}(t)\cdot v_{ij}(t)+\sqrt{(r_{ij}\cdot v_{ij})^{2}-\lVert v_{ij}\rVert^{2}(\lVert r_{ij}\rVert^{2}-R_c^{2})}}{\lVert v_{ij}\rVert^{2}}",
    7: r"LRF_{ij}^{d}(t)=\omega_1\tilde{T}_{ij}+\omega_2(1-P_{block}^{ij})+\omega_3(1-\tilde{Q}_j)+\omega_4(1-\tilde{L}_j)+\omega_5\tilde{G}_{j,d}",
    8: r"s_{ij}(t)=[\,\tilde{d}_{ij},\ m_{ij},\ \tilde{v}_{ij}^{r},\ f_{ij},\ P_{block}^{ij},\ \tilde{Q}_j,\ \tilde{G}_{j,d}\,]",
    9: r"r_i(t)=\alpha_1 R_{succ}+\alpha_2 LRF_{ij}^{d}-\alpha_3\tilde{D}_{ij}-\alpha_4\tilde{Q}_j-\alpha_5 H_{ij}-\alpha_6 R_{fail}",
}


def latex_to_omath(latex):
    mathml = latex2mathml.converter.convert(latex)
    omml = _XSLT(etree.fromstring(mathml.encode("utf-8")))
    root = omml.getroot()
    # unwrap oMathPara -> oMath so the equation number can stay on the same line
    if root.tag == "{%s}oMathPara" % M:
        omath = root.find("{%s}oMath" % M)
    else:
        omath = root
    return parse_xml(etree.tostring(omath))


def main():
    doc = Document(DOCX)
    replaced = 0
    for p in doc.paragraphs:
        txt = p.text.strip()
        # skip paragraphs that already contain an OMML equation (idempotent re-run)
        if p._p.findall(".//{%s}oMath" % M):
            continue
        n = None
        for k in EQS:
            if txt.endswith("(%d)" % k) or txt.endswith("（%d）" % k):
                n = k; break
        if n is None:
            continue
        # clear existing runs (keep pPr / alignment)
        for child in list(p._p):
            if child.tag == qn("w:r"):
                p._p.remove(child)
        # insert the OMML equation, then the equation number
        p._p.append(latex_to_omath(EQS[n]))
        num = p.add_run("    (%d)" % n)
        num.font.name = "Times New Roman"; num.font.size = Pt(10)
        replaced += 1
        print("replaced equation (%d)" % n)
    doc.save(DOCX)
    print("replaced %d equations -> %s" % (replaced, DOCX))


if __name__ == "__main__":
    main()
