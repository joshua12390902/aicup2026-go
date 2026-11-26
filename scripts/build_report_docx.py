"""Build the Word file of the competition report in the organisers' format (AI CUP report guide: A4 portrait; Chinese text in 標楷體 (DFKai-SB), Latin text,
digits and symbols in Times New Roman; margins top/bottom 2.54 cm, left 3.17 cm, right 3.0 cm; title 20 pt bold, body 12 pt, single line spacing).
  python -I scripts/build_report_docx.py [OUT_DIR=outputs/submission_package]
Source: docs/competition_report.md (+ figures in docs/figures/). The header with the team members and the contact table ("作者聯絡資料表") hold personal data and
are kept out of git: if outputs/report_private/header.md exists it replaces the block between <!-- HEADER ... --> and <!-- /HEADER -->, and
outputs/report_private/contact.md is appended. Needs pandoc (3.x) only; the styles are set by editing the XML of pandoc's own output."""
import os, re, subprocess, sys, tempfile, zipfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(R)
OUT = sys.argv[1] if len(sys.argv) > 1 else 'outputs/submission_package'
NAME = 'TEAM_11818_圍棋棋力與風格預測競賽—競賽二：從圍棋棋譜預測玩家棋力等級.docx'
PRIV = 'outputs/report_private'
FONTS = '<w:rFonts w:ascii="Times New Roman" w:eastAsia="DFKai-SB" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'

md = open('docs/competition_report.md', encoding='utf-8').read()
if os.path.exists(f'{PRIV}/header.md'):
    md = re.sub(r'<!-- HEADER.*?<!-- /HEADER -->', lambda m: open(f'{PRIV}/header.md', encoding='utf-8').read(), md, flags=re.S)
if os.path.exists(f'{PRIV}/contact.md'):
    md += '\n' + open(f'{PRIV}/contact.md', encoding='utf-8').read()
md = re.sub(r'<!--.*?-->', '', md, flags=re.S)

def style(xml, sid, ppr='', rpr=''):  # add or replace paragraph / run properties of one style
    m = re.search(rf'<w:style [^>]*w:styleId="{sid}".*?</w:style>', xml, re.S)
    if not m:
        xml = xml.replace('</w:styles>', f'<w:style w:type="paragraph" w:customStyle="1" w:styleId="{sid}"><w:name w:val="{sid}"/><w:basedOn w:val="Normal"/>'
                                         f'<w:pPr/><w:rPr/></w:style></w:styles>')
        m = re.search(rf'<w:style [^>]*w:styleId="{sid}".*?</w:style>', xml, re.S)
    s = m.group(0)
    old_p = re.search(r'<w:pPr>.*?</w:pPr>', s, re.S); old_r = re.search(r'<w:rPr>.*?</w:rPr>', s, re.S)
    s = re.sub(r'<w:pPr>.*?</w:pPr>|<w:pPr/>|<w:rPr>.*?</w:rPr>|<w:rPr/>', '', s, flags=re.S)  # pPr, rPr are the last children of a paragraph style
    p_ = f'<w:pPr>{ppr}</w:pPr>' if ppr else (old_p.group(0) if old_p else ''); r_ = f'<w:rPr>{rpr}</w:rPr>' if rpr else (old_r.group(0) if old_r else '')
    s = s.replace('</w:style>', p_ + r_ + '</w:style>')
    return xml[:m.start()] + s + xml[m.end():]

with tempfile.TemporaryDirectory() as tmp:
    src, raw = f'{tmp}/report.md', f'{tmp}/raw.docx'
    open(src, 'w', encoding='utf-8').write(md)
    subprocess.run(['pandoc', '-f', 'markdown-auto_identifiers+pipe_tables', '-t', 'docx', '--resource-path', 'docs', '-o', raw, src], check=True)
    zin = zipfile.ZipFile(raw); files = {n: zin.read(n) for n in zin.namelist()}
    st = files['word/styles.xml'].decode('utf-8')
    st = re.sub(r'<w:rFonts [^>]*/>', '', st); st = re.sub(r'<w:color [^>]*/>', '', st); st = re.sub(r'<w:sz(Cs)? w:val="\d+"/>', '', st)
    st = re.sub(r'<w:docDefaults>.*?</w:docDefaults>', '<w:docDefaults><w:rPrDefault><w:rPr>' + FONTS + '<w:sz w:val="24"/><w:szCs w:val="24"/>'
                '<w:lang w:val="en-US" w:eastAsia="zh-TW"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/>'
                '</w:pPr></w:pPrDefault></w:docDefaults>', st, flags=re.S)
    st = re.sub(r'<w:spacing [^>]*/>', '<w:spacing w:before="0" w:after="120" w:line="240" w:lineRule="auto"/>', st)  # single spacing everywhere
    body = '<w:spacing w:before="0" w:after="120" w:line="240" w:lineRule="auto"/><w:jc w:val="both"/>'
    for sid in ('Normal', 'BodyText', 'FirstParagraph', 'Compact'):
        st = style(st, sid, ppr=body if sid != 'Compact' else '<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>', rpr=FONTS + '<w:sz w:val="24"/><w:szCs w:val="24"/>')
    st = style(st, 'ReportTitle', ppr='<w:spacing w:before="0" w:after="120" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/>',
               rpr=FONTS + '<w:b/><w:bCs/><w:sz w:val="40"/><w:szCs w:val="40"/>')
    st = style(st, 'ReportInfo', ppr='<w:spacing w:before="0" w:after="60" w:line="240" w:lineRule="auto"/>', rpr=FONTS + '<w:sz w:val="28"/><w:szCs w:val="28"/>')
    st = style(st, 'Heading2', ppr='<w:keepNext/><w:spacing w:before="360" w:after="120" w:line="240" w:lineRule="auto"/><w:outlineLvl w:val="1"/>',
               rpr=FONTS + '<w:b/><w:bCs/><w:sz w:val="40"/><w:szCs w:val="40"/>')  # chapter titles 20 pt bold as in the blank template
    st = style(st, 'Reference', ppr='<w:spacing w:before="0" w:after="120" w:line="240" w:lineRule="auto"/><w:ind w:left="480" w:hanging="480"/><w:jc w:val="left"/>',
               rpr=FONTS + '<w:sz w:val="24"/><w:szCs w:val="24"/>')  # APA hanging indent
    for sid in ('ImageCaption', 'CaptionedFigure', 'Figure'):
        st = style(st, sid, ppr='<w:keepNext/><w:spacing w:before="120" w:after="120" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/>', rpr=FONTS + '<w:i w:val="0"/><w:iCs w:val="0"/><w:sz w:val="24"/><w:szCs w:val="24"/>')
    for sid in ('VerbatimChar', 'Hyperlink'):
        st = re.sub(rf'(<w:style [^>]*w:styleId="{sid}".*?<w:rPr>)', lambda k: k.group(1) + FONTS, st, flags=re.S)
    files['word/styles.xml'] = st.encode('utf-8')
    doc = files['word/document.xml'].decode('utf-8')
    sect = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1701" w:bottom="1440" w:left="1797" w:header="851" w:footer="992" w:gutter="0"/>'
            '<w:cols w:space="425"/></w:sectPr>')
    doc = re.sub(r'<w:sectPr\b[^>]*/>|<w:sectPr\b.*?</w:sectPr>', '', doc, flags=re.S)  # pandoc writes <w:sectPr />; keep exactly one
    doc = doc.replace('</w:body>', sect + '</w:body>'); assert doc.count('<w:sectPr') == 1
    doc = re.sub(r'<w:rFonts [^>]*/>', '', doc)  # code spans etc. fall back to the style fonts
    files['word/document.xml'] = doc.encode('utf-8')
    os.makedirs(OUT, exist_ok=True); out = f'{OUT}/{NAME}'
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for n in zin.namelist(): z.writestr(n, files[n])
print(out, os.path.getsize(out), 'bytes; private header', 'yes' if os.path.exists(f'{PRIV}/header.md') else 'no', '; contact table', 'yes' if os.path.exists(f'{PRIV}/contact.md') else 'no')
