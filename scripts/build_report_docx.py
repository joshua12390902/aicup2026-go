"""Build the Word file of the competition report in the organisers' format (AI CUP report guide: A4 portrait; Chinese text in 標楷體 (DFKai-SB), Latin text,
digits and symbols in Times New Roman; margins top/bottom 2.54 cm, left 3.17 cm, right 3.0 cm; title 20 pt bold, body 12 pt, single line spacing).
  python -I scripts/build_report_docx.py [OUT_DIR=outputs/submission_package]
Source: docs/competition_report.md (+ figures in docs/figures/). The header with the team members and the contact table ("作者聯絡資料表") hold personal data and
are kept out of git: if outputs/report_private/header.md exists it replaces the block between <!-- HEADER ... --> and <!-- /HEADER -->, and
outputs/report_private/contact.json (team, score, rank, members: role, name_zh, name_en, dept_zh, dept_en, phone, email) is appended as the contact table. Needs pandoc (3.x) only; the styles are set by editing the XML of pandoc's own output."""
import os, re, subprocess, sys, tempfile, zipfile
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(R)
OUT = sys.argv[1] if len(sys.argv) > 1 else 'outputs/submission_package'
NAME = 'TEAM_11818_圍棋棋力與風格預測競賽—競賽二：從圍棋棋譜預測玩家棋力等級.docx'
PRIV = 'outputs/report_private'
FONTS = '<w:rFonts w:ascii="Times New Roman" w:eastAsia="DFKai-SB" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'

md = open('docs/competition_report.md', encoding='utf-8').read()
if os.path.exists(f'{PRIV}/header.md'):
    md = re.sub(r'<!-- HEADER.*?<!-- /HEADER -->', lambda m: open(f'{PRIV}/header.md', encoding='utf-8').read(), md, flags=re.S)
md = re.sub(r'<!--.*?-->', '', md, flags=re.S)

def contact_table(d):  # "作者聯絡資料表" as one 6-column table laid out like the official one, but fitted inside the text width (8408 twips)
    from xml.sax.saxutils import escape
    # fixed widths sized from Times New Roman 12 pt advance widths: col 2 fits TEAM_11818, col 4 "Computational", col 5 the phone number,
    # col 6 the part of the e-mail before "@" (the address is broken before "@"; a whole address does not fit next to the other five columns)
    W = [700, 1575, 1378, 1603, 1378, 1774]; assert sum(W) == 8408  # each about 5.5% wider than its longest unbreakable string + margins
    line = lambda v: f'w:val="{v}" w:sz="{4 if v == "double" else 6}" w:space="0" w:color="000000"'
    def cell(i, paras, shade=False, bottom='single', jc='center'):
        ps = ''.join(f'<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="{jc}"/></w:pPr>'
                     + '<w:r><w:br/></w:r>'.join(f'<w:r><w:t xml:space="preserve">{escape(s)}</w:t></w:r>' for s in p.split('\n')) + '</w:p>' for p in paras)
        return (f'<w:tc><w:tcPr><w:tcW w:w="{W[i]}" w:type="dxa"/><w:tcBorders><w:top {line("single")}/><w:left {line("single")}/>'
                f'<w:bottom {line(bottom)}/><w:right {line("single")}/></w:tcBorders>' + ('<w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>' if shade else '')
                + '<w:tcMar><w:top w:w="60" w:type="dxa"/><w:left w:w="50" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/><w:right w:w="50" w:type="dxa"/></w:tcMar>'
                  f'<w:vAlign w:val="center"/></w:tcPr>{ps}</w:tc>')
    row = lambda h, cells: f'<w:tr><w:trPr><w:cantSplit/><w:trHeight w:val="{h}"/><w:jc w:val="center"/></w:trPr>{"".join(cells)}</w:tr>'
    rows = [row(725, [cell(0, ['隊伍名稱'], True, 'double'), cell(1, [d['team']], False, 'double'), cell(2, ['Private Leaderboard 成績'], True, 'double'),
                      cell(3, [d['score']], False, 'double'), cell(4, ['Private Leaderboard 名次'], True, 'double'), cell(5, [d['rank']], False, 'double')]),
            row(725, [cell(i, [s], True) for i, s in enumerate(['身分（隊長／隊員）', '姓名（中英）', '學校＋系所中文全稱', '學校＋系所英文全稱', '電話', 'E-mail'])])]
    ms = d['members'] + [{'role': f'隊員{k}'} for k in range(1, 5)][:max(0, 5 - len(d['members']))]
    for m in ms:
        e = m.get('email', ''); e = e.replace('@', '\n@') if e else ''
        rows.append(row(965 if m.get('name_zh') else 500, [cell(0, [m['role']], True), cell(1, [m.get('name_zh', ''), m.get('name_en', '')] if m.get('name_zh') else ['']),
                    cell(2, [m.get('dept_zh', '')]), cell(3, [m.get('dept_en', '')]), cell(4, [m.get('phone', '')]), cell(5, [e])]))
    return ('<w:tbl><w:tblPr><w:tblW w:w="8408" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/><w:tblLook w:val="0000"/></w:tblPr>'
            f'<w:tblGrid>{"".join(f"<w:gridCol w:w=\"{w}\"/>" for w in W)}</w:tblGrid>{"".join(rows)}</w:tbl>')

if os.path.exists(f'{PRIV}/contact.json'):
    import json
    md += ('\n\n```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n\n## 作者聯絡資料表\n\n```{=openxml}\n'
           + contact_table(json.load(open(f'{PRIV}/contact.json', encoding='utf-8'))) + '\n```\n')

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
    doc = re.sub(r'<w:rFonts [^>]*/>', '', doc)  # drop pandoc's own run fonts (code spans etc.)
    # every run also names the fonts directly (not only through the styles), for converters that ignore style inheritance (e.g. some PDF converters)
    doc = re.sub(r'<w:r>(?!<w:rPr>)', '<w:r><w:rPr>' + FONTS + '</w:rPr>', doc); doc = doc.replace('<w:r><w:rPr>', '<w:r><w:rPr>' + FONTS)
    doc = doc.replace('<w:rPr>' + FONTS + FONTS, '<w:rPr>' + FONTS); assert '<w:r>' not in re.sub(r'<w:r><w:rPr>' + re.escape(FONTS), '', doc)
    files['word/document.xml'] = doc.encode('utf-8')
    # font table: the declarations of the official template (DFKai-SB with its Chinese name 標楷體 and the Big5 charset), so that Word and PDF converters map
    # the font even where it is installed only under its Chinese name; pandoc's own table does not list DFKai-SB at all
    ft = files['word/fontTable.xml'].decode('utf-8'); ft = re.sub(r'<w:font w:name="(Times New Roman|DFKai-SB)">.*?</w:font>', '', ft, flags=re.S)
    ft = ft.replace('</w:fonts>', '<w:font w:name="Times New Roman"><w:panose1 w:val="02020603050405020304"/><w:charset w:val="00"/><w:family w:val="roman"/>'
                    '<w:pitch w:val="variable"/><w:sig w:usb0="E0002EFF" w:usb1="C000785B" w:usb2="00000009" w:usb3="00000000" w:csb0="000001FF" w:csb1="00000000"/></w:font>'
                    '<w:font w:name="DFKai-SB"><w:altName w:val="標楷體"/><w:panose1 w:val="03000509000000000000"/><w:charset w:val="88"/><w:family w:val="script"/>'
                    '<w:pitch w:val="fixed"/><w:sig w:usb0="00000003" w:usb1="080E0000" w:usb2="00000016" w:usb3="00000000" w:csb0="00100001" w:csb1="00000000"/></w:font></w:fonts>')
    files['word/fontTable.xml'] = ft.encode('utf-8')
    # list numbers and bullets: pandoc gives them no run properties, so Word set the tab after them in its fallback font (Arial in the PDF)
    nb = files['word/numbering.xml'].decode('utf-8'); nb = re.sub(r'<w:rPr>.*?</w:rPr>', '', nb, flags=re.S)
    nb = re.sub(r'(<w:lvl [^>]*>.*?)(</w:lvl>)', lambda m: m.group(1) + '<w:rPr>' + FONTS + '</w:rPr>' + m.group(2), nb, flags=re.S)
    files['word/numbering.xml'] = nb.encode('utf-8')
    os.makedirs(OUT, exist_ok=True); out = f'{OUT}/{NAME}'
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for n in zin.namelist(): z.writestr(n, files[n])
print(out, os.path.getsize(out), 'bytes; private header', 'yes' if os.path.exists(f'{PRIV}/header.md') else 'no', '; contact table', 'yes' if os.path.exists(f'{PRIV}/contact.json') else 'no')
