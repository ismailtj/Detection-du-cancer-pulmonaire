#!/usr/bin/env python3
"""Génère un rapport Markdown et PDF pour la Partie 3 à partir des fichiers produits.
Entrées attendues dans `outputs/partie3/`: `partie3_report.txt`, `confusion_matrix.png`, `roc.png`, `permutation_importance.txt`.
"""
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

def read_text(path: Path) -> str:
    if not path.exists():
        return ''
    return path.read_text(encoding='utf-8')


def generate_markdown(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    txt = read_text(out_dir / 'partie3_report.txt')
    perm = read_text(out_dir / 'permutation_importance.txt')

    md = []
    md.append('# Rapport - Partie 3 : Analyse et interprétation')
    md.append('')
    md.append('## Résumé')
    md.append('')
    md.append('```
'+ (txt or 'Aucun rapport texte trouvé') + '
```
')
    md.append('')
    if (out_dir / 'confusion_matrix.png').exists():
        md.append('## Matrice de confusion')
        md.append('![](confusion_matrix.png)')
    if (out_dir / 'roc.png').exists():
        md.append('## ROC')
        md.append('![](roc.png)')
    if perm:
        md.append('## Permutation importance (extrait)')
        md.append('```
'+ perm[:1000] + '
```
')

    md_text = '\n'.join(md)
    (out_dir / 'REPORT_PARTIE3.md').write_text(md_text, encoding='utf-8')
    return out_dir / 'REPORT_PARTIE3.md'


def generate_pdf_from_md(md_path: Path, out_pdf: Path):
    # simple PDF generator that writes text and embeds images if present
    c = canvas.Canvas(str(out_pdf), pagesize=A4)
    width, height = A4
    y = height - 50
    lines = md_path.read_text(encoding='utf-8').splitlines()
    for line in lines:
        if line.startswith('# '):
            c.setFont('Helvetica-Bold', 16)
            text = line[2:]
            c.drawString(40, y, text)
            y -= 24
        elif line.startswith('## '):
            c.setFont('Helvetica-Bold', 12)
            text = line[3:]
            c.drawString(40, y, text)
            y -= 18
        elif line.startswith('![](') and line.endswith(')'):
            img_rel = line[4:-1]
            img_path = md_path.parent / img_rel
            if img_path.exists():
                try:
                    ir = ImageReader(str(img_path))
                    iw, ih = ir.getSize()
                    aspect = ih / iw
                    draw_w = width - 80
                    draw_h = draw_w * aspect
                    if y - draw_h < 40:
                        c.showPage()
                        y = height - 50
                    c.drawImage(ir, 40, y - draw_h, width=draw_w, height=draw_h)
                    y -= draw_h + 10
                except Exception:
                    pass
        else:
            c.setFont('Helvetica', 10)
            # wrap line if needed
            for part in [line[i:i+100] for i in range(0, len(line), 100)]:
                if y < 60:
                    c.showPage()
                    y = height - 50
                c.drawString(40, y, part)
                y -= 12
    c.save()
    return out_pdf


def main():
    out_dir = Path('outputs/partie3')
    md = generate_markdown(out_dir)
    pdf = out_dir / 'REPORT_PARTIE3.pdf'
    generate_pdf_from_md(md, pdf)
    print('Generated', md, 'and', pdf)


if __name__ == '__main__':
    main()
