"""Export the submitted Figure 1 vector source to PDF."""
import argparse
import json
import subprocess
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import ContentStream, NameObject, FloatObject, ArrayObject

ROOT = Path(__file__).resolve().parent


def normalize_empty_pdf_spaces(raw: Path, output: Path) -> None:
    """Replace Cairo's invisible Type-3 space glyphs with equal text advances.

    This narrowly handles zero-ink space-only fonts from macOS librsvg. Every
    visible glyph stays embedded TrueType; unsupported Type-3 glyphs fail.
    """
    reader=PdfReader(raw);page=reader.pages[0]
    fonts=page['/Resources']['/Font']
    empty={}
    for key,value in fonts.items():
        f=value.get_object()
        if f.get('/Subtype')!='/Type3':continue
        assert list(f['/FontBBox'])==[0,0,0,0]
        assert list(f['/FontMatrix'])==[1,0,0,-1,0,0]
        assert f['/FirstChar']==f['/LastChar']==0 and len(f['/Widths'])==1
        assert '<00> <0020>' in f['/ToUnicode'].get_object().get_data().decode()
        for proc in f['/CharProcs'].values():
            tokens=proc.get_object().get_data().split()
            assert len(tokens)==7 and tokens[-1]==b'd1'
            assert all(float(v)==0 for v in tokens[1:6])
        empty[key]=float(f['/Widths'][0])
    fallback=next(k for k,v in fonts.items() if v.get_object().get('/Subtype')=='/TrueType')
    stream=ContentStream(page.get_contents(),reader)
    active=None;operations=[];count=0
    for operands,operator in stream.operations:
        if operator==b'Tf':
            active=operands[0]
            if active in empty:operands=[NameObject(fallback),operands[1]]
        elif active in empty and operator in [b'Tj',b'TJ']:
            entries=[operands[0]] if operator==b'Tj' else operands[0]
            converted=[]
            for item in entries:
                if isinstance(item,(str,bytes)):
                    chars=item.original_bytes if hasattr(item,'original_bytes') else bytes(item)
                    assert not chars or set(chars)=={0}
                    converted.append(FloatObject(-1000*empty[active]*len(chars)))
                    count+=len(chars)
                else:converted.append(item)
            operands=[ArrayObject(converted)];operator=b'TJ'
        operations.append((operands,operator))
    stream.operations=operations
    page[NameObject('/Contents')]=stream
    for key in empty:del fonts[key]
    writer=PdfWriter();writer.add_page(page)
    with output.open('wb') as f:writer.write(f)
    (output.parent/'F0_pdf_space_normalization.json').write_text(json.dumps({
        'raw_pdf':raw.name, 'type3_space_fonts_replaced':len(empty),
        'invisible_space_glyphs_replaced':count,
        'operation':'Equivalent numeric PDF text advances; no visible glyphs removed.'},indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / "assets/F0_construction.svg"
    raw = out / "F0_librsvg_raw.pdf"
    normalized = out / "F0_normalized.pdf"
    pdf = out / "F0_construction.pdf"
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(raw), str(source)], check=True)
    normalize_empty_pdf_spaces(raw, normalized)
    subprocess.run([
        "gs", "-q", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pdfwrite",
        "-dCompatibilityLevel=1.7", "-dEmbedAllFonts=true", "-dSubsetFonts=true",
        "-dCompressFonts=true", "-dDEVICEWIDTHPOINTS=720", "-dDEVICEHEIGHTPOINTS=342.96",
        "-dFIXEDMEDIA", "-sOutputFile=" + str(pdf), str(normalized),
    ], check=True)
    print(pdf)


if __name__ == "__main__":
    main()
