"""Recolour the three legacy composite supplementary PDFs to the Figure-07 palette."""
from pathlib import Path
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "journal_of_cheminformatics_submission" / "supplementary_figures"
FILES = [
    "Supplementary_Figure_S7_rat_transportability.pdf",
    "Supplementary_Figure_S8_rat_pathology_and_gene_effects.pdf",
    "Supplementary_Figure_S9_human_sensitivity_and_applicability.pdf",
]

# Exact Matplotlib PDF colour operators.  Neutral tones are retained; only the
# earlier saturated series colours are translated to the reference-07 palette.
REPLACEMENTS = {
    b"0.0862745098 0.5098039216 0.4784313725": b"0.3019607843 0.5254901961 0.1411764706",  # green
    b"0.9019607843 0.5254901961 0.2078431373": b"0.8862745098 0.6196078431 0.4000000000",  # peach
    b"0.1843137255 0.4196078431 0.6039215686": b"0.4352941176 0.5686274510 0.7921568627",  # blue
    b"0.7882352941 0.2980392157 0.2980392157": b"0.9411764706 0.3843137255 0.3764705882",  # coral
    b"0.0313725490 0.1882352941 0.4196078431": b"0.1294117647 0.2980392157 0.5921568627",  # navy
    b"0.1372549020 0.4549019608 0.4313725490": b"0.3019607843 0.5254901961 0.1411764706",
    b"0.8156862745 0.5333333333 0.2941176471": b"0.8862745098 0.6196078431 0.4000000000",
}

for name in FILES:
    path = FIG / name
    reader = PdfReader(path)
    writer = PdfWriter()
    writer.clone_document_from_reader(reader)
    for page in writer.pages:
        stream = page.get_contents()
        data = stream.get_data()
        for old, new in REPLACEMENTS.items():
            data = data.replace(old, new)
        stream.set_data(data)
    tmp = path.with_suffix(".recoloured.pdf")
    with tmp.open("wb") as handle:
        writer.write(handle)
    tmp.replace(path)
    print(path)
