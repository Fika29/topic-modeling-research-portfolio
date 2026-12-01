"""
TAHAP 3 — Formulir penilaian pakar FINAL (human evaluation, Major 1d)

Input : <hasil_tahap2>/human_eval_form.csv  (13 topik run final: 3 LDA K=3 + 10 BERTopic,
                                              anonim & teracak; kunci di human_eval_KEY_jangan_dibagikan.csv)
Output: <hasil_tahap2>/Formulir_Penilaian_Topik_FINAL.xlsx

Rubrik 3 kriteria (Likert 1-5) diadopsi dari protokol co-author (Daffa, paket v2):
Interpretability, Domain Relevance, Strategic Usefulness.
"""
import sys
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

RES = sys.argv[1] if len(sys.argv) > 1 else "hasil_tahap2"
form = pd.read_csv(f"{RES}/human_eval_form.csv")

RUBRIC = [
    ("Interpretability (Kejelasan tema)",
     "Sejauh mana kata kunci dan contoh judul membentuk satu tema riset Sistem Informasi yang koheren dan mudah dipahami.",
     ["Sangat tidak jelas: kata kunci acak/bercampur, tidak ada tema yang dapat dikenali.",
      "Kurang jelas: hanya sebagian kecil kata kunci berkaitan; tema ambigu.",
      "Cukup jelas: tema utama dapat ditebak, tetapi ada beberapa kata yang tidak cocok.",
      "Jelas: sebagian besar kata kunci konsisten dan mewakili sub-bidang SI yang spesifik.",
      "Sangat jelas: seluruh kata kunci membentuk konsep riset yang tajam dan langsung dapat diberi nama."]),
    ("Domain Relevance (Relevansi bidang)",
     "Sejauh mana tema mencerminkan topik riset nyata dalam disiplin Sistem Informasi dan konteks program studi.",
     ["Tidak relevan: bukan topik riset SI atau hanya kumpulan kata generik.",
      "Relevansi rendah: terlalu lokal (nama lokasi/instansi) atau terlalu umum tanpa fokus disiplin.",
      "Cukup relevan: berkaitan dengan SI secara umum, tetapi batas bidangnya kabur.",
      "Relevan: mewakili rumpun riset SI yang jelas dan bermakna secara akademik.",
      "Sangat relevan: mencerminkan fokus riset inti atau ciri khas Prodi SI secara akurat."]),
    ("Strategic Usefulness (Kegunaan untuk perencanaan riset)",
     "Sejauh mana topik bermanfaat bagi pengelola prodi untuk hibah, kelompok riset, kurikulum, dan roadmap penelitian.",
     ["Tidak berguna: terlalu abstrak atau berisik untuk dasar keputusan.",
      "Kurang berguna: tumpang tindih kuat dengan tema lain.",
      "Cukup berguna: memberi gambaran umum, tetapi terlalu luas/sempit untuk perencanaan.",
      "Berguna: dapat dipetakan ke kelompok riset, mata kuliah, atau skema pendanaan tertentu.",
      "Sangat berguna: sinyal tajam yang langsung dapat ditindaklanjuti untuk prioritas riset."]),
]

thin = Side(style="thin", color="999999")
border = Border(left=thin, right=thin, top=thin, bottom=thin)
head_fill = PatternFill("solid", fgColor="DCE6F1")
score_fill = PatternFill("solid", fgColor="FFF7D6")
wrap = Alignment(wrap_text=True, vertical="top")

wb = Workbook()
# ── Sheet 1: Petunjuk ────────────────────────────────────────────────
ws = wb.active
ws.title = "Petunjuk"
ws.column_dimensions["A"].width = 26
ws.column_dimensions["B"].width = 95
rows = [
    ("FORMULIR PENILAIAN PAKAR — TOPIK RISET PRODI SISTEM INFORMASI", None),
    ("Nama / Inisial Penilai:", ""),
    ("Bidang keahlian:", ""),
    ("Tanggal pengisian:", ""),
    (None, None),
    ("Tujuan", "Menilai kualitas 13 topik yang dihasilkan secara otomatis (topic modeling) dari publikasi dosen "
               "Prodi Sistem Informasi. Hasil penilaian dipakai dalam bentuk agregat untuk revisi paper di jurnal IJISA."),
    ("Langkah", "1) Buka sheet 'Penilaian'. 2) Untuk setiap topik, baca 10 kata kunci dan contoh judul. "
                "3) Beri nilai 1–5 pada tiga kolom kuning sesuai rubrik di bawah. "
                "4) Kolom Suggested_Label (usulan nama topik) dan Comments boleh diisi atau dikosongkan. "
                "5) Simpan dengan nama Penilaian_<InisialAnda>.xlsx dan kirim kembali."),
    ("Penting", "Isi secara mandiri, tanpa berdiskusi dengan penilai lain. Tidak ada jawaban benar atau salah. "
                "Topik berasal dari lebih dari satu metode, tetapi identitas metode sengaja disamarkan dan urutannya diacak. "
                "Contoh judul ditampilkan dalam bahasa aslinya. Perkiraan waktu: 20–30 menit."),
    (None, None),
    ("RUBRIK PENILAIAN (1–5)", None),
]
r = 1
for a, b in rows:
    if a is not None:
        ws.cell(r, 1, a).font = Font(bold=True, size=12 if r == 1 else 10)
    if b is not None:
        c = ws.cell(r, 2, b)
        c.alignment = wrap
        if a and a.endswith(":"):
            c.border = Border(bottom=thin)
    r += 1
for name, desc, levels in RUBRIC:
    ws.cell(r, 1, name).font = Font(bold=True)
    ws.cell(r, 1).alignment = wrap
    ws.cell(r, 2, desc).alignment = wrap
    ws.cell(r, 1).fill = head_fill
    ws.cell(r, 2).fill = head_fill
    r += 1
    for i, lv in enumerate(levels, 1):
        ws.cell(r, 1, f"   {i}").alignment = Alignment(horizontal="left")
        ws.cell(r, 2, lv).alignment = wrap
        r += 1
    r += 1

# ── Sheet 2: Penilaian ───────────────────────────────────────────────
wp = wb.create_sheet("Penilaian")
cols = ["Topic_Code", "Top_10_Keywords", "Example_Titles",
        "Interpretability (1-5)", "Domain_Relevance (1-5)", "Strategic_Usefulness (1-5)",
        "Suggested_Label", "Comments"]
widths = [11, 34, 70, 15, 15, 15, 28, 30]
for j, (cname, w) in enumerate(zip(cols, widths), 1):
    c = wp.cell(1, j, cname)
    c.font = Font(bold=True)
    c.fill = head_fill
    c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
    c.border = border
    wp.column_dimensions[c.column_letter].width = w
dv = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True,
                    showErrorMessage=True, errorTitle="Nilai tidak valid", error="Isi angka bulat 1 sampai 5.")
wp.add_data_validation(dv)
for i, row in form.reset_index(drop=True).iterrows():
    rr = i + 2
    vals = [row["Topic_Code"], row["Top_10_Keywords"], row["Example_Titles"], None, None, None, None, None]
    for j, v in enumerate(vals, 1):
        c = wp.cell(rr, j, v)
        c.alignment = wrap
        c.border = border
        if 4 <= j <= 6:
            c.fill = score_fill
            c.alignment = Alignment(horizontal="center", vertical="top")
            dv.add(c)
    wp.row_dimensions[rr].height = 130
wp.freeze_panes = "B2"
for sh in (ws, wp):
    sh.page_setup.orientation = "landscape"
    sh.page_setup.paperSize = sh.PAPERSIZE_A4
    sh.page_setup.fitToWidth = 1
    sh.page_setup.fitToHeight = 0
    sh.sheet_properties.pageSetUpPr.fitToPage = True
wp.print_title_rows = "1:1"
wb.save(f"{RES}/Formulir_Penilaian_Topik_FINAL.xlsx")
print(f"OK: {len(form)} topik -> {RES}/Formulir_Penilaian_Topik_FINAL.xlsx")
