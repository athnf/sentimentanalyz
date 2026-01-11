import csv
import random
import os
from datetime import datetime

random.seed(42)

OUTPUT = "data/dataset_id_300.csv"

POS = "positive"
NEU = "neutral"
NEG = "negative"

# --- Building blocks (mix formal + casual + netizen) ---
subjects_pos = [
    "Pelayanan hari ini", "Aplikasi layanan publik", "Portal pemerintah", "Sistem baru",
    "Website layanan", "Customer service", "Petugas loket", "Program pelatihan digital"
]
subjects_neg = [
    "Pelayanan hari ini", "Aplikasi layanan publik", "Portal pemerintah", "Sistem baru",
    "Website layanan", "Customer service", "Petugas loket", "Server layanan"
]
subjects_neu = [
    "Kantor pelayanan", "Portal resmi", "Dinas terkait", "Pemerintah daerah",
    "Sistem layanan", "Layanan online", "Pengumuman resmi", "Jadwal layanan"
]

pos_phrases = [
    "cepat banget", "rapi dan jelas", "praktis parah", "super membantu",
    "smooth tanpa drama", "bener-bener efisien", "gak ribet sama sekali", "stabil dan responsif"
]
neg_phrases = [
    "lambatnya minta ampun", "error terus", "ngaco parah", "bikin emosi",
    "down mulu", "ga jelas arahnya", "gagal submit berkali-kali", "banyak bug"
]
neu_phrases = [
    "mengumumkan perubahan jam operasional", "menyampaikan informasi terbaru terkait layanan",
    "menjadwalkan pemeliharaan sistem", "menerbitkan panduan pengajuan berkas",
    "mengadakan sosialisasi layanan", "memberlakukan persyaratan tambahan", "memperbarui prosedur layanan"
]

pos_details = [
    "Alurnya enak diikutin, step-by-step jelas, dan status pengajuan bisa dipantau real-time.",
    "Petugasnya ramah, komunikatif, dan beneran bantu sampai beres.",
    "Gue gak perlu antre lama, prosesnya lebih transparan, dan hasilnya cepet keluar.",
    "UI aplikasinya gampang dipahami, upload dokumen lancar, notifikasi masuk terus.",
    "Ini upgrade yang bener, bukan cuma ganti tampilan doang."
]
neg_details = [
    "Udah nunggu lama, eh berkas ditolak tanpa alasan yang jelas—ngeselin.",
    "Pas jam sibuk langsung tumbang, server down, login gagal, terus disuruh coba lagi.",
    "Informasi persyaratan muter-muter dan bikin bingung, gak konsisten antara web dan petugas.",
    "Tiap mau submit selalu error, tidak ada notifikasi, dan progress hilang.",
    "Ini sistem kayak belum siap dipakai publik, serius."
]
neu_details = [
    "Perubahan mulai berlaku minggu depan dan informasi lengkap tersedia di situs resmi.",
    "Masyarakat diminta memperhatikan pengumuman untuk menghindari kesalahan jadwal.",
    "Layanan tertentu mungkin mengalami gangguan sementara selama proses pemeliharaan.",
    "Pemohon dapat membaca panduan dan menyiapkan dokumen sebelum pengajuan.",
    "Kebijakan ini berlaku untuk beberapa kategori layanan tertentu."
]

casual_endings_pos = [
    "Mantap sih.", "Worth it.", "Ini baru pelayanan.", "Gokil membantu.", "Auto puas."
]
casual_endings_neg = [
    "Capek anjir.", "Beneran nyebelin.", "Ga lagi-lagi.", "Fix bikin stress.", "Parah sih."
]
casual_endings_neu = [
    "Silakan cek info resminya.", "Ikutin pengumuman aja.", "Cek jadwalnya dulu.", "Info lengkap di portal.", "Begitu informasinya."
]


def make_positive():
    s = random.choice(subjects_pos)
    phrase = random.choice(pos_phrases)
    detail = random.choice(pos_details)
    end = random.choice(casual_endings_pos)
    return f"{s} {phrase}; {detail} {end}"

def make_negative():
    s = random.choice(subjects_neg)
    phrase = random.choice(neg_phrases)
    detail = random.choice(neg_details)
    end = random.choice(casual_endings_neg)
    return f"{s} {phrase}; {detail} {end}"

def make_neutral():
    s = random.choice(subjects_neu)
    phrase = random.choice(neu_phrases)
    detail = random.choice(neu_details)
    end = random.choice(casual_endings_neu)
    return f"{s} {phrase}. {detail} {end}"

def main():
    os.makedirs("data", exist_ok=True)

    rows = []
    for _ in range(100):
        rows.append((make_positive(), POS))
    for _ in range(100):
        rows.append((make_neutral(), NEU))
    for _ in range(100):
        rows.append((make_negative(), NEG))

    random.shuffle(rows)

    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(["text", "label"])
        writer.writerows(rows)

    print("✅ Dataset generated:", OUTPUT)
    print("Total rows:", len(rows))
    print("Preview:")
    for i in range(5):
        print("-", rows[i][1], ":", rows[i][0][:90], "...")

if __name__ == "__main__":
    main()
