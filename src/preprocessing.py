"""Indonesian text preprocessing pipeline with step-by-step trace support."""

from __future__ import annotations

import re
from typing import Iterable

try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

    _HAS_SASTRAWI = True
except ImportError:
    _HAS_SASTRAWI = False

DEFAULT_ID_STOPWORDS: frozenset[str] = frozenset(
    {
        "ada", "adalah", "adanya", "adapun", "agak", "agaknya", "agar", "akan",
        "akankah", "akhir", "akhiri", "akhirnya", "aku", "akulah", "amat",
        "amatlah", "anda", "andalah", "antar", "antara", "antaranya", "apa",
        "apaan", "apabila", "apakah", "apalagi", "apatah", "artinya", "asal",
        "asalkan", "atas", "atau", "ataukah", "ataupun", "awal", "awalnya",
        "bagai", "bagaikan", "bagaimana", "bagaimanakah", "bagaimanapun",
        "bagi", "bagian", "bahkan", "bahwa", "bahwasanya", "baik", "bakal",
        "bakalan", "balik", "banyak", "bapak", "baru", "bawah", "beberapa",
        "begini", "beginian", "beginikah", "beginilah", "begitu", "begitukah",
        "begitulah", "begitupun", "bekerja", "belakang", "belakangan", "belum",
        "belumlah", "benar", "benarkah", "benarlah", "berada", "berakhir",
        "berakhirlah", "berakhirnya", "berapa", "berapakah", "berapalah",
        "berapapun", "berarti", "berawal", "berbagai", "berdatangan", "beri",
        "berikan", "berikut", "berikutnya", "berjumlah", "berkali", "berkata",
        "berkehendak", "berkeinginan", "berkenaan", "berlainan", "berlalu",
        "berlangsung", "berlebih", "bermacam", "bermaksud", "bermula",
        "bersama", "bersiap", "bertanya", "berturut", "bertutur", "berujar",
        "berupa", "besar", "betul", "betulkah", "biasa", "biasanya", "bila",
        "bilakah", "bisa", "bisakah", "boleh", "bolehkah", "bolehlah", "buat",
        "bukan", "bukankah", "bukanlah", "bukannya", "bulan", "bung", "cara",
        "caranya", "cukup", "cukupkah", "cukuplah", "cuma", "dahulu", "dalam",
        "dan", "dapat", "dari", "daripada", "datang", "dekat", "demi",
        "demikian", "demikianlah", "dengan", "depan", "di", "dia", "diakhiri",
        "diakhirinya", "dialah", "diantara", "diantaranya", "diberi",
        "diberikan", "diberikannya", "dibuat", "dibuatnya", "didapat",
        "didatangkan", "digunakan", "diibaratkan", "diibaratkannya", "diingat",
        "diinginkan", "dijawab", "dijelaskan", "dijelaskannya", "dikarenakan",
        "dikatakan", "dikatakannya", "dikerjakan", "diketahui", "diketahuinya",
        "dikira", "dilakukan", "dilalui", "dilihat", "dimaksud", "dimaksudkan",
        "dimaksudkannya", "dimaksudnya", "diminta", "dimintai", "dimisalkan",
        "dimulai", "dimulailah", "dimulainya", "dimungkinkan", "dini",
        "dipastikan", "diperbuat", "diperbuatnya", "dipergunakan",
        "diperkirakan", "diperlihatkan", "diperlukan", "diperlukannya",
        "dipersoalkan", "dipertanyakan", "dipunyai", "diri", "dirinya",
        "disampaikan", "disebut", "disebutkan", "disebutkannya", "disini",
        "disinilah", "ditambahkan", "ditandaskan", "ditanya", "ditanyai",
        "ditanyakan", "ditegaskan", "ditujukan", "ditunjuk", "ditunjuki",
        "ditunjukkan", "ditunjukkannya", "ditunjuknya", "dituturkan",
        "dituturkannya", "diucapkan", "diucapkannya", "diungkapkan", "dong",
        "dua", "dulu", "empat", "enggak", "enggaknya", "entah", "entahlah",
        "guna", "gunakan", "hal", "hampir", "hanya", "hanyalah", "hari",
        "harus", "haruslah", "harusnya", "hendak", "hendaklah", "hendaknya",
        "hingga", "ia", "ialah", "ibarat", "ibaratkan", "ibaratnya", "ibu",
        "ikut", "ingat", "ingin", "inginkah", "inginkan", "ini", "inikah",
        "inilah", "itu", "itukah", "itulah", "jadi", "jadilah", "jadinya",
        "jangan", "jangankan", "janganlah", "jauh", "jawab", "jawaban",
        "jawabnya", "jelas", "jelaskan", "jelaslah", "jelasnya", "jika",
        "jikalau", "juga", "jumlah", "jumlahnya", "justru", "kala", "kalau",
        "kalaulah", "kalaupun", "kalian", "kami", "kamilah", "kamu", "kamulah",
        "kan", "kapan", "kapankah", "kapanpun", "karena", "karenanya", "kasus",
        "kata", "katakan", "katakanlah", "katanya", "ke", "keadaan",
        "kebetulan", "kecil", "kedua", "keduanya", "keinginan", "kelamaan",
        "kelihatan", "kelihatannya", "kelima", "keluar", "kembali", "kemudian",
        "kemungkinan", "kemungkinannya", "kenapa", "kepada", "kepadanya",
        "kesampaian", "keseluruhan", "keseluruhannya", "keterlaluan", "ketika",
        "khususnya", "kini", "kinilah", "kira", "kiranya", "kita", "kitalah",
        "kok", "kurang", "lagi", "lagian", "lah", "lain", "lainnya", "lalu",
        "lama", "lamanya", "lanjut", "lanjutnya", "lebih", "lewat", "lima",
        "luar", "macam", "maka", "makanya", "makin", "malah", "malahan",
        "mampu", "mampukah", "mana", "manakala", "manalagi", "masa", "masalah",
        "masalahnya", "masih", "masihkah", "masing", "mau", "maupun",
        "melainkan", "melakukan", "melalui", "melihat", "melihatnya", "memang",
        "memastikan", "memberi", "memberikan", "membuat", "memerlukan",
        "memihak", "meminta", "memintakan", "memisalkan", "memperbuat",
        "mempergunakan", "memperkirakan", "memperlihatkan", "mempersiapkan",
        "mempersoalkan", "mempertanyakan", "mempunyai", "memulai",
        "memungkinkan", "menaiki", "menambahkan", "menandaskan", "menanti",
        "menantikan", "menanya", "menanyai", "menanyakan", "mendapat",
        "mendapatkan", "mendatang", "mendatangi", "mendatangkan", "menegaskan",
        "mengakhiri", "mengapa", "mengatakan", "mengatakannya", "mengenai",
        "mengerjakan", "mengetahui", "menggunakan", "menghendaki",
        "mengibaratkan", "mengibaratkannya", "mengingat", "mengingatkan",
        "menginginkan", "mengira", "mengucapkan", "mengucapkannya",
        "mengungkapkan", "menjadi", "menjawab", "menjelaskan", "menuju",
        "menunjuk", "menunjuki", "menunjukkan", "menunjuknya", "menurut",
        "menuturkan", "menyampaikan", "menyangkut", "menyatakan",
        "menyebutkan", "menyeluruh", "menyiapkan", "merasa", "mereka",
        "merekalah", "merupakan", "meski", "meskipun", "meyakini",
        "meyakinkan", "minta", "mirip", "misal", "misalkan", "misalnya",
        "mula", "mulai", "mulailah", "mulanya", "mungkin", "mungkinkah", "nah",
        "naik", "namun", "nanti", "nantinya", "nyaris", "nyatanya", "oleh",
        "olehnya", "pada", "padahal", "padanya", "pak", "paling", "panjang",
        "pantas", "para", "pasti", "pastilah", "penting", "pentingnya", "per",
        "percuma", "perlu", "perlukah", "perlunya", "pernah", "persoalan",
        "pertama", "pertanyaan", "pertanyakan", "pihak", "pihaknya", "pukul",
        "pula", "pun", "punya", "rasa", "rasanya", "rata", "rupanya", "saat",
        "saatnya", "saja", "sajalah", "saling", "sama", "sambil", "sampai",
        "sampaikan", "sana", "sangat", "sangatlah", "satu", "saya", "sayalah",
        "se", "sebab", "sebabnya", "sebagai", "sebagaimana", "sebagainya",
        "sebagian", "sebaik", "sebaiknya", "sebaliknya", "sebanyak",
        "sebegini", "sebegitu", "sebelum", "sebelumnya", "sebenarnya",
        "seberapa", "sebesar", "sebetulnya", "sebisanya", "sebuah", "sebut",
        "sebutlah", "sebutnya", "secara", "secukupnya", "sedang", "sedangkan",
        "sedemikian", "sedikit", "sedikitnya", "seenaknya", "segala",
        "segalanya", "segera", "seharusnya", "sehingga", "seingat", "sejak",
        "sejauh", "sejenak", "sejumlah", "sekadar", "sekadarnya", "sekali",
        "sekalian", "sekaligus", "sekalipun", "sekarang", "sekecil", "seketika",
        "sekiranya", "sekitar", "sekitarnya", "sekurang", "sekurangnya",
        "sela", "selain", "selaku", "selalu", "selama", "selamanya",
        "selanjutnya", "seluruh", "seluruhnya", "semacam", "semakin",
        "semampu", "semampunya", "semasa", "semasih", "semata", "semaunya",
        "sementara", "semisal", "semisalnya", "sempat", "semua", "semuanya",
        "semula", "sendiri", "sendirian", "sendirinya", "seolah", "seorang",
        "sepanjang", "sepantasnya", "sepantasnyalah", "seperlunya", "seperti",
        "sepertinya", "sepihak", "sering", "seringnya", "serta", "serupa",
        "sesaat", "sesama", "sesampai", "sesegera", "sesekali", "seseorang",
        "sesuatu", "sesuatunya", "sesudah", "sesudahnya", "setelah",
        "setempat", "setengah", "seterusnya", "setiap", "setiba", "setibanya",
        "setidak", "setidaknya", "setinggi", "seusai", "sewaktu", "siap",
        "siapa", "siapakah", "siapapun", "sini", "sinilah", "soal", "soalnya",
        "suatu", "sudah", "sudahkah", "sudahlah", "supaya", "tadi", "tadinya",
        "tahu", "tahun", "tak", "tambah", "tambahnya", "tampak", "tampaknya",
        "tandas", "tandasnya", "tanpa", "tanya", "tanyakan", "tanyanya",
        "tapi", "tegas", "tegasnya", "telah", "tempat", "tengah", "tentang",
        "tentu", "tentulah", "tentunya", "tepat", "terakhir", "terasa",
        "terbanyak", "terdahulu", "terdapat", "terdiri", "terhadap",
        "terhadapnya", "teringat", "terjadi", "terjadilah", "terjadinya",
        "terkira", "terlalu", "terlebih", "terlihat", "termasuk", "ternyata",
        "tersampaikan", "tersebut", "tersebutlah", "tertentu", "tertuju",
        "terus", "terutama", "tetap", "tetapi", "tiap", "tiba", "tidak",
        "tidakkah", "tidaklah", "tiga", "tinggi", "toh", "tunjuk", "turut",
        "tutur", "tuturnya", "ucap", "ucapnya", "ujar", "ujarnya", "umum",
        "umumnya", "ungkap", "ungkapnya", "untuk", "usah", "usai", "waduh",
        "wah", "wahai", "waktu", "waktunya", "walau", "walaupun", "wong",
        "yaitu", "yakin", "yakni", "yang",
    }
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-zA-Z\s]+")
_WHITESPACE_RE = re.compile(r"\s+")

class TextPreprocessor:
    """Preprocessing pipeline for Indonesian news text and queries."""

    def __init__(
        self,
        use_stopword: bool = True,
        use_stemming: bool = True,
        extra_stopwords: Iterable[str] | None = None,
    ) -> None:
        self.use_stopword = use_stopword
        self.use_stemming = use_stemming

        stopwords = set(DEFAULT_ID_STOPWORDS)
        if _HAS_SASTRAWI:
            sastrawi_sw = StopWordRemoverFactory().get_stop_words()
            stopwords.update(sastrawi_sw)
        if extra_stopwords:
            stopwords.update(w.strip().lower() for w in extra_stopwords if w.strip())
        self.stopwords: frozenset[str] = frozenset(stopwords)

        self._stemmer = StemmerFactory().create_stemmer() if (_HAS_SASTRAWI and use_stemming) else None
        self._stem_cache: dict[str, str] = {}

    @staticmethod
    def normalize_text(text: str) -> str:
        """Remove URLs, HTML tags, non-alphabetic characters, and extra spaces."""
        if not text:
            return ""
        cleaned = _URL_RE.sub(" ", str(text))
        cleaned = _HTML_RE.sub(" ", cleaned)
        cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
        cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
        return cleaned

    @staticmethod
    def case_fold(text: str) -> str:
        """Convert text to lowercase."""
        return text.lower()

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Split normalized lowercase text into alphabetic tokens (length >= 2)."""
        return [tok for tok in text.split() if len(tok) >= 2]

    def remove_stopwords(self, tokens: list[str]) -> list[str]:
        """Filter out Indonesian stopwords."""
        if not self.use_stopword:
            return list(tokens)
        return [tok for tok in tokens if tok not in self.stopwords]

    def stem_tokens(self, tokens: list[str]) -> list[str]:
        """Apply Sastrawi Indonesian stemming with memoization."""
        if not self.use_stemming or self._stemmer is None:
            return list(tokens)
        stemmed: list[str] = []
        for tok in tokens:
            cached = self._stem_cache.get(tok)
            if cached is None:
                cached = self._stemmer.stem(tok)
                self._stem_cache[tok] = cached
            if len(cached) >= 2:
                stemmed.append(cached)
        return stemmed

    def preprocess_with_trace(self, text: str) -> dict[str, object]:
        """Run full pipeline and return intermediate outputs for inspection/reporting."""
        normalized = self.normalize_text(text)
        case_folded = self.case_fold(normalized)
        tokens = self.tokenize(case_folded)
        no_stopwords = self.remove_stopwords(tokens)
        stemmed = self.stem_tokens(no_stopwords)
        return {
            "raw": text,
            "normalized": normalized,
            "case_folded": case_folded,
            "tokens": tokens,
            "no_stopwords": no_stopwords,
            "stemmed": stemmed,
        }

    def preprocess(self, text: str) -> list[str]:
        """Run full pipeline and return final list of terms."""
        return self.preprocess_with_trace(text)["stemmed"]
