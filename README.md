# 🎧 PDF & Εικόνα σε Ελληνικό MP3

Mobile-first εφαρμογή web σε **Streamlit** που μετατρέπει αρχεία **PDF** (κανονικά & σκαναρισμένα), **εικόνες** (`.jpg`, `.jpeg`, `.png`, `.webp`), **φωτογραφίες από κάμερα κινητού**, **Word (`.docx`)**, **`.txt`** και **`.md`** σε καθαρό, φυσικό **ελληνικό MP3** με άμεση αναπαραγωγή και λήψη.

---

## ✨ Δυνατότητες

- **Πολλαπλές πηγές εισόδου**: PDF (με προαιρετικό εύρος σελίδων), πολλαπλές εικόνες σε σειρά, απευθείας κάμερα κινητού (`st.camera_input`), DOCX, TXT, MD.
- **Υβριδικό OCR χαμηλής μνήμης**: αν μια σελίδα PDF έχει ελάχιστο/μηδενικό κείμενο (`< 50` χαρακτήρες), εκτελεί αυτόματα OCR (`Tesseract eng+ell`) **σελίδα-σελίδα** (200–250 DPI) με προεπεξεργασία Pillow (EXIF orientation, grayscale, auto-contrast) και άμεση απελευθέρωση μνήμης.
- **Καθαρισμός ακαδημαϊκού κειμένου**: αφαίρεση αριθμών σελίδων, επαναλαμβανόμενων κεφαλίδων/συμβόλων, σωστή ένωση λέξεων που σπάνε με παύλα, διατήρηση ελληνικών τόνων & παραγράφων.
- **Αυτόματος εντοπισμός γλώσσας & μετάφραση στα ελληνικά**: συνδυασμός ποσοστού ελληνικών Unicode χαρακτήρων και `langdetect`. Αν είναι ήδη ελληνικά, παρακάμπτει τη μετάφραση. Αλλιώς μεταφράζει τμηματικά με retries/backoff (προεπιλογή: δωρεάν Google Translate χωρίς API key, με προαιρετική υποστήριξη **DeepL** ή **Gemini API** μέσω Secrets).
- **Ελληνική σύνθεση φωνής (`edge-tts` + `gTTS` fallback + `ffmpeg`)**: επιλογή φωνής **Αθηνά** ή **Νέστορας**, ταχύτητα `-50%` έως `+50%`, παράλληλη επεξεργασία (`asyncio.Semaphore`), αυτόματο fallback σε `gTTS` και επανακωδικοποίηση/ένωση με `ffmpeg` σε ενιαίο MP3 ή μέρη μέσα σε `.zip`.
- **Συνοδευτικό Google Colab (`colab_mp3_to_drive.ipynb`)**: για πολύ μεγάλα σκαναρισμένα βιβλία, με αυτόματη αποθήκευση στο Google Drive στον φάκελο **`MP3 Αρχεία`**.

---

## 📁 Δομή Project

| Αρχείο | Ρόλος |
| --- | --- |
| `app.py` | Mobile-first Streamlit UI στα ελληνικά (μία στήλη, κάμερα, player, λήψεις) |
| `extractor.py` | Εξαγωγή κειμένου από PDF (με εύρος σελίδων & υβριδικό OCR), DOCX, TXT, MD, εικόνες |
| `ocr_engine.py` | OCR με `pytesseract`, `pdf2image` (σελίδα-σελίδα) & `Pillow` (EXIF, grayscale, auto-contrast) |
| `cleaner.py` | Καθαρισμός ακαδημαϊκού κειμένου & τεμαχισμός (chunking) σε όρια παραγράφου/πρότασης |
| `translator.py` | Αυτόματος εντοπισμός γλώσσας & τμηματική μετάφραση στα ελληνικά (Google / DeepL / Gemini) |
| `tts_engine.py` | Ασύγχρονο ελληνικό TTS (`edge-tts` → fallback `gTTS`) & ένωση MP3 με `ffmpeg` |
| `requirements.txt` | Εξαρτήσεις Python |
| `packages.txt` | Πακέτα συστήματος (`ffmpeg`, `tesseract-ocr`, `tesseract-ocr-ell`, `tesseract-ocr-eng`, `poppler-utils`) |
| `colab_mp3_to_drive.ipynb` | Google Colab notebook για μεγάλα σκαναρισμένα βιβλία → Drive (`MP3 Αρχεία`) |

---

## 🚀 Deploy στο Streamlit Community Cloud (`share.streamlit.io`)

1. Κάντε push το repository στο GitHub.
2. Επισκεφτείτε το [share.streamlit.io](https://share.streamlit.io/) και συνδεθείτε με τον λογαριασμό GitHub.
3. Πατήστε **New app** και επιλέξτε:
   - **Repository**: `drepepaod/pdf-to-mp3`
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. Πατήστε **Deploy!** — το Streamlit Cloud εγκαθιστά αυτόματα τα πακέτα από `packages.txt` και `requirements.txt`.

---

## 🔑 Προαιρετικά Secrets για ακόμα καλύτερη μετάφραση

Η εφαρμογή λειτουργεί **αμέσως χωρίς κανένα API key** (με `deep-translator` / Google Translate).
Αν θέλετε προαιρετικά καλύτερη ακαδημαϊκή μετάφραση με **DeepL** ή **Google Gemini**, προσθέστε τα κλειδιά στο Streamlit Cloud (**App Settings → Secrets**) ή τοπικά στο `.streamlit/secrets.toml` (ποτέ μέσα στον κώδικα):

```toml
# Προαιρετικό: DeepL API (δωρεάν ή Pro key)
DEEPL_API_KEY = "your-deepl-api-key"

# Προαιρετικό: Google Gemini API
GEMINI_API_KEY = "your-gemini-api-key"
GEMINI_MODEL = "gemini-2.5-flash"
```

Μόλις προστεθούν, οι αντίστοιχες μηχανές εμφανίζονται αυτόματα στις **Προχωρημένες ρυθμίσεις → Μηχανή μετάφρασης**.

---

## 📱 Προσθήκη στην Αρχική Οθόνη κινητού

### Android (Google Chrome)
1. Ανοίξτε το URL της εφαρμογής σας στο `share.streamlit.io` από τον **Chrome**.
2. Πατήστε το μενού **⋮** (πάνω δεξιά).
3. Επιλέξτε **Προσθήκη στην αρχική οθόνη** (*Add to Home screen*) → **Προσθήκη**.

### iPhone / iPad (Safari)
1. Ανοίξτε το URL της εφαρμογής σας στον **Safari**.
2. Πατήστε το εικονίδιο **Κοινή χρήση** (τετράγωνο με βέλος προς τα πάνω, κάτω στο κέντρο).
3. Επιλέξτε **Προσθήκη στην Οθόνη Αφετηρίας** (*Add to Home Screen*) → **Προσθήκη**.

---

## 💻 Τοπική Εκτέλεση & Δοκιμές

```bash
# Ubuntu / Debian system packages
sudo apt-get install -y ffmpeg tesseract-ocr tesseract-ocr-ell tesseract-ocr-eng poppler-utils

# Python setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Εκκίνηση εφαρμογής
streamlit run app.py

# Εκτέλεση αυτοματοποιημένων δοκιμών
pip install pytest
pytest -v
```