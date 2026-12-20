# Alfa2 Farmbot

Alfa2 Metin2 için yalnızca ekran pikselleri ve Windows klavye/fare (`SendInput`) girdileriyle çalışan, **Metin** ve **Canavar** farm modlarını destekleyen masaüstü otomasyon uygulaması.

> Bu depo yalnızca uygulamanın güncel sürümünü farklı bir Windows cihazda çalıştırmak için gereken çekirdek kaynak kodları, kurulum betiklerini ve eğitilmiş YOLO model ağırlığını (`models/metin_yolo_best.pt`, ~5.2 MB) içerir. Yerel veri setleri, ekran görüntüleri, veritabanı ve sanal ortam depoya dahil edilmez.

---

## 1. Genel Bakış ve Öne Çıkanlar

- **Sadece Görüntü & Girdi Tabanlı:** Oyun belleğine veya ağ trafiğine müdahale etmez; pencere piksellerini okur ve Windows klavye/fare girdileri gönderir. Araziye tıklayarak yürüme yapmaz, hareket için `WASD` kullanır.
- **İki Ayrı Farm Modu:** Tek tıkla **Metin Farmı** ve **Canavar Farmı** arasında geçiş yapılır; her iki modun kendi hedef kuralları ayrı saklanır.
- **Hibrit Görüntü Analizi:** Çok katmanlı parlaklık/alev algılama + hazır eğitilmiş **YOLO11n** (`models/metin_yolo_best.pt`) + çift Türkçe OCR (`Windows.Media.Ocr` + `EasyOCR`) birlikte çalışır.
- **Otomatik Donanım Yönetimi:** Başlangıçta boş VRAM ölçülür; uygun NVIDIA GPU varsa CUDA hızlandırması, yetersiz VRAM veya GPU yokluğunda otomatik CPU geri dönüşü yapılır.
- **Tek Ekran Dostu Arayüz:** Kontrol paneli `WDA_EXCLUDEFROMCAPTURE` ile ekran yakalamadan gizlenir; çalışma sırasında kompakt şeride küçülerek odağı oyun penceresine bırakır.
- **Taşınabilir Göreli Model Yolu:** `models/metin_yolo_best.pt` göreli yolu hangi klasörden veya cihazdan çalıştırılırsa çalıştırılsın otomatik olarak proje köküne göre çözümlenir.

---

## 2. Sistem Gereksinimleri ve Bağımlılıklar

### Donanım ve İşletim Sistemi

| Bileşen | Gereksinim / Not |
| :--- | :--- |
| **İşletim Sistemi** | Windows 10 / 11 (64-bit) — `Win32`, `SendInput`, `WDA_EXCLUDEFROMCAPTURE` ve `Windows.Media.Ocr` yalnızca Windows'ta desteklenir. |
| **Python** | **Python 3.12 (64-bit)** önerilir (minimum 3.10). Kurulumda **`Add python.exe to PATH`** ve **`tcl/tk and IDLE`** (`tkinter`) seçenekleri mutlaka işaretli olmalıdır. |
| **Oyun Penceresi** | Boyut, konum, monitör ve DPI çalışma sırasında ölçülür. İlk karede otomatik ölçüm yapılır. Farklı oyun içi HUD ölçeklerini **Kalibrasyon** sekmesinden ayarlayın. |
| **GPU (Opsiyonel)** | NVIDIA için CUDA, desteklenen AMD/Intel/NVIDIA aygıtları için DirectML, GPU hızlandırması kullanılamadığında PyTorch CPU. Seçim, model çıkarımıyla doğrulanır. |
| **Windows OCR (Opsiyonel)** | Hızlı hedef/isim okuması için Windows ayarlarından **Türkçe dil paketi (OCR)** yüklü olması önerilir; yoksa Windows profilindeki OCR dilleri kullanılır. |
| **Disk / İnternet** | Paket kurulumu için internet bağlantısı gerekir. İkincil EasyOCR doğrulaması, önceden edinilmiş `craft_mlt_25k.pth` ve `latin_g2.pth` ağırlıklarını `data/ocr_models/` veya eski EasyOCR önbelleğinden okur. |

### Python Paketleri

| Paket | Sürüm / Kısıt | Görevi |
| :--- | :--- | :--- |
| `torch` / `torchvision` | Donanıma göre (`cu128`, `cu124` veya `cpu`) | YOLO ve EasyOCR çıkarım motoru |
| `numpy` | `>=1.26.4,<2.0.0` | Görüntü matris işlemleri (`cv2` ve PyTorch uyumu için `<2`) |
| `opencv-python` | `>=4.10.0` | HSV parlaklık analizi, şablon/hareket takibi, HUD kesitleri |
| `pillow` | `>=10.0.0` | GUI canlı önizleme, overlay metin/şekil çizimi |
| `mss` | `>=9.0.0` | Hızlı ekran yakalama (`mss` modu) |
| `psutil` | `>=6.0.0` | Süreç/sistem durumu izleme |
| `easyocr` | `>=1.7.1` | Yedek/ikincil Türkçe OCR motoru |
| `ultralytics` | `>=8.3.0` | `models/metin_yolo_best.pt` YOLO11n nesne tespiti |

---

## 3. Kurulum (Farklı Bir Cihazda)

### 3.1. Python Kurulumu

1. [Python 3.12 (Windows 64-bit)](https://www.python.org/downloads/windows/) yükleyicisini indirin.
2. İlk ekranda **`Add python.exe to PATH`** kutusunu işaretleyin.
3. **`Customize installation`** içinde **`tcl/tk and IDLE`** (`tkinter`) ve **`py launcher`** seçeneklerinin açık olduğundan emin olun.

### 3.2. Depoyu İndirme

```powershell
git clone https://github.com/denemehesap7816/Farmbot.git
cd Farmbot
```

*(Git yüklü değilse GitHub sayfasından **Code → Download ZIP** ile indirip bir klasöre çıkarabilirsiniz.)*

### 3.3. Otomatik Kurulum (Önerilen)

PowerShell'de proje klasörünün içinden çalıştırın:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_deps.ps1
```

Kurulum betiği sırasıyla:
1. Uygun Python sürümünü ve `tkinter` desteğini doğrular.
2. Proje içinde izole `.venv` sanal ortamını oluşturur ve `pip`'i günceller.
3. NVIDIA sürücüsünün bildirdiği CUDA desteğine göre `cu128` veya `cu124` paketini ve ardından CUDA çalışma testini dener. Diğer aygıtlarda veya otomatik CUDA kurulumu başarısız olursa CPU PyTorch kullanır.
4. `requirements.txt` paketlerini kurar. Otomatik modda ONNX ve DirectML sağlayıcısını da dener.
5. `data\config.json` henüz yoksa varsayılan ayarlarla oluşturur (`capture_mode: "mss"`, `yolo_model_path: "models/metin_yolo_best.pt"`). Mevcut `data\config.json` dosyasını **asla ezmez**.
6. Paket, aygıt, sürücü ve model çıkarımı sonuçlarını `--hardware-check` ile gösterir.

#### Kurulum Parametreleri

| Senaryo | Komut |
| :--- | :--- |
| **Yalnızca CPU (GPU yok)** | `powershell -ExecutionPolicy Bypass -File .\scripts\setup_deps.ps1 -Mode cpu` |
| **AMD/Intel/NVIDIA DirectML** | `powershell -ExecutionPolicy Bypass -File .\scripts\setup_deps.ps1 -Mode directml` |
| **Eski NVIDIA sürücüsü (CUDA 12.4)** | `powershell -ExecutionPolicy Bypass -File .\scripts\setup_deps.ps1 -Mode cuda -CudaIndex https://download.pytorch.org/whl/cu124` |
| **Farklı Python yolu belirtme** | `powershell -ExecutionPolicy Bypass -File .\scripts\setup_deps.ps1 -PythonExe "C:\Python312\python.exe"` |

### 3.4. Manuel Kurulum (Alternatif)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# NVIDIA GPU (CUDA 12.8) — CPU için son kısmı /cpu, eski sürücü için /cu124 yapın:
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Manuel kurulumdan sonra uygulamayı açıp **Savaş & Arama → YOLO Model Yolu** alanından `models/metin_yolo_best.pt` dosyasını seçip kaydedin.

---

## 4. Çalıştırma, Kısayollar ve Komut Satırı

### Oyun Penceresi Hazırlığı

1. `Alfa2` oyun penceresini açık ve görünür tutun. İlk ölçümde Kalibrasyon sekmesinde can, hedef adı ve mini harita bölgelerini kontrol edin.
2. **Yetki Eşliği (Önemli):** Oyun istemcisi **Yönetici olarak** çalışıyorsa, Windows UAC kısıtı nedeniyle `Farmbot.cmd`'yi de **Yönetici olarak çalıştırın**; aksi hâlde tıklama ve tuş gönderimi oyuna iletilmez.
3. İlk denemeyi her zaman **Test Modu** (`dry_run`) ile yapıp hedef kutularını ve OCR okumalarını doğrulayın.

### Başlatma

Çift tıklayarak veya terminalden:

```powershell
.\Farmbot.cmd
```

veya PowerShell sarmalayıcısıyla:

```powershell
.\scripts\run_farmbot.ps1
```

> `Farmbot.cmd` otomatik olarak sırasıyla `.runtime\python\python.exe` (varsa), `.venv\Scripts\python.exe` (standart kurulum) ve sistem `python` ortamını seçer.

### Global Kısayollar

| Kısayol | İşlev |
| :--- | :--- |
| **`F7`** | Canlı botu **Başlat / Durdur** |
| **`F8`** | **Duraklat / Devam** |
| **`F9`** | **Acil Durdur** (tüm basılı tuşları anında bırakır) |

### Komut Satırı Seçenekleri

```powershell
.\Farmbot.cmd --test-mode                                        # Salt-okunur Test Modunda açar
.\Farmbot.cmd --calibrate                                        # Doğrudan Kalibrasyon sekmesini açar
.\Farmbot.cmd --probe-once --live-frames 1 --snapshot-out out.png # Tek kare analiz + JSON özet + overlay PNG
.\Farmbot.cmd --data-dir C:\Yol\Veri                             # Özel config/DB/kayıt dizini kullanır
.\Farmbot.cmd --allow-multiple                                   # Tek-örnek kilidini atlar
```

---

## 5. Uygulama İçi Özellikler

Arayüz 6 ana sekmeden oluşur:

### 1. Kontrol & Test Modu
- **Farm Modu Seçici:** Üst çubuktan **Metin Farmı** veya **Canavar Farmı** seçilebilir.
- **Kontrol Düğmeleri:** `Test Modu Başlat` (hiçbir saldırı/tıklama yapmadan algılamaları gösterir), `Başlat / Durdur (F7)`, `Duraklat / Devam (F8)`, `Acil Durdur (F9)`, `Anlık PNG Kaydet`.
- **Otomatik Pelerin Hızlı Anahtarı:** Üst panelden tek tıkla açıp kapatılabilir.
- **Canlı Önizleme & Kompakt Mod:** Tespit kutuları, hedef durumu ve performans değerleri canlı çizilir. Çalışırken panel kompakt şeride küçülür (`Genişlet` ile geri açılır).
- **Güvenlik / Olay Günlüğü:** Tespit, duraklatma ve hata kayıtlarını gösterir (`Temizle` düğmesiyle sıfırlanır).

### 2. Hedef Kuralları
- **Ayrı Kural Listeleri:** Seçili farm moduna göre `target_rules` (Metin) veya `monster_rules` (Canavar) düzenlenir.
- **Kural Alanları:** Ad/kalıp, minimum seviye, maksimum seviye, öncelik ve aktiflik (`Ekle`, `Güncelle`, `Sil`, `Aç/Kapat`, `Yukarı`, `Aşağı`).
- **Etiketsiz Parlamaya İzin Ver:** İsim etiketi okunamasa da parlaklık profiline uyan Metin adaylarının değerlendirilmesini sağlar.
- **Hedef Davranışı:**
  - **Metin Farmı:** Bir Metin kesilirken hedef bırakılmaz; başka bir Metin'e atlama yapılmaz.
  - **Canavar Farmı:** Her zaman en yakındaki canavara öncelik verilir ve uzaktan görülen canavar/Metin yönüne doğru ilerlenir.

### 3. Savaş & Arama
- **İksirler:** HP iksiri (aktif, tuş, % eşik), yedek HP iksir tuşu, SP iksiri (aktif, tuş, % eşik).
- **Beceriler & Bufflar:** Beceri tuşları/saniye aralığı, süreli buff tuşları/aralığı ve binekli kullanımda **`İn → Skill → Bin`** seçeneği (`ctrl+h` varsayılan binek tuşu).
- **Otomatik Pelerin:** Aktif anahtarı, pelerin tuşu ve saniye cinsinden otomatik basma aralığı.
- **Eşya Toplama:** Toplama tuşu (`z`), kesim sonrası toplama gecikmesi ve isteğe bağlı periyodik toplama süresi.
- **Saldırı ve Binek Ayarları:** Saldırı modu (`click_only`, `click_then_space_hold`, `click_then_space_tap`), hedef bırakma modu (`esc`, `next_target`) ve `Binek üzerinde` seçeneği.
- **Hareket & Arama:**
  - `WASD` sürekli yürüyüş.
  - Kamera döndürme modu: tuşlar (`keys`: varsayılan `q`/`e`) veya sağ tık sürükleme (`right_drag`).
  - İsim etiketi basılı tutma tuşu.
  - **`Takılma Algılama Süresi (sn)`** (varsayılan **`1.5 sn`**): Koordinat/görsel hareket durduğunda hızlıca geri çekilme (`s`), yan adım (`a`/`d`), dönüşümlü ters yöne geniş kamera dönüşü ve ileri kaçış (`w`) uygulanır; kurtarma yönüne uyumlu kamera taraması ve temizleme penceresi ile aynı engele hemen geri koşulmaz.
- **Güvenlik & Kısayollar:** Acil durdurma/duraklatma tuşları, kritik HP duraklatma %, fare müdahale eşiği (0 = kapalı), ekran donma süresi, maks. ardışık hedef kaybı, sesli uyarı (bip), GM mesajında duraklatma, fısıltıda duraklatma ve CAPTCHA/anti-bot koruması.
- **Yakalama & Model:** Yakalama modu (`mss` / `printwindow`), veri seti hasadı aç/kapat, en düşük hedef güveni (0–1) ve **`YOLO Model Yolu`** seçici (`models/metin_yolo_best.pt`).

### 4. Devriye Rotaları
- **Rota Desenleri:** `saved` (kayıtlı rota), `free_roam`, `auto_cycle`, `zigzag`, `sector_sweep`, `spiral`, `diamond`, `random_roam` ve yarıçap ayarı (`Önizleme Üret` / `Deseni Kaydet`).
- **Dönüş Modu:** **Gidiş-Dönüş (`ping_pong`)** veya **Döngü (`loop`)**.
- **İki Kolay Rota Oluşturma Yöntemi:**
  - **`WASD ile Rota Kaydet`:** Karakteri oyun içinde gezdirirken belirlenen adım aralığında koordinatlar otomatik toplanır.
  - **Rota Haritası:** Sağdaki tuvalde **sol tık** ile nokta eklenir, **sağ tık** ile son nokta geri alınır.
- **Rota Üzerinde Hedef & Kurtarma:** Kayıtlı rotalar SQLite'ta saklanır. Koordinatlar arasında giderken görülen hedefler kesilir, ardından rotaya geri girilir; takılma durumunda engel kurtarma uygulanıp rotaya devam edilir.

### 5. Kalibrasyon
- Kamera açısı/zoom kontrol listesi.
- `Anlık Kareyi Yükle` veya `PNG Dosyası Yükle` ile görüntü üzerinde ROI seçip sürükleyerek düzenleme (`ROI Override Kaydet`).

### 6. Oturum Geçmişi
- SQLite tabanlı oturum listesi (mod, harita, kırılan hedef, saatlik oran, kayıp, sıkışma, güvenlik duraklatmaları, notlar).
- **`Örnek incele`:** Hasat edilen kareleri tek pencerede hızlı klavye kısayollarıyla onaylama (`Enter`: onayla ve ilerle, `Ctrl+N`: negatif, `PgUp`/`PgDn`: gezinme).
- **`Veri seti sürümü çıkar`:** Yalnızca insan tarafından onaylanan örneklerden eğitim veri seti dışa aktarma.

---

## 6. Repo Yapısı ve Yerel Veri Politikası

```text
Farmbot/
├── Farmbot.cmd                 # Otomatik ortam algılayıcılı Windows başlatıcı
├── requirements.txt            # Çalışma zamanı Python bağımlılıkları
├── README.md                   # Kurulum ve kullanım rehberi
├── .gitignore
├── models/
│   └── metin_yolo_best.pt      # Eğitilmiş aktif YOLO11n ağırlığı (~5.2 MB)
├── scripts/
│   ├── setup_deps.ps1          # Otomatik venv + CUDA/CPU PyTorch + paket kurulumu
│   └── run_farmbot.ps1         # PowerShell başlatıcı
└── src/
    └── farmbot/                # Uygulama kaynak kodları (GUI, FSM, OCR, YOLO, navigasyon, güvenlik)
```

Aşağıdaki klasörler kullanıcıya özeldir, `.gitignore` ile dışlanır ve yerel cihazda oluşturulur:
- `data/` — `config.json`, `farmbot.db` (rotalar, oturumlar, incelemeler), hasat edilen kareler, loglar ve önbellek (`data\.cache\`).
- `.venv/` — Yerel Python sanal ortamı.

---

## 7. Sorun Giderme

- **Siyah ekran veya yakalama hatası:** Oyun penceresi simge durumunda olmamalı. **Savaş & Arama → Yakalama Modu** ayarını `mss` ↔ `printwindow` arasında değiştirip **Test Modu** ile deneyin.
- **Tıklama veya tuşlar oyuna gitmiyor:** Oyun Yönetici yetkisiyle çalışıyorsa `Farmbot.cmd`'yi de **Yönetici olarak** başlatın.
- **GPU backend başarısız:** `--hardware-check` her aday için sağlayıcı veya model hatasını gösterir. DirectML için güncel üretici sürücüsü ve `-Mode directml` ile kurulmuş çalışma ortamı gerekir. CUDA kurulumu için sürücüye uygun `-CudaIndex` kullanın.
- **`tkinter modulu bulunamadi`:** Python 3.12 kurulumunu değiştirerek **`tcl/tk and IDLE`** bileşenini yükleyin.
- **OCR Türkçe karakterleri eksik okuyor:** Windows **Ayarlar → Saat ve Dil → Dil ve Bölge** altından Türkçe OCR paketini kurun. **Donanım → Uyumluluk Testi** seçilen OCR dilini gösterir.
- **Çift uygulama uyarısı:** Varsayılan olarak tek örnek kilidi etkindir; gerekirse `--allow-multiple` parametresiyle açılabilir.

## Donanım tanısı ve veri taşıma

```powershell
.\Farmbot.cmd --hardware-check
.\Farmbot.cmd --export-learning .\Farmbot-Aktarim
.\Farmbot.cmd --data-dir .\Farmbot-Aktarim --hardware-check
```

**Donanım** sekmesinde çıkarım altyapısını ve performans profilini izleyebilirsiniz. Profil
değişikliği sonraki başlatmada uygulanır. **Uyumluluk Testi** model çıkarımını sentetik
girişle ölçer. **Yeniden Kalibre Et** geçerli istemci karesini açar ve HUD kutularını
doğrulamanıza olanak verir.

Aktarım komutunu oturum ve veri inceleme pencereleri kapalıyken çalıştırın. Oluşan klasörü
yeni bilgisayara kopyalayıp `--data-dir` ile açın. Paket; YOLO ve yerel OCR ağırlıklarını,
onaylı eğitim sürümlerini, ham örnekleri, rotaları ve SQLite oturum geçmişini içerir.
Bu bilgisayara ait profil ve kalibrasyon `machine.json` dosyasında kalır.

İsteğe bağlı `--train-dataset KLASÖR --epochs 20` komutu, onaylı bir veri seti sürümünü
mevcut makinenin kaynaklarıyla eğitir. Sonuçlar `data/training_runs/` altında ayrı bir
çalıştırmaya yazılır. Profillerin ayrıntıları, önceki davranış ve doğrulama kapsamı için
[teknik rapora](docs/Donanim-Uyumlulugu.md) bakın.
