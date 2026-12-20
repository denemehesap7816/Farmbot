# FarmBot donanım uyumluluğu

İnceleme, `main` dalındaki `aab3511` sürümünü temel alır. Yakalama, analiz, takip ve
durum makinesi ayrı çalışmaya devam eder. Mevcut Metin ve Canavar kuralları, WASD
hareketi, sol tık hedefleme ve durdurma kontrolleri aynı giriş akışlarını kullanır.

## Kaynak kodu denetimi

| Alan | Önce | Şimdi |
| --- | --- | --- |
| Çözünürlük ve piksel koordinatları | `main.py` 1920×1032 boyutunu öneriyordu. `calibration.py` bu çözünürlükte ölçülmüş sabit piksel ofsetleri, HUD maskeleri ve kenar boşlukları kullanıyordu. | Çapalar güncel fiziksel istemci alanına yerleştirilir. Ofsetler ve kenar boşlukları referans boyuttan ölçeklenir. Orijinal ölçüde önceki kutular korunur. HUD ölçeğini farklı uygulayan istemcilerde ROI düzenleyicisi kullanılabilir. |
| Windows DPI | Win32 kodu zaten Per-Monitor V2 ve eski API yedekleri deniyordu. Hedef pencerenin DPI değeri okunuyor ve HUD ölçümü referansta kalıyordu. | DPI farkındalığı başlangıçta, Tk ve yakalama oluşturulmadan uygulanır. İstemci ve monitör DPI değerleri ölçülür. Fiziksel piksel koordinatlarına ikinci bir DPI çarpanı uygulanmaz. |
| Pencere ve monitör | Pencere başlığı varsayılanı `Alfa2`. `ClientToScreen`, `GetClientRect`, MSS dikdörtgeni ve sanal masaüstü zaten kullanılıyordu. Sabit monitör kimliği bulunmadı. | Geometriye çalışırken bulunan monitör ve DPI eklenir. Yakalama sırasında odak, boyut, pozisyon veya monitör değişirse kare atılır. HUD önbelleği ve takip değişen geometriyi dikkate alır. Yeni istemci düzenine geçişte önceki hedef, kara liste ve yaklaşma noktaları temizlenir. Sanal masaüstündeki negatif konumlar korunur, monitörler arası boşluğa tıklama reddedilir. |
| GPU modeli ve kimliği | Kaynakta RTX 5060 modeline veya PCI kimliğine bağlanan koşul bulunmadı. CUDA denetimi varsayılan aygıta, yedek VRAM sorgusu `nvidia-smi` ilk satırına dayanıyordu. | CUDA aygıtları çalışma anında sayılır ve kullanılabilir bellekleri ölçülür. DirectML için DXGI sıra numaraları ve Windows ekran kartı envanteri kullanılır. Sürücü sürümleri, aygıt durumu ve gerçekten kullanılan backend tanıya girer. |
| CUDA sürümü ve çalışma ortamı | `nvidia-smi` herhangi bir NVIDIA aygıtı görürse kurulum `cu128` yüklemeyi deniyordu. `torch.cuda.is_available()` gerçek model çalıştırılmadan yeterli görülüyordu. | Kurulum, sürücünün bildirdiği destekle CUDA paketini seçer ve CUDA tensörü çalıştırır. Runtime gerçek YOLO çıkarımını dener. Başarısız aygıtı atlayıp sonraki CUDA, DirectML, PyTorch CPU veya OCR/OpenCV yolunu kullanır. |
| FPS ve CPU/RAM/VRAM | Yakalama 15 FPS. İş parçacığı ve YOLO giriş boyutu kütüphane varsayılanı. CUDA 400/1200 MB VRAM eşiklerine bağlıydı. Sabit RAM/işlemci modeli alt sınırı bulunmadı. | Ölçülen çıkarım süresi, mantıksal CPU, kullanılabilir RAM ve CUDA VRAM bilgisi otomatik profili seçer. Tek karelik yakalama ve analiz kuyrukları korunur. Profil, iş parçacıklarını ve saklanan eğitim karelerini sınırlar. Otomatik mod analiz süresi uzadığında yakalama temposunu ayarlar. |
| OCR ve eğitim | Koordinatlar 0,35 sn, sohbet 1 sn. Normal OCR işi için 1,5 sn, ilk iş için 6 sn. İncelenmiş veri seti dışa aktarımı vardı. Uygulamadan eğitim çalıştırma girişi yoktu. | Koordinat ve sohbet okuma aralıkları profile bağlıdır. Hedef adı, uyarı ve güvenlik kontrolleri kendi akışlarında kalır. Hızlı Windows OCR dili tanıda okunur. İkincil EasyOCR CPU üzerinde yerel ağırlıkları kullanır. Açıkça başlatılan eğitimde batch, aygıt, giriş boyutu ve worker sayısı kaynak planından alınır. |
| Klavye | W/A/S/D ve diğer sanal tuşlar Win32 ile tarama koduna çevriliyordu. Sistem, çağıran iş parçacığının klavye düzenini kullanıyordu. | Aktif oyunun iş parçacığı klavye düzeni sorgulanır. Basma anındaki tarama kodu bırakma için tutulur. Oyunun kendi kontrol atamaları W/A/S/D olmalıdır. |
| Yollar ve Windows kullanıcı adı | Overlay yazı tipleri `C:\Windows\Fonts` altına sabitlenmişti. Model seçici mutlak yol yazıyordu. Bazı dışa aktarımlar mutlak `data.yaml` kökü içeriyordu. Kod içinde sabit Windows kullanıcı adı bulunmadı. | Sistem yazı tipi dizini ortamdan okunur. Model seçici proje/veri dizinine göre yol saklar veya ağırlığı `data/models` altına alır. Eski mutlak model yolu dosya adıyla kurtarılabilir. Dışa aktarılan YAML veri seti klasörüne göre çözülür. |
| Zaman aşımı ve güvenlik | Canlı kare yaşı 0,50 sn, yakalama kaybı 6 sn, ilk analiz bekleme 8/20 sn, donma 15 sn. Basma ve fare yerleşim süreleri ayrıydı. | Güvenlik zaman sınırları korunur. Kare yaşı yakalamanın başından ölçülür. Yavaş donanımda yeni kare alınabilmesi için tempo ve işleme boyutları düşer. Yetersiz hızda mevcut güvenlik duraklaması çalışır. |

## Backend ve profiller

**Hardware Compatibility Manager** seçilen YOLO ağırlığını dört kez çalıştırır. İlk
geçiş ısınmadır, sonraki üç geçişin medyanı raporlanır. Tanı komutu ve arayüzdeki test
diğer bulunan backend’leri de aynı giriş boyutuyla ayrı çalıştırır. Normal oturum
ilk başarılı adayı kullanır ve sonraki adayları gerekirse dener.

- **NVIDIA CUDA.** PyTorch ile cihaz indeksine açıkça yönlendirilir. YOLO kutuları
  Ultralytics tarafından kaynak görüntüye geri taşınır.
- **DirectML.** DirectX 12 uyumlu AMD, Intel ve NVIDIA sürücüleri için ONNX Runtime
  DirectML sağlayıcısı kullanılır. Model geçici klasörde opset 17 olarak üretilir.
  Oturum izinde en az bir DirectML düğümünün yürütülmesi doğrulanır. Bazı işlemlerin
  ONNX Runtime CPU sağlayıcısında kalması mümkündür. DXGI sırası görüntü monitörü
  sırasından bağımsızdır.
- **PyTorch CPU ve OpenCV.** PyTorch CPU aynı YOLO ağırlığını yürütür. YOLO kapalıysa
  veya bütün çıkarım yolları başarısızsa OpenCV renk/parlaklık ve mevcut OCR akışı sürer.
  DirectML üzerindeki boş/toplam VRAM için ölçüm yoksa arayüz VRAM değeri göstermez.

| Profil | Yakalama hedefi | YOLO girişi | Hibrit algılama piksel bütçesi | CPU thread tavanı | Kare geçmişi | Koordinat / sohbet OCR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Düşük | 6 FPS | 320 | 1,4 MP | 2 | 1 | 0,65 / 1,60 sn |
| Dengeli | 10 FPS | 480 | 2,1 MP | 4 | 2 | 0,45 / 1,25 sn |
| Yüksek | 15 FPS | 640 | 4 MP | 6 | 3 | 0,35 / 1,00 sn |
| Otomatik | Ölçülen profile göre | 320 / 480 / 640 | Profile göre | CPU erişim maskesiyle sınırlı | RAM bütçesiyle sınırlı | Profile göre |

FPS değerleri tavan ve hedef değerleridir. Canlı analiz gecikmesi yakalama temposuna
yansır. GPU belleği kullanımını sürücü ve model belirler. Profil, giriş boyutu,
batch ve ağırlık seçimiyle kaynak ihtiyacını etkiler. Düşük profilde istenirse
`config.json` içinde `lightweight_model_path` ile aynı sınıflara sahip yerel bir
YOLO ağırlığı seçilebilir. Varsayılan, mevcut eğitimli ağırlıktır.

Hibrit algılama büyük kareyi orantılı küçültür ve kutu ile tıklama noktasını istemci
piksellerine döndürür. HUD asıl kareden okunur. DirectML letterbox dönüşümü
yuvarlanmış gerçek içerik genişliğini, yüksekliğini ve her iki eksenin padding
değerini kullanır. Tıklama, güncel istemci başlangıç noktası eklendikten sonra
sanal masaüstüne eşlenir.

İsteğe bağlı `--train-dataset` eğitimi, onaylı sürümün `manifest.json` dosyasını
kullanır. CUDA varsa ve model testini geçtiyse CUDA, diğer durumlarda PyTorch CPU
ile eğitim yapılır. DirectML burada çıkarım altyapısıdır. Eğitim çıktıları
`training_runs` altında saklanır. Aktif ağırlık seçimi Savaş & Arama sekmesinde yapılır.

## Yerel ayar ve aktarım

- `data/machine.json` performans profilini, son istemci ölçümünü ve yeni kalibrasyon
  düzenlemelerini saklar. Eski `config.json` ROI düzenlemeleri yerel düzenleme
  yapılana kadar okunur.
- `--export-learning HEDEF` çevrimdışı çalıştırıldığında SQLite yedeğini, örnekleri,
  incelemeleri, veri seti sürümlerini, yapılandırılmış YOLO modellerini ve mevcut OCR
  ağırlıklarını kopyalar. Kopyalanan model yolları yeni veri dizinine görelidir.
  Önceki FarmBot sürümüyle üretilmiş veri seti YAML dosyalarının kökü taşınabilir yapılır.
- Yeni bilgisayarda `Farmbot.cmd --data-dir HEDEF` ile taşıdığınız verileri açın.
  Donanım testi yeni makinede yeniden çalışır. `machine.json` bu komutla
  dışa aktarılan paketin dışında kalır.

## Doğrulama

```powershell
.\Farmbot.cmd --hardware-check
$env:PYTHONPATH = 'src'
$env:FARMBOT_TEST_MODEL = '1'
$env:FARMBOT_TEST_ONNX = '1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

| Senaryo | Kanıt |
| --- | --- |
| Linux CPU, paketli Metin YOLO ağırlığı | Gerçek PyTorch CPU çıkarımı ve CLI donanım ölçümü geçti. 480 piksel girişte örnek ölçüm yaklaşık 53 ms medyan verdi. |
| Eğitim komutu | Sentetik, etiketli örneklerle CPU üzerinde bir epoch tamamlandı ve ayrı `best.pt` / `last.pt` dosyaları üretildi. Bu örneklerle oyun hedefi doğruluğu ölçülmedi. |
| ONNX dönüşümü, kutu çıktısı, letterbox | Aynı ağırlığın ONNX aktarımı ve ONNX Runtime CPU çalıştırması ile doğrulanır. Negatif ekran koordinatları, portre, 4:3, 16:9, ultrawide ve tek piksel padding senaryoları sentetik testlerle doğrulanır. |
| CUDA çalışma hatası ve DirectML başarısızlığı | Taklit edilmiş sağlayıcılarda CPU’ya düşme, adayın tekrar tekrar başlatılmaması ve asıl test modunda girişin engellenmesi kontrol edildi. |
| Başka dizine veri taşıma | Fixture modeli, yakalanmış örnek, eski veri seti YAML kökü ve SQLite rota bilgisi yeni bir dizine taşındı. |
| Windows CPU | GitHub Actions iş akışı Windows ve Linux CPU testlerine hazır. Bu çalışma sırasında uzak Windows iş akışı çalıştırılmadı. |
| RTX 5060, diğer NVIDIA, AMD ve Intel GPU’lar | Bu fiziksel aygıtlarda test yapılmadı. CUDA veya DirectML sonucu ancak donanım denetimi çalıştırıldığı makine için geçerlidir. |
| Gerçek oyun ve çoklu monitör | PrintWindow/MSS yakalama, Türkçe Windows OCR, canlı WASD/sol tık, %100–%200 karışık DPI ve monitör geçişleri için fiziksel Windows oturumu gerekiyor. |

Windows kabul testi için hedef makinelerde Donanım sekmesindeki sonucu ve `--hardware-check`
çıktısını kaydedin. Aynı oyunda 1280×720, 1920×1080 ve ultrawide istemciyle Test Modu’nda
hedef kutularını ve HUD alanlarını kontrol edin. Farklı DPI’lı ikinci monitöre taşıma,
simge durumuna alma ve geri açma sırasında eski koordinatlarla tıklama planlanmadığını
doğrulayın. Fiziksel giriş kontrolünü en son gerçek oyun oturumunda yapın.
