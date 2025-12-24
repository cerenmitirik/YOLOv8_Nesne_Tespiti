YOLOv8 ile Kupa ve Bardak Nesne Tespiti
Hazırlayan: Ceren Mıtırık

Öğrenci No: 2212721032

Ders: Makine Öğrenmesi Ödevi

Bu çalışma, nesne tespiti dünyasının en güncel modellerinden biri olan YOLOv8 mimarisini kullanarak, günlük hayatta sıkça kullanılan "Kupa" ve "Bardak" nesnelerini birbirinden ayırt edebilen bir derin öğrenme projesidir. Proje; veri toplama, etiketleme, model eğitimi ve kullanıcı dostu bir masaüstü arayüzü (GUI) geliştirme aşamalarını kapsamaktadır.

📸 1. Veri Seti Hazırlığı (Data Preparation)
Özgünlük: Projede kullanılan veri seti tamamen özgün olup, farklı ışık ve açılardan çekilmiş görsellerden oluşturulmuştur.

Kapsam: Toplam 228 adet el ile etiketlenmiş görsel bulunmaktadır.

Sınıflar: Kupa ve Bardak olmak üzere 2 ana sınıf tanımlanmıştır.

Etiketleme: Görüntüler Roboflow platformu üzerinden YOLOv8 formatına uygun şekilde (TXT) etiketlenmiş ve train/val/test şeklinde ayrılmıştır.

🧠 2. Model Eğitimi (YOLOv8 Training)
Eğitim süreci VS Code üzerinde Jupyter Notebook ortamında gerçekleştirilmiştir:

Model: YOLOv8 Nano (yolov8n.pt) seçilmiştir (Hız ve doğruluk dengesi nedeniyle).

Parametreler: 50 Epoch, 640 Image Size.

Metrikler: Eğitim sonunda elde edilen başarı grafikleri (results.png ve confusion_matrix.png) raporlanmış ve modelin kupa ile bardağı yüksek doğrulukla ayırt ettiği gözlemlenmiştir.

Çıktı: En yüksek başarıya sahip best.pt dosyası uygulama motoru olarak kaydedilmiştir.

🖥️ 3. PyQt5 Arayüz Uygulaması (GUI)
Geliştirilen masaüstü uygulaması, son kullanıcının teknik kodlarla uğraşmadan nesne tespiti yapmasını sağlar:

Görsel Yükleme: Select Image butonu ile yerel diskten resim seçilebilir.

Analiz: Test Image butonu, resmi eğitilen modele göndererek nesne tespiti yapar, kutucukları (bounding box) çizer ve sınıfları panele basar.

Sonuç Listeleme: Tespit edilen nesnelerin türü ve sayısı ekranın altındaki listede anlık olarak gösterilir.

Kaydetme: Analiz edilmiş görsel Save Image butonu ile dışa aktarılabilir.

🛠️ 4. Kurulum ve Çalıştırma
Projeyi kendi bilgisayarınızda çalıştırmak için:

Depoyu klonlayın veya indirin.

Gerekli kütüphaneleri yükleyin:

Bash

pip install ultralytics PyQt5 opencv-python
Uygulamayı başlatın:

Bash

python gui_app.py
📂 5. Proje Yapısı
dataset/: Eğitim, doğrulama ve test görselleri ile data.yaml yapılandırma dosyası.

models/best.pt: Eğitim sonucunda elde edilen, en iyi performansı gösteren model ağırlıkları.

gui_app.py: PyQt5 tabanlı kullanıcı arayüzü kodları.

yolo_training.ipynb: Veri setinin eğitilme sürecini içeren Jupyter Notebook.

runs/: Eğitim sırasında otomatik oluşturulan mAP, Loss ve doğruluk grafikleri.