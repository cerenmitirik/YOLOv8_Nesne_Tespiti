import sys
import os
# DLL hatasını önlemek için GPU'yu (ekran kartını) tamamen devre dışı bırakıyoruz.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import cv2
from PyQt5.QtWidgets import (QApplication, QMainWindow, QPushButton, QLabel, 
                             QFileDialog, QVBoxLayout, QHBoxLayout, QWidget, QListWidget, QMessageBox)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
from ultralytics import YOLO 

class YOLO_App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model_path = r'C:\Users\ceren\OneDrive\Masaüstü\YOLOv8_Project\models\best.pt'
        # Ultralytics kütüphanesi üzerinden eğitilmiş ağırlıkları belleğe al.
        if os.path.exists(self.model_path):
            try:
                # Modeli yüklüyoruz ve CPU üzerinde çalışmaya zorluyoruz (DLL hatası çözümü)
                self.model = YOLO(self.model_path)
                self.model.to('cpu') 
            except Exception as e:
                self.model = None
                print(f"Model yükleme hatası: {e}")
        else:
            self.model = None
            print(f"Hata: {self.model_path} bulunamadı!")

        self.initUI()
        # Aşağıdaki fonksiyonu çağır, panelleri çizer.
        self.image_path = None # Resim seçme alanı boş.
        self.processed_image = None # Modelin analiz ettiği test image boş.

    def initUI(self):
        # PyQt5 Arayüz Uygulaması başlığı ve düzeni
        self.setWindowTitle("YOLOv8 Kupa ve Bardak Nesne Tespiti")
        self.setGeometry(100, 100, 1100, 750)
        
        # Paneller ( Original ve Tagged Panelleri)
        # Etiketlenmiş görselleri yan yana koy.(lbl_original , lbl_tagged)
        self.lbl_original = QLabel("Original Image Paneli")
        self.lbl_original.setAlignment(Qt.AlignCenter)
        self.lbl_original.setFixedSize(500, 500)
        self.lbl_original.setStyleSheet("border: 2px solid #555; background-color: #fff;")

        self.lbl_tagged = QLabel("Tagged Image Paneli")
        self.lbl_tagged.setAlignment(Qt.AlignCenter)
        self.lbl_tagged.setFixedSize(500, 500)
        self.lbl_tagged.setStyleSheet("border: 2px solid #555; background-color: #fff;")

        # Liste Paneli ( Tespit edilen nesnelerin sayısı ve sınıfları)
        self.list_results = QListWidget()
        self.list_results.setStyleSheet("font-weight: bold; color: darkblue;")
        
        # Butonlar ( Select, Test, Save Butonları)
        self.btn_select = QPushButton("Select Image")
        self.btn_select.setMinimumHeight(40)
        self.btn_select.clicked.connect(self.select_image)
        
        self.btn_test = QPushButton("Test Image (Analiz Et)")
        self.btn_test.setMinimumHeight(40)
        self.btn_test.setStyleSheet("background-color: #4CAF50; color: white;")
        self.btn_test.clicked.connect(self.test_image)
        
        self.btn_save = QPushButton("Save Image")
        self.btn_save.setMinimumHeight(40)
        self.btn_save.clicked.connect(self.save_image)

        # Düzen (Layout)
        h_layout = QHBoxLayout()
        h_layout.addWidget(self.lbl_original)
        h_layout.addWidget(self.lbl_tagged)

        v_layout = QVBoxLayout()
        v_layout.addLayout(h_layout)
        v_layout.addWidget(QLabel("<b>Tespit Edilen Nesne Listesi:</b>"))
        v_layout.addWidget(self.list_results)
        
        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.btn_select)
        btn_layout.addWidget(self.btn_test)
        btn_layout.addWidget(self.btn_save)
        v_layout.addLayout(btn_layout)

        container = QWidget()
        container.setLayout(v_layout)
        self.setCentralWidget(container)

    def select_image(self):
        #  Görsel yükleme özelliği
        fname, _ = QFileDialog.getOpenFileName(self, 'Resim Seç', '', 'Images (*.jpg *.png *.jpeg)')
        if fname:
            self.image_path = fname
            self.lbl_original.setPixmap(QPixmap(fname).scaled(500, 500, Qt.KeepAspectRatio))
            self.lbl_tagged.setText("Analiz için 'Test Image' butonuna basınız.")
            self.list_results.clear()

    def test_image(self):
        #  Bounding box çizimi ve sonuçların gösterimi
        if not self.image_path or not self.model: 
            QMessageBox.warning(self, "Hata", "Lütfen önce bir resim seçin!")
            return
        
        results = self.model.predict(source=self.image_path, conf=0.25)
        # sel.model.predict: resmi modele gönderir 0.25 yani %25 ve üzeri eminse nesneleri gösterir
        result = results[0]
        self.processed_image = result.plot() # Bounding boxları çizer
        
        # Görüntüyü OpenCV (BGR) -> PyQt (RGB) formatına çevir
        img = cv2.cvtColor(self.processed_image, cv2.COLOR_BGR2RGB)
        h, w, ch = img.shape
        q_img = QImage(img.data, w, h, ch * w, QImage.Format_RGB888)
        self.lbl_tagged.setPixmap(QPixmap.fromImage(q_img).scaled(500, 500, Qt.KeepAspectRatio))

        # Sınıfları ve sayıları listeleme
        self.list_results.clear()
        names = result.names
        counts = {}
        for c in result.boxes.cls:
            # Analiz edilen resmin içindeki verileri döngüye sokar ve hangi sınıftan kaç tane olduğunu hesaplar ve listeye ekler
            label = names[int(c)]
            counts[label] = counts.get(label, 0) + 1
            
        for label, count in counts.items():
            self.list_results.addItem(f"{label}: {count} adet tespit edildi.")
        
        if not counts:
            self.list_results.addItem("Nesne tespit edilemedi.")

    def save_image(self):
        # : Görüntüyü kaydetme işlevi
        if self.processed_image is not None:
            path, _ = QFileDialog.getSaveFileName(self, "Sonucu Kaydet", "tespit_sonucu.jpg", "Images (*.jpg *.png)")
            if path: 
                cv2.imwrite(path, self.processed_image)
                QMessageBox.information(self, "Başarılı", "Resim kaydedildi.")
        else:
            QMessageBox.warning(self, "Hata", "Kaydedilecek analiz edilmiş bir resim yok!")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = YOLO_App()
    ex.show()
    sys.exit(app.exec_())