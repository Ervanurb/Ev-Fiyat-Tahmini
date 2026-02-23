#  California Housing Price Prediction (Machine Learning Pipeline)

Bu proje, makine öğrenmesi pipeline yapısı kullanılarak California bölgesindeki ev fiyatlarını tahmin etmek amacıyla geliştirilmiştir.  
Proje boyunca veri analizi, model eğitimi, model karşılaştırma ve hiperparametre optimizasyonu adımları uygulanmıştır.

---

##  Proje Amacı

Evlerin özelliklerine (gelir, oda sayısı, nüfus vb.) bakarak **ev fiyatını tahmin eden** bir regresyon modeli geliştirmek.

Bu proje aşağıdaki makine öğrenmesi adımlarını içermektedir:

- Veri yükleme ve hazırlama  
- Train/Test split  
- Pipeline kurulumu  
- Model eğitimi  
- Model karşılaştırma  
- Hiperparametre tuning (GridSearchCV)  
- Feature importance analizi  
- Veri görselleştirme  

---

##  Kullanılan Teknolojiler

- Python  
- Pandas  
- NumPy  
- Matplotlib  
- Seaborn  
- Scikit-learn  
- Joblib  

---

##  Dataset

Projede California Housing Dataset kullanılmıştır.

Dataset şu özellikleri içerir:

- MedInc (bölgedeki ortalama gelir)  
- HouseAge (ev yaşı)  
- AveRooms (ortalama oda sayısı)  
- Population (nüfus)  
- AveOccup (ortalama kişi sayısı)  

Hedef değişken:

- **Price (ev fiyatı)**

---

##  Kurulum

Gerekli kütüphaneleri yüklemek için:

pip install pandas numpy matplotlib seaborn scikit-learn joblib

---

##  Projeyi Çalıştırma

### Model eğitimi

python train.py


Model eğitildikten sonra `model.pkl` dosyası oluşturulur.

---

### Model değerlendirme

python evaluate.py

---

### Model karşılaştırma

python compare_models.py

---

### Hiperparametre tuning

python tune_model.py

---

### Veri görselleştirme

python visualize.py

---

##  Kullanılan Modeller

- Linear Regression  
- Random Forest Regressor  

Model performansı **RMSE (Root Mean Squared Error)** metriği ile ölçülmüştür.

---

##  Hiperparametre Tuning

Random Forest modeli için aşağıdaki parametreler optimize edilmiştir:

- n_estimators  
- max_depth  
- min_samples_split  

Bu işlem **GridSearchCV** kullanılarak gerçekleştirilmiştir.

---

##  Feature Importance

Random Forest modeli kullanılarak hangi değişkenlerin ev fiyatını daha çok etkilediği analiz edilmiştir.

---

##  Öğrenilen Konular

Bu proje kapsamında:

- Machine Learning Pipeline yapısı  
- Regression problemleri  
- Model karşılaştırma  
- Hyperparameter tuning  
- Veri görselleştirme  
- Feature importance analizi  

konuları uygulanmıştır.

---

##  Geliştirme Fikirleri

- Streamlit ile arayüz eklemek  
- Daha fazla model denemek (XGBoost vb.)  
- Feature engineering geliştirmek  
- Modeli API haline getirmek
