import streamlit as st
import pandas as pd
import joblib
import os

# 1. Sayfa Ayarları
st.set_page_config(page_title="Müşteri Segmentasyonu", page_icon="👥")

# 2. Modelleri Yükleme Fonksiyonu (Klasöründeki isimlerle birebir aynı!)
@st.cache_resource
def load_assets():
    base_path = os.path.dirname(__file__)
    model = joblib.load(os.path.join(base_path, 'kmeans_model.pkl'))
    scaler = joblib.load(os.path.join(base_path, 'scaler.pkl'))
    return model, scaler

try:
    model, scaler = load_assets()
except Exception as e:
    st.error(f"Dosyalar yüklenemedi! Hata: {e}")
    st.stop()

# 3. Arayüz Başlıkları
st.title("👥 Müşteri Segmentasyonu Uygulaması")
st.markdown("Lütfen müşterinin bilgilerini girerek hangi segmentte olduğunu öğrenin.")

# 4. Kullanıcı Giriş Alanları (Notebook'taki 10 Sütun Sırasıyla)
col1, col2 = st.columns(2)

with col1:
    income = st.number_input("Yıllık Gelir ($)", value=50000)
    total_spent = st.number_input("Toplam Harcama ($)", value=500)
    age = st.number_input("Yaş", value=35)
    total_purchases = st.number_input("Toplam Alışveriş Sayısı", value=10)
    children = st.number_input("Çocuk Sayısı", value=1)

with col2:
    total_promos = st.number_input("Kullanılan Kampanya Sayısı", value=2)
    recency = st.number_input("Son Alışverişten Beri Geçen Gün", value=30)
    num_web_visits = st.number_input("Aylık Web Ziyaret Sayısı", value=5)
    num_deals = st.number_input("İndirimli Alışveriş Sayısı", value=2)
    num_web_purchases = st.number_input("Web Alışveriş Sayısı", value=3)

# 5. Tahmin Butonu ve Mantığı
if st.button("Segmenti Tahmin Et", type="primary"):
    # Veriyi DataFrame haline getir (Scaler'ın beklediği sırayla!)
    input_df = pd.DataFrame([[
        income, total_spent, age, total_purchases, children,
        total_promos, recency, num_web_visits, num_deals, num_web_purchases
    ]], columns=['Income', 'Total_Spent', 'Age', 'Total_Purchases', 'Children', 
                 'Total_Promos', 'Recency', 'NumWebVisitsMonth', 'NumDealsPurchases', 'NumWebPurchases'])

    # Önce Ölçeklendir (Scaler) sonra Tahmin Et (Model)
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]

    # 6. Sonuçları Göster (Yeni grafiklerine göre güncelledim!)
    st.divider()
    st.subheader(f"✅ Tahmin Edilen Segment: Cluster {prediction}")

    if prediction == 3:
        st.success("🎯 **Cluster 3 (Sarı): Hibrit Şampiyonlar.** Hem geliri hem harcaması yüksek, mağazayı seven kalabalık aile grubu.")
    elif prediction == 2:
        st.info("🎯 **Cluster 2 (Yeşil): Genç Profesyoneller.** Çocuk sayısı az, mağaza alışverişine odaklı seçici grup.")
    elif prediction == 0:
        st.info("🎯 **Cluster 0 (Mor): Sadık Müşteriler.** Mağazayı aktif kullanan, orta-üst segment aileler.")
    elif prediction == 1:
        st.warning("🎯 **Cluster 1 (Mavi): Pasif/Ekonomik Grup.** Düşük etkileşim ve düşük harcama profili.")