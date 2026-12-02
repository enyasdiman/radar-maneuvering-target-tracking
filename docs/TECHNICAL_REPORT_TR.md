# Manevralı Radar Hedef Takip Filtreleri (EKF, UKF ve 3-Modelli IMM-UKF) — Teknik Rapor

## 1. Giriş ve Radar Hedef İzleme Problemi
Gözetleme ve atış kontrol radarları hedefi doğrusal Kartezyen koordinatlarda değil; **menzil, yanca açısı ve radyal Doppler hızından** oluşan doğrusal olmayan kutupsal ölçüm uzayında ($\mathbf{z}_k = [R_k, \theta_k, \dot{R}_k]^T$) gözlemler. Hedef aynı zamanda düz uçuş (CV), yüksek G'li kaçınma dönüşü (CT) ve teğetsel ivmelenme (CA) modları arasında aniden geçiş yaptığında tek modelli Kalman filtreleri ya yüksek manevra gecikmesi (lag/overshoot) yaşar ya da düz uçuşta gürültüyü aşırı geçirir. Bu projede beş farklı izleme filtresi 120 saniyelik çevik savaş uçağı senaryosu üzerinde **100 koşumlu Monte Carlo** analiziyle karşılaştırılmış ve hem **Python** hem **MATLAB R2025b** ortamında doğrulanmıştır.

---

## 2. Sensör Modeli ve Filtre Mimarileri

### 2.1 Doğrusal Olmayan Radar Ölçüm Modeli ve Analitik Jakobiyen
Durum vektörü $\mathbf{x} = [p_x, p_y, v_x, v_y, a_x, a_y, \omega]^T$ için ölçüm denklemi:
$$\mathbf{h}(\mathbf{x}) = \left[\sqrt{p_x^2+p_y^2},\; \mathrm{atan2}(p_y,p_x),\; \frac{p_x v_x + p_y v_y}{\sqrt{p_x^2+p_y^2}}\right]^T$$
Analitik Jakobiyen matrisi $\mathbf{H}_k = \partial \mathbf{h}/\partial \mathbf{x}$ türetilmiş ve birim testlerde merkezi sonlu farklarla **`1e-9` hassasiyetin altında** doğrulanmıştır.

### 2.2 Karşılaştırılan Beş Takip Filtresi
1. **$\alpha$-$\beta$-$\gamma$ Sabit Kazançlı Filtre:** Lerro & Bar-Shalom yansız (unbiased) kutupsal-Kartezyen dönüşümü üzerinde çalışan ultra düşük gecikmeli (`20.0 µs/tarama`) referans izleyici.
2. **Yansız CMKF (Converted Measurement Kalman Filter):** Kutupsal ölçüm kovaryansını tam ikinci moment düzeltmesiyle Kartezyen uzaya taşıyan doğrusal KF.
3. **EKF (Extended Kalman Filter):** Doğrudan $[R, \theta, \dot{R}]^T$ ölçümlerini birinci mertebe Taylor/Jakobiyen doğrusallaştırmasıyla kaynaştıran CV tabanlı filtre.
4. **UKF (Unscented Kalman Filter):** Van der Merwe ölçekli sigma noktaları ($\alpha=0.25, \beta=2, \kappa=0$) ve açısal ölçümler için **tam dairesel ortalama (circular mean)** kullanarak Jakobiyen hatasını ortadan kaldıran doğrusal olmayan filtre.
5. **3-Modelli IMM-UKF (Interacting Multiple Model):** Markov geçiş matrisi $\boldsymbol{\Pi}$ üzerinden **CV (Düz Uçuş)**, **CA (Sabit İvme)** ve **CT (Bilinmeyen Dönüş Hızlı $\omega$ Koordineli Dönüş)** UKF modellerini etkileşimli karıştırma (mixing), log-olabilirlik güncellemesi ve moment eşlemeli birleştirmeyle çalıştıran uyarlamalı mimari.

---

## 3. 100 Koşumlu Monte Carlo Sonuçları ve ANEES Tutarlılık Analizi

Senaryo parametreleri: Tarama periyodu $\Delta t = 0.5\text{ s}$, $\sigma_R = 15\text{ m}$, $\sigma_\theta = 0.3^\circ$ ($20\text{ km}$ menzilde $\approx 105\text{ m}$ teğetsel konum belirsizliği!), $\sigma_{\dot{R}} = 1.5\text{ m/s}$. Ham sensör konum RMSE değeri: **`110.84 m`**.

| İzleme Filtresi | Genel Konum RMSE [m] | Genel Hız RMSE [m/s] | Manevra Tepe RMSE [m] | Ortalama 4-DOF ANEES | Tarama Başına CPU [µs] |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **$\alpha$-$\beta$-$\gamma$ Filtresi** | 79.32 | 76.76 | 123.23 | — | **20.0 µs** |
| **Yansız CMKF (CV)** | 151.03 | 74.32 | 451.98 | 25.89 *(ıraksak)* | 98.1 µs |
| **EKF (CV)** | 219.45 | 80.49 | 663.88 | 66.23 *(ıraksak)* | 102.7 µs |
| **UKF (Yüksek-$Q$ CT)** | **50.99** | **31.41** | **84.02** | 3.14 *(aşırı kötümser)* | 494.2 µs |
| **3-Modelli IMM-UKF** | **56.91** | **39.32** | **120.08** | **3.94 *(tutarlı!)*** | 1,658.3 µs |

### Kritik Mühendislik Yorumu (Neden IMM-UKF?)
* **Tek Modelli CV Filtrelerin Çöküşü:** `+4.5g` (`30–45 s`) ve `-5.0g` (`70–90 s`) keskin kaçınma dönüşlerinde EKF-CV filtresi `663.9 m` tepe konum hatasına ulaşmakta ve 4 serbestlik dereceli teorik değeri `4.00` olan **ANEES** istatistiği `66.23`'e fırlayarak kovaryans tutarlılığını tamamen yitirmektedir (MATLAB R2025b doğrulamasında da tek modelli EKF `219.43 m` RMSE verirken 3-modelli IMM `45.11 m` elde etmiştir).
* **Yüksek-$Q$ Tekil UKF vs. IMM-UKF:** Tekil UKF-CT'nin manevrayı kaçırmaması için süreç gürültüsü ($Q$) büyütüldüğünde konum RMSE `50.99 m` olmakta, fakat düz uçuş fazlarında kovaryans gereksiz şiştiği için `ANEES = 3.14` (`[3.46, 4.57]` %95 $\chi^2$ bandının altı) düşmektedir. Çoklu hedef takibinde (JPDA/MHT) aşırı şişkin kovaryans kapılama (gating) bölgesini büyüterek yanlış iz eşleşmelerine yol açar.
* **IMM-UKF Dengesi:** IMM-UKF düz uçuşta düşük gürültülü CV moduna ($\mu_{\mathrm{CV}} > 0.90$), manevra başladığında ise 2 tarama içinde CT/CA modlarına geçerek hem ham sensör gürültüsünü yarıya indirmekte (`56.91 m`) hem de **`ANEES = 3.94`** ile teorik `4.00` beklentisini tam tutturmaktadır.

---

## 4. Doğrulama ve Yeniden Üretim
* Python simülasyon ve 300-DPI grafik üretimi: `python python/run_experiments.py`
* Birim testler: `python -m unittest discover -s tests -v` (4/4 test başarılı)
* MATLAB R2025b doğrulaması: `matlab/ekf_ukf_imm_radar_tracker.m` (`Single-Model EKF Pos RMSE = 219.43 m | 3-Model IMM Pos RMSE = 45.11 m`).
